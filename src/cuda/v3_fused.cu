/* v3 (T06): score and top-k selection fused into one kernel, so the B x N score matrix never
 * reaches global memory.
 *
 * Kernel 1 (fused): a block owns a tile of TQ queries and every G-th sub-tile of TN database rows
 * (G blocks per query tile). It computes each TQ x TN score tile like v1 (D staged through shared
 * memory in chunks of TD, an RQ x RN micro-tile per thread in registers), except that the next
 * chunk is loaded into registers while the current one is multiplied. v1 does not need this: its
 * 15625 short blocks start at different times, so some compute while others load, whereas the
 * few long blocks here run in step and would all wait on memory together.
 * Each score is then compared with the k-th best hit its query has kept so far in this block.
 * Almost every score fails that test (the expected number of top-k updates over m rows is only
 * k(1 + ln(m/k))), so it costs one comparison. The few that pass go to a small per-query buffer in
 * shared memory, and one warp merges each buffer into its query's list. The block finally writes
 * its k best hits per query.
 * Kernel 2 (merge): one block per query reduces the per-chunk lists, using
 * topK(A u B) = topK(topK(A) u topK(B)).
 *
 * Workspace is B * G * K hits. G follows the GPU's size (enough blocks for V3_WAVES full waves),
 * not N, so the workspace does not grow with B * N. Below, a "chunk" is the rows of one block. */
#include <math.h>
#include <stdint.h>

#include "vs_cuda.h"

/* Tuning knobs, overridable at compile time (-DV3_TUNE -DV3_CAP=8 ...). A tuned build gets its own
 * impl name so its CSV rows never mix with the default v3_fused. */
#ifndef V3_CAP
#define V3_CAP 16 /* buffered candidates per query before a merge; at most one warp's width */
#endif
#ifndef V3_WAVES
#define V3_WAVES 1 /* blocks launched per resident block slot; more chunks mean more warm-up */
#endif
/* Ablation switches, each only to measure what one design choice brings: -DV3_CONTIG gives each
 * block one contiguous range of rows instead of interleaved sub-tiles, -DV3_NO_PREFETCH loads a
 * chunk only when it is needed. */
#ifdef V3_CONTIG
#define V3_SUFFIX_A "_contig"
#else
#define V3_SUFFIX_A ""
#endif
#ifdef V3_NO_PREFETCH
#define V3_SUFFIX V3_SUFFIX_A "_noprefetch"
#else
#define V3_SUFFIX V3_SUFFIX_A
#endif
#define V3_STR_(x) #x
#define V3_STR(x) V3_STR_(x)
#ifdef V3_TUNE
#define V3_NAME "v3_fused_cap" V3_STR(V3_CAP) "_w" V3_STR(V3_WAVES) V3_SUFFIX
#else
#define V3_NAME "v3_fused" V3_SUFFIX
#endif

constexpr int THREADS = 256, WARPS = THREADS / 32;
constexpr int TN = 64; /* rows per sub-tile, identical for every query-tile shape */
constexpr int TD = 16; /* D chunk staged per iteration, v1's tuned value */
constexpr int PAD = 1; /* shifts each shared row by one bank, as in v1 */
constexpr int CAP = V3_CAP;
/* Dynamic shared memory of one block (the lists, plus the buffers when they do not fit in the
 * tiles). With the static tiles (at most 8.6 KB) it stays under the 48 KB a block gets without an
 * opt-in. */
constexpr size_t MAX_DYN_BYTES = 36864;
constexpr unsigned FULL = 0xffffffffu;
static_assert(CAP >= 1 && CAP <= 32, "one warp merges one buffer");

static __device__ __forceinline__ vs_hit worst_hit() { return {-INFINITY, INT32_MAX}; }

static __device__ __forceinline__ vs_hit shfl_hit(vs_hit h, int src) {
  return {__shfl_sync(FULL, h.score, src), __shfl_sync(FULL, h.idx, src)};
}

static __device__ __forceinline__ vs_hit shfl_xor_hit(vs_hit h, int mask) {
  return {__shfl_xor_sync(FULL, h.score, mask), __shfl_xor_sync(FULL, h.idx, mask)};
}

/* Bitonic sort of one hit per lane, best first in lane 0. */
static __device__ __forceinline__ vs_hit warp_sort(vs_hit h, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1)
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      vs_hit o = shfl_xor_hit(h, stride);
      bool keep_better = ((lane & stride) == 0) == ((lane & size) == 0);
      if (keep_better ? vs_better(o, h) : vs_better(h, o)) h = o;
    }
  return h;
}

/* Merges the hits held one per lane (where `take`) into list[0, k), which is sorted best first and
 * always holds k entries, unused ones being worst_hit(). The whole warp must call it.
 * Instead of k insertions, every element computes its final slot directly: a candidate lands at
 * (list entries better than it) + (candidates better than it), and a list entry moves right by
 * the number of candidates better than it. */
static __device__ void warp_merge(vs_hit *list, int k, vs_hit h, bool take, int lane) {
  take = take && vs_better(h, list[k - 1]);
  const unsigned mask = __ballot_sync(FULL, take);
  if (!mask) return;
  const int c = __popc(mask);
  h = warp_sort(take ? h : worst_hit(), lane);

  int pos = k;
  if (lane < c) {
    int lo = 0, hi = k - 1; /* list[k - 1] is worse than every candidate */
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (vs_better(list[mid], h)) lo = mid + 1; else hi = mid;
    }
    pos = lo + lane;
  }
  /* Entries before the best candidate's slot do not move. The others are moved tail first, one
   * warp-wide batch at a time: an entry only moves right, so every slot it writes has already been
   * read, and final slots are distinct, so no write clobbers another. */
  const int first = __shfl_sync(FULL, pos, 0);
  for (int top = k; top > first; top -= 32) {
    const int i = top - 32 + lane;
    const bool act = i >= first;
    const vs_hit e = act ? list[i] : worst_hit();
    int s = 0;
    for (int j = 0; j < c; ++j) s += vs_better(shfl_hit(h, j), e);
    __syncwarp();
    if (act && i + s < k) list[i + s] = e;
    __syncwarp();
  }
  if (pos < k) list[pos] = h;
  __syncwarp();
}

/* Staging of rows [r0, r0 + ROWS) x columns [k0, k0 + TD) of a row-major matrix, split in two so
 * that the global loads of the next chunk are in flight while the current one is multiplied:
 * fetch_chunk reads into registers, store_chunk writes them to sh[col][row]. A thread takes 4
 * consecutive columns of one row, one 16-byte load when D is a multiple of 4 (vec), so a warp
 * reads 8 rows x 64 contiguous bytes. Out-of-range elements become 0 and add nothing to a dot
 * product, as in v1. */
template <int ROWS>
struct chunk_regs {
  static constexpr int VECS = ROWS * TD / 4, PER_THREAD = (VECS + THREADS - 1) / THREADS;
  float4 v[PER_THREAD];
};

template <int ROWS>
static __device__ __forceinline__ void fetch_chunk(chunk_regs<ROWS> &reg, const float *__restrict__ m,
                                                   int64_t rows, int d, int64_t r0, int k0, int t,
                                                   bool vec) {
  using R = chunk_regs<ROWS>;
#pragma unroll
  for (int l = 0; l < R::PER_THREAD; ++l) {
    const int e = t + l * THREADS;
    if (R::VECS % THREADS == 0 || e < R::VECS) {
      const int64_t gr = r0 + e / (TD / 4);
      const int gc = k0 + e % (TD / 4) * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (gr < rows && gc < d) {
        const float *src = m + gr * d + gc;
        if (vec) { /* D % 4 == 0, so gc < D implies gc + 3 < D */
          v = __ldg(reinterpret_cast<const float4 *>(src));
        } else {
          v.x = src[0];
          if (gc + 1 < d) v.y = src[1];
          if (gc + 2 < d) v.z = src[2];
          if (gc + 3 < d) v.w = src[3];
        }
      }
      reg.v[l] = v;
    }
  }
}

template <int ROWS>
static __device__ __forceinline__ void store_chunk(float (*sh)[ROWS + PAD], const chunk_regs<ROWS> &reg,
                                                   int t) {
  using R = chunk_regs<ROWS>;
#pragma unroll
  for (int l = 0; l < R::PER_THREAD; ++l) {
    const int e = t + l * THREADS;
    if (R::VECS % THREADS == 0 || e < R::VECS) {
      const int r = e / (TD / 4), c = e % (TD / 4) * 4;
      sh[c][r] = reg.v[l].x;
      sh[c + 1][r] = reg.v[l].y;
      sh[c + 2][r] = reg.v[l].z;
      sh[c + 3][r] = reg.v[l].w;
    }
  }
}

template <int TQ>
struct tiles_t {
  float qs[TD][TQ + PAD];
  float xs[TD][TN + PAD];
};

/* The candidate buffers are used only between the last read of one score tile and the first load
 * of the next, so they can live in the tiles' memory. Every shape fits with CAP = 16; this keeps a
 * 64-query block at 13.6 KB for K = 10, four blocks per 64 KB SM, as for v1. */
static constexpr __host__ __device__ bool cand_in_tiles(int tq) {
  return (size_t)tq * CAP * sizeof(vs_hit) <= sizeof(float) * TD * ((tq + PAD) + (TN + PAD));
}

/* TY x (THREADS / TY) threads, each scoring RQ queries x RN rows; the block tile is
 * (TY * RQ) queries x TN rows. Large K needs small query tiles so that the lists fit. */
template <int TY, int RQ, int RN>
static __global__ void __launch_bounds__(THREADS)
    fused(const float *__restrict__ x, const float *__restrict__ q, vs_hit *__restrict__ dst,
          int64_t n, int d, int b, int k, int64_t chunk_rows, bool vec) {
  constexpr int TX = THREADS / TY, TQ = TY * RQ;
  constexpr bool SHARED_CAND = cand_in_tiles(TQ);
  static_assert(TX * RN == TN, "every shape covers TN rows");
  union smem_t {
    tiles_t<TQ> t;
    vs_hit cand[SHARED_CAND ? TQ * CAP : 1];
  };
  __shared__ smem_t sm;
  __shared__ int cnt[TQ];
  extern __shared__ vs_hit dyn[];
  float(*qs)[TQ + PAD] = sm.t.qs;
  float(*xs)[TN + PAD] = sm.t.xs;
  vs_hit *lists = dyn;                                  /* [TQ][k], each sorted best first */
  vs_hit *cand = SHARED_CAND ? sm.cand : dyn + TQ * k; /* [TQ][CAP] */

  const int t = threadIdx.x, tx = t % TX, ty = t / TX, lane = t & 31, warp = t >> 5;
  const int q0 = blockIdx.y * TQ;
#ifdef V3_CONTIG
  const int64_t r_begin = (int64_t)blockIdx.x * chunk_rows;
  const int64_t r_end = min(n, r_begin + chunk_rows), step = TN;
#else
  /* Block g takes sub-tiles g, g + G, g + 2G, ...: the blocks resident at one time then read
   * neighbouring rows, as consecutive v1 blocks do, instead of G far-apart streams that defeat the
   * DRAM row buffers and the 4 MB L2 of a T4. The final merge accepts any partition of the rows. */
  const int64_t r_begin = (int64_t)blockIdx.x * TN, r_end = n, step = (int64_t)gridDim.x * TN;
  (void)chunk_rows;
#endif
  for (int i = t; i < TQ * k; i += THREADS) lists[i] = worst_hit();
  for (int i = t; i < TQ; i += THREADS) cnt[i] = 0;
  /* The first read of lists follows the barriers of the first score tile. */

  chunk_regs<TQ> qreg;
  chunk_regs<TN> xreg;
#ifndef V3_NO_PREFETCH
  if (r_begin < r_end) {
    fetch_chunk<TQ>(qreg, q, b, d, q0, 0, t, vec);
    fetch_chunk<TN>(xreg, x, n, d, r_begin, 0, t, vec);
  }
#endif
  for (int64_t i0 = r_begin; i0 < r_end; i0 += step) {
    float acc[RQ][RN] = {};
    for (int k0 = 0; k0 < d; k0 += TD) {
#ifdef V3_NO_PREFETCH
      fetch_chunk<TQ>(qreg, q, b, d, q0, k0, t, vec);
      fetch_chunk<TN>(xreg, x, n, d, i0, k0, t, vec);
#endif
      /* The previous barrier (end of a chunk or of the selection) has retired every reader of the
       * tiles and of the candidate buffers that share their memory. */
      store_chunk<TQ>(qs, qreg, t);
      store_chunk<TN>(xs, xreg, t);
      __syncthreads();
      /* Next chunk: the following D columns, or the first ones of the block's next sub-tile, which
       * then arrive during this multiply and the selection. */
#ifndef V3_NO_PREFETCH
      const int nk = k0 + TD < d ? k0 + TD : 0;
      const int64_t ni = k0 + TD < d ? i0 : i0 + step;
      if (ni < r_end) {
        fetch_chunk<TQ>(qreg, q, b, d, q0, nk, t, vec);
        fetch_chunk<TN>(xreg, x, n, d, ni, nk, t, vec);
      }
#endif
#pragma unroll
      for (int kk = 0; kk < TD; ++kk) {
        float a[RQ], v[RN];
#pragma unroll
        for (int r = 0; r < RQ; ++r) a[r] = qs[kk][ty + TY * r];
#pragma unroll
        for (int c = 0; c < RN; ++c) v[c] = xs[kk][tx + TX * c];
#pragma unroll
        for (int r = 0; r < RQ; ++r)
#pragma unroll
          for (int c = 0; c < RN; ++c) acc[r][c] += a[r] * v[c];
      }
      __syncthreads();
    }

    /* Bit r * RN + c of `pend` marks a score that may still enter its query's top-k. */
    unsigned pend = 0;
#pragma unroll
    for (int r = 0; r < RQ; ++r)
#pragma unroll
      for (int c = 0; c < RN; ++c)
        if (q0 + ty + TY * r < b && i0 + tx + TX * c < r_end) pend |= 1u << (r * RN + c);

    /* Rounds of filter, buffer and merge. A round ends early only for a query whose buffer filled
     * up; its remaining scores are filtered again against the raised threshold. */
    for (;;) {
      bool added = false;
#pragma unroll
      for (int r = 0; r < RQ; ++r) {
        const int qi = ty + TY * r;
        const vs_hit thr = lists[qi * k + k - 1];
#pragma unroll
        for (int c = 0; c < RN; ++c) {
          const unsigned bit = 1u << (r * RN + c);
          if (!(pend & bit)) continue;
          const vs_hit h = {acc[r][c], (int32_t)(i0 + tx + TX * c)};
          if (!vs_better(h, thr)) {
            pend &= ~bit;
            continue;
          }
          const int slot = atomicAdd(&cnt[qi], 1);
          if (slot < CAP) {
            cand[qi * CAP + slot] = h;
            pend &= ~bit;
            added = true;
          }
        }
      }
      /* Nothing buffered means nothing is pending either: a score stays pending only when CAP
       * others were buffered for the same query. */
      if (!__syncthreads_or(added)) break;
      for (int qi = warp; qi < TQ; qi += WARPS) {
        const int c = min(cnt[qi], CAP);
        if (c == 0) continue;
        warp_merge(lists + qi * k, k, lane < c ? cand[qi * CAP + lane] : worst_hit(), lane < c, lane);
        if (lane == 0) cnt[qi] = 0;
      }
      if (!__syncthreads_or(pend != 0)) break;
    }
  }

  __syncthreads();
  const int chunks = gridDim.x;
  for (int e = t; e < TQ * k; e += THREADS) {
    const int qi = e / k, j = e % k;
    if (q0 + qi < b) dst[((size_t)(q0 + qi) * chunks + blockIdx.x) * k + j] = lists[e];
  }
}

/* Merges a run sorted best first into list. The run is sorted, so the first batch with no hit
 * better than the threshold ends it. */
static __device__ void merge_run(vs_hit *list, int k, const vs_hit *run, int lane) {
  for (int base = 0; base < k; base += 32) {
    const int i = base + lane;
    const vs_hit h = i < k ? run[i] : worst_hit();
    const bool take = i < k && vs_better(h, list[k - 1]);
    if (!__any_sync(FULL, take)) return;
    warp_merge(list, k, h, take, lane);
  }
}

/* One block per query. Each warp folds a strided subset of the per-chunk lists into its own list,
 * then the warp lists are combined pairwise; the warp count is a power of two. */
static __global__ void merge_chunks(const vs_hit *__restrict__ ws, vs_hit *__restrict__ out,
                                    int chunks, int k) {
  extern __shared__ vs_hit wl[]; /* [warps][k] */
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  vs_hit *mine = wl + warp * k;
  for (int i = lane; i < k; i += 32) mine[i] = worst_hit();
  __syncwarp();
  const vs_hit *runs = ws + (size_t)blockIdx.x * chunks * k;
  for (int r = warp; r < chunks; r += warps) merge_run(mine, k, runs + (size_t)r * k, lane);
  __syncthreads();
  for (int half = warps >> 1; half > 0; half >>= 1) {
    if (warp < half) merge_run(mine, k, wl + (warp + half) * k, lane);
    __syncthreads();
  }
  for (int i = threadIdx.x; i < k; i += blockDim.x) out[(size_t)blockIdx.x * k + i] = wl[i];
}

typedef void (*fused_fn)(const float *, const float *, vs_hit *, int64_t, int, int, int, int64_t,
                         bool);
struct shape {
  fused_fn fn;
  int tq, min_b;
};
/* Ordered by query-tile size; the first one whose min_b the batch reaches and whose TQ lists of K
 * hits fit in MAX_DYN_BYTES is used. A large tile reuses registers best (4 x 4 does 2 FMA per
 * shared load, 1 x 1 only 0.5), while splitting the batch over several small tiles reads X once per
 * tile. So a half-empty 64 or 32 tile still wins, and the 1 x 1 shape is kept for B <= 4, where
 * reading X once dominates. */
static const shape SHAPES[] = {{fused<16, 4, 4>, 64, 33},
                               {fused<16, 2, 4>, 32, 17},
                               {fused<16, 1, 4>, 16, 5},
                               {fused<4, 1, 1>, 4, 1}};
constexpr int N_SHAPES = sizeof(SHAPES) / sizeof(SHAPES[0]);

struct plan_t {
  int ok, shape, chunks, merge_warps;
  int64_t chunk_rows;
  size_t smem, ws;
};

static size_t fused_smem(int tq, int k) {
  return (size_t)tq * (k + (cand_in_tiles(tq) ? 0 : CAP)) * sizeof(vs_hit);
}

static plan_t make_plan(const vs_gpu_problem *p) {
  plan_t pl = {};
  if (p->k < 1 || p->k > VS_MAX_K || p->k > p->n) return pl;
  int s = 0;
  while (s < N_SHAPES - 1 &&
         (p->b < SHAPES[s].min_b || fused_smem(SHAPES[s].tq, p->k) > MAX_DYN_BYTES))
    ++s;
  pl.shape = s;
  pl.smem = fused_smem(SHAPES[s].tq, p->k);

  int dev = 0, sms = 0, occ = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
    return pl;
  /* Lists and buffers are what limit residency, so ask for the largest shared-memory carveout. */
  cudaFuncSetAttribute(SHAPES[s].fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, SHAPES[s].fn, THREADS, pl.smem) !=
          cudaSuccess || occ < 1)
    return pl;

  const int64_t qtiles = (p->b + SHAPES[s].tq - 1) / SHAPES[s].tq;
  const int64_t tiles = (p->n + TN - 1) / TN;
  const int64_t target = (int64_t)V3_WAVES * sms * occ;
  int64_t want = (target + qtiles - 1) / qtiles;
  if (want > tiles) want = tiles;
  if (want < 1) want = 1;
  int64_t chunk_tiles = (tiles + want - 1) / want;
  /* A block that sees fewer than a few K rows keeps almost every row, which costs merges and a
   * workspace larger than the scores themselves. At least 4K rows also caps chunks * K at N / 4. */
  const int64_t min_tiles = (4 * (int64_t)p->k + TN - 1) / TN;
  if (chunk_tiles < min_tiles) chunk_tiles = min_tiles;
  pl.chunk_rows = chunk_tiles * TN;
  pl.chunks = (int)((tiles + chunk_tiles - 1) / chunk_tiles);

  int w = WARPS;
  while (w > 1 && (size_t)w * p->k * sizeof(vs_hit) > MAX_DYN_BYTES) w >>= 1;
  pl.merge_warps = w;
  /* With one chunk the fused kernel writes the answer directly. */
  pl.ws = pl.chunks > 1 ? (size_t)p->b * pl.chunks * p->k * sizeof(vs_hit) : 0;
  pl.ok = 1;
  return pl;
}

/* The harness calls workspace_bytes and then run with the same problem; caching the plan keeps
 * the device queries out of the timed region. The cache is per device because v5_stream runs this
 * version on two GPUs, and the carveout set in make_plan applies to the current device only. */
constexpr int PLAN_SLOTS = 8;
static plan_t cached_plan(const vs_gpu_problem *p) {
  static vs_gpu_problem key[PLAN_SLOTS];
  static int valid[PLAN_SLOTS];
  static plan_t pl[PLAN_SLOTS];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= PLAN_SLOTS) return make_plan(p);
  const vs_gpu_problem &k = key[dev];
  if (!valid[dev] || k.n != p->n || k.d != p->d || k.b != p->b || k.k != p->k) {
    pl[dev] = make_plan(p);
    key[dev] = *p;
    valid[dev] = 1;
  }
  return pl[dev];
}

static size_t ws_bytes(const vs_gpu_problem *p) { return cached_plan(p).ws; }

static vs_status run(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out, void *ws,
                     cudaStream_t stream) {
  const plan_t pl = cached_plan(p);
  if (!pl.ok) return VS_ERR_UNSUPPORTED;
  const shape &sh = SHAPES[pl.shape];
  vs_hit *dst = pl.chunks > 1 ? (vs_hit *)ws : out;
  dim3 grid((unsigned)pl.chunks, (unsigned)((p->b + sh.tq - 1) / sh.tq));
  /* 16-byte loads need D % 4 == 0 and aligned bases (cudaMalloc gives 256 B; a caller may not). */
  const bool vec = p->d % 4 == 0 && ((uintptr_t)x | (uintptr_t)q) % 16 == 0;
  sh.fn<<<grid, THREADS, pl.smem, stream>>>(x, q, dst, p->n, p->d, p->b, p->k, pl.chunk_rows, vec);
  VS_CUDA_TRY(cudaGetLastError());
  if (pl.chunks > 1) {
    merge_chunks<<<p->b, pl.merge_warps * 32, (size_t)pl.merge_warps * p->k * sizeof(vs_hit),
                   stream>>>(dst, out, pl.chunks, p->k);
    VS_CUDA_TRY(cudaGetLastError());
  }
  return VS_OK;
}

extern const vs_gpu_impl vs_impl_v3_fused = {
    V3_NAME, "fused score and top-k, no score matrix (T06)", 1e-4, 0, ws_bytes, run};
