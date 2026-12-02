/* v5 (T08): databases larger than device memory, on one or two GPUs.
 *
 * host_input is 1: x, q and out are host pointers, and the time measured covers every transfer.
 * X stays in host memory and is split into chunks of about CHUNK_BYTES. Each GPU takes a
 * contiguous range of chunks and cycles its chunks over STREAMS streams. On a stream, one chunk is
 * copied to the device, searched by v3_fused (score and top-k fused, so the chunk's B x rows scores
 * never reach memory), and its B x K result is merged into the stream's running top-k. Copies of
 * one stream overlap the searches of the others; the only cross-stream step is the final merge of
 * the per-stream lists on the host, using topK(A u B) = topK(topK(A) u topK(B)) as v3 does.
 *
 * Transfers come straight from the caller's array, which is page-locked once with cudaHostRegister
 * (a real system would allocate the database pinned when loading it). If page-locking fails, each
 * chunk goes through a pinned staging buffer instead, which adds a host memcpy per chunk.
 * Page-locking, allocations and streams are set up on the first call and reused while the problem
 * stays the same, so the harness's warm-up runs absorb them; the setup time goes to stderr.
 *
 * v5_stream uses device 0 only, v5_stream_2gpu devices 0 and 1 (UNSUPPORTED with fewer). Results
 * are identical: every chunk keeps at least K rows, so v3 returns K real hits for it, and merging
 * with vs_better on global indices gives the same order as one search over all rows. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs_cuda.h"
#include "vs_lib.h"

constexpr int STREAMS = 3;  /* one copying while others search, plus one of slack for jitter */
constexpr int MAX_GPUS = 2; /* a Kaggle T4 session has two */
constexpr size_t CHUNK_BYTES = (size_t)256 << 20;
constexpr size_t ALIGN = 256;

static __host__ __device__ __forceinline__ vs_hit worst_hit() { return {-INFINITY, INT32_MAX}; }

static __global__ void fill_worst(vs_hit *list, size_t count) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) list[i] = worst_hit();
}

/* next = topK(best u (part shifted by base)), one thread per query. Both inputs are sorted best
 * first and part holds K real hits, so the merge never runs out of candidates. */
static __global__ void merge_part(const vs_hit *__restrict__ best, const vs_hit *__restrict__ part,
                                  int32_t base, vs_hit *__restrict__ next, int b, int k) {
  const int qi = blockIdx.x * blockDim.x + threadIdx.x;
  if (qi >= b) return;
  const vs_hit *a = best + (size_t)qi * k, *c = part + (size_t)qi * k;
  vs_hit *o = next + (size_t)qi * k;
  int i = 0, j = 0;
  vs_hit ha = a[0], hc = c[0];
  hc.idx += base;
  for (int t = 0; t < k; ++t) {
    if (vs_better(ha, hc)) {
      o[t] = ha;
      ha = ++i < k ? a[i] : worst_hit();
    } else {
      o[t] = hc;
      if (++j < k) {
        hc = c[j];
        hc.idx += base;
      } else {
        hc = worst_hit();
      }
    }
  }
}

/* Chunk c covers rows [start(c), start(c) + rows(c)); sizes differ by at most one row. */
struct plan_t {
  int ok, gpus;
  int64_t chunks, rows_lo, extra;
  size_t v3_ws, pool; /* pool: device bytes per GPU */
  size_t off_q, off_stream, stride_stream, off_x, off_ws, off_part, off_best;
};

static int64_t chunk_start(const plan_t &pl, int64_t c) {
  return c * pl.rows_lo + (c < pl.extra ? c : pl.extra);
}
static int64_t chunk_rows(const plan_t &pl, int64_t c) { return pl.rows_lo + (c < pl.extra); }
static size_t align_up(size_t v) { return (v + ALIGN - 1) / ALIGN * ALIGN; }

/* VS_V5_CHUNK_ROWS shrinks the chunks so that small tests exercise the multi-chunk paths. */
static plan_t make_plan(const vs_gpu_problem *p, int want_gpus) {
  plan_t pl = {};
  if (p->k < 1 || p->k > VS_MAX_K || p->k > p->n) return pl;
  int64_t target = (int64_t)(CHUNK_BYTES / ((size_t)p->d * sizeof(float)));
  const char *env = getenv("VS_V5_CHUNK_ROWS");
  if (env && atoll(env) > 0) target = atoll(env);
  if (target < 1) target = 1;
  int64_t chunks = (p->n + target - 1) / target;
  if (chunks < want_gpus && p->n >= (int64_t)want_gpus * p->k) chunks = want_gpus;
  if (chunks > p->n / p->k) chunks = p->n / p->k; /* every chunk keeps at least K rows */
  pl.chunks = chunks;
  pl.rows_lo = p->n / chunks;
  pl.extra = p->n % chunks;
  pl.gpus = chunks < want_gpus ? (int)chunks : want_gpus;

  /* v3's workspace depends on the chunk size (at most two sizes) and on the GPU, whose SM count
   * sets v3's grid, so every pool is sized for the largest over the GPUs used. */
  int home = 0;
  if (cudaGetDevice(&home) != cudaSuccess) return plan_t{};
  for (int g = 0; g < pl.gpus; ++g) {
    if (cudaSetDevice(g) != cudaSuccess) {
      cudaSetDevice(home);
      return plan_t{};
    }
    for (int64_t rows : {pl.rows_lo + (pl.extra > 0), pl.rows_lo}) {
      const vs_gpu_problem pc = {rows, p->d, p->b, p->k};
      const size_t ws = vs_impl_v3_fused.workspace_bytes(&pc);
      if (ws > pl.v3_ws) pl.v3_ws = ws;
    }
  }
  if (cudaSetDevice(home) != cudaSuccess) return plan_t{};

  const size_t list = (size_t)p->b * p->k * sizeof(vs_hit);
  pl.off_q = 0;
  pl.off_stream = align_up((size_t)p->b * p->d * sizeof(float));
  pl.off_x = 0;
  pl.off_ws = align_up((size_t)(pl.rows_lo + (pl.extra > 0)) * p->d * sizeof(float));
  pl.off_part = pl.off_ws + align_up(pl.v3_ws);
  pl.off_best = pl.off_part + align_up(list);
  pl.stride_stream = pl.off_best + 2 * align_up(list);
  pl.pool = pl.off_stream + STREAMS * pl.stride_stream;
  pl.ok = 1;
  return pl;
}

/* Per-GPU state kept across calls. Device 0 carves its buffers from the harness workspace (so the
 * CSV reports the memory one GPU uses); other devices allocate the same pool themselves. */
struct gpu_t {
  int ready;
  cudaStream_t st[STREAMS];
  cudaEvent_t q_ready, staged[STREAMS];
  void *own_pool;
  size_t own_bytes;
  float *stage[STREAMS]; /* pinned staging buffers, only when page-locking failed */
};

struct state_t {
  gpu_t gpu[MAX_GPUS];
  const float *registered;
  size_t registered_bytes;
  int staging; /* 1 when the database could not be page-locked */
  vs_hit *h_lists;
  size_t h_lists_bytes;
  vs_hit *h_tmp;
  size_t h_tmp_bytes;
};
static state_t S;

#define V5_TRY(expr)                                                                      \
  do {                                                                                    \
    cudaError_t e_ = (expr);                                                              \
    if (e_ != cudaSuccess) {                                                              \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));         \
      cudaSetDevice(home);                                                                \
      return e_ == cudaErrorMemoryAllocation ? VS_ERR_OOM : VS_ERR_CUDA;                  \
    }                                                                                     \
  } while (0)

/* What the current setup was built for; a call with the same key skips setup entirely. */
struct setup_key_t {
  const float *x;
  size_t x_bytes, pool, chunk_bytes, lists, tmp;
  int gpus;
};
static setup_key_t done_key;

static vs_status setup(const plan_t &pl, const vs_gpu_problem *p, const float *x, int home) {
  const size_t x_bytes = (size_t)p->n * p->d * sizeof(float);
  setup_key_t key;
  memset(&key, 0, sizeof(key)); /* padding too, for memcmp */
  key.x = x;
  key.x_bytes = x_bytes;
  key.pool = pl.pool;
  key.chunk_bytes = (size_t)(pl.rows_lo + (pl.extra > 0)) * p->d * sizeof(float);
  key.lists = (size_t)pl.gpus * STREAMS * p->b * p->k * sizeof(vs_hit);
  key.tmp = (size_t)p->k * sizeof(vs_hit);
  key.gpus = pl.gpus;
  if (!memcmp(&key, &done_key, sizeof(key))) return VS_OK;
  memset(&done_key, 0, sizeof(done_key)); /* stays invalid unless this setup completes */
  const double t0 = vs_now_ms();
  if (S.registered != x || S.registered_bytes != x_bytes) {
    if (S.registered) cudaHostUnregister((void *)S.registered);
    S.registered = NULL;
    S.staging = 0;
    if (cudaHostRegister((void *)x, x_bytes, cudaHostRegisterPortable) == cudaSuccess) {
      S.registered = x;
      S.registered_bytes = x_bytes;
    } else {
      cudaGetLastError(); /* clear the sticky-free error and fall back to staging */
      S.staging = 1;
      fprintf(stderr, "v5_stream: cannot page-lock %.2f GB, using pinned staging buffers\n",
              x_bytes / 1e9);
    }
  }
  const size_t chunk_bytes = (size_t)(pl.rows_lo + (pl.extra > 0)) * p->d * sizeof(float);
  for (int g = 0; g < pl.gpus; ++g) {
    gpu_t &G = S.gpu[g];
    V5_TRY(cudaSetDevice(g));
    if (!G.ready) {
      for (int s = 0; s < STREAMS; ++s) {
        V5_TRY(cudaStreamCreateWithFlags(&G.st[s], cudaStreamNonBlocking));
        V5_TRY(cudaEventCreateWithFlags(&G.staged[s], cudaEventDisableTiming));
      }
      V5_TRY(cudaEventCreateWithFlags(&G.q_ready, cudaEventDisableTiming));
      G.ready = 1;
    }
    if (g > 0 && G.own_bytes != pl.pool) {
      cudaFree(G.own_pool);
      G.own_pool = NULL;
      G.own_bytes = 0;
      V5_TRY(cudaMalloc(&G.own_pool, pl.pool));
      G.own_bytes = pl.pool;
    }
    for (int s = 0; s < STREAMS; ++s) {
      cudaFreeHost(G.stage[s]);
      G.stage[s] = NULL;
      if (S.staging) V5_TRY(cudaMallocHost(&G.stage[s], chunk_bytes));
    }
  }
  const size_t lists = (size_t)pl.gpus * STREAMS * p->b * p->k * sizeof(vs_hit);
  if (S.h_lists_bytes < lists) {
    cudaFreeHost(S.h_lists);
    S.h_lists = NULL;
    S.h_lists_bytes = 0;
    V5_TRY(cudaMallocHost(&S.h_lists, lists));
    S.h_lists_bytes = lists;
  }
  const size_t tmp = (size_t)p->k * sizeof(vs_hit);
  if (S.h_tmp_bytes < tmp) {
    free(S.h_tmp);
    S.h_tmp_bytes = 0;
    S.h_tmp = (vs_hit *)malloc(tmp);
    if (!S.h_tmp) { cudaSetDevice(home); return VS_ERR_OOM; }
    S.h_tmp_bytes = tmp;
  }
  V5_TRY(cudaSetDevice(home));
  fprintf(stderr, "v5_stream: setup %.0f ms (%d GPU, %lld chunks of ~%.0f MB, %s)\n",
          vs_now_ms() - t0, pl.gpus, (long long)pl.chunks, chunk_bytes / 1e6,
          S.staging ? "staging" : "page-locked");
  done_key = key;
  return VS_OK;
}

/* The harness calls workspace_bytes and then run with the same problem. */
static plan_t cached_plan(const vs_gpu_problem *p, int want_gpus) {
  static vs_gpu_problem key = {-1, 0, 0, 0};
  static int key_gpus = 0;
  static plan_t pl;
  if (key.n != p->n || key.d != p->d || key.b != p->b || key.k != p->k || key_gpus != want_gpus) {
    pl = make_plan(p, want_gpus);
    key = *p;
    key_gpus = want_gpus;
  }
  return pl;
}

static int gpus_available(int want) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
  return n >= want;
}

/* Merges `lists` sorted lists of B x K hits (stride B * K) into out, query by query. */
static void merge_host(const vs_hit *lists, int count, int b, int k, vs_hit *out, vs_hit *tmp) {
  const size_t stride = (size_t)b * k;
  for (int qi = 0; qi < b; ++qi) {
    vs_hit *o = out + (size_t)qi * k;
    memcpy(o, lists + (size_t)qi * k, (size_t)k * sizeof(vs_hit));
    for (int l = 1; l < count; ++l) {
      const vs_hit *c = lists + l * stride + (size_t)qi * k;
      int i = 0, j = 0;
      for (int t = 0; t < k; ++t) tmp[t] = vs_better(o[i], c[j]) ? o[i++] : c[j++];
      memcpy(o, tmp, (size_t)k * sizeof(vs_hit));
    }
  }
}

static vs_status run_gpus(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out,
                          void *ws, int want_gpus) {
  int home = 0;
  if (cudaGetDevice(&home) != cudaSuccess) return VS_ERR_CUDA;
  if (!gpus_available(want_gpus)) return VS_ERR_UNSUPPORTED;
  const plan_t pl = cached_plan(p, want_gpus);
  if (!pl.ok) return VS_ERR_UNSUPPORTED;
  const vs_status st = setup(pl, p, x, home);
  if (st != VS_OK) return st;

  const size_t list = (size_t)p->b * p->k, q_bytes = (size_t)p->b * p->d * sizeof(float);
  char *pool[MAX_GPUS];
  int cur[MAX_GPUS][STREAMS] = {};
  int64_t first[MAX_GPUS + 1], most = 0;
  for (int g = 0; g <= pl.gpus; ++g) first[g] = pl.chunks * g / pl.gpus;
  for (int g = 0; g < pl.gpus; ++g)
    if (first[g + 1] - first[g] > most) most = first[g + 1] - first[g];

  /* Queries in, running lists reset. Streams other than 0 wait for the queries. */
  for (int g = 0; g < pl.gpus; ++g) {
    gpu_t &G = S.gpu[g];
    pool[g] = g == 0 ? (char *)ws : (char *)G.own_pool;
    V5_TRY(cudaSetDevice(g));
    V5_TRY(cudaMemcpyAsync(pool[g] + pl.off_q, q, q_bytes, cudaMemcpyHostToDevice, G.st[0]));
    V5_TRY(cudaEventRecord(G.q_ready, G.st[0]));
    for (int s = 0; s < STREAMS; ++s) {
      if (s) V5_TRY(cudaStreamWaitEvent(G.st[s], G.q_ready, 0));
      vs_hit *best = (vs_hit *)(pool[g] + pl.off_stream + s * pl.stride_stream + pl.off_best);
      fill_worst<<<(unsigned)((list + 255) / 256), 256, 0, G.st[s]>>>(best, list);
      V5_TRY(cudaGetLastError());
    }
  }

  /* Chunk j of every GPU is issued before chunk j + 1 of any, so both start at once. */
  for (int64_t j = 0; j < most; ++j) {
    for (int g = 0; g < pl.gpus; ++g) {
      const int64_t c = first[g] + j;
      if (c >= first[g + 1]) continue;
      gpu_t &G = S.gpu[g];
      const int s = (int)(j % STREAMS);
      char *sp = pool[g] + pl.off_stream + s * pl.stride_stream;
      float *xd = (float *)(sp + pl.off_x);
      vs_hit *part = (vs_hit *)(sp + pl.off_part);
      vs_hit *best = (vs_hit *)(sp + pl.off_best);
      const int64_t r0 = chunk_start(pl, c), rows = chunk_rows(pl, c);
      const size_t bytes = (size_t)rows * p->d * sizeof(float);
      const float *src = x + (size_t)r0 * p->d;
      V5_TRY(cudaSetDevice(g));
      if (S.staging) {
        /* The stream's previous copy out of this staging buffer must finish before refilling it. */
        V5_TRY(cudaEventSynchronize(G.staged[s]));
        memcpy(G.stage[s], src, bytes);
        src = G.stage[s];
      }
      V5_TRY(cudaMemcpyAsync(xd, src, bytes, cudaMemcpyHostToDevice, G.st[s]));
      if (S.staging) V5_TRY(cudaEventRecord(G.staged[s], G.st[s]));
      const vs_gpu_problem pc = {rows, p->d, p->b, p->k};
      const vs_status r = vs_impl_v3_fused.run(&pc, xd, (const float *)(pool[g] + pl.off_q), part,
                                               sp + pl.off_ws, G.st[s]);
      if (r != VS_OK) { cudaSetDevice(home); return r; }
      const int from = cur[g][s];
      merge_part<<<(unsigned)((p->b + 127) / 128), 128, 0, G.st[s]>>>(
          best + from * list, part, (int32_t)r0, best + (1 - from) * list, p->b, p->k);
      V5_TRY(cudaGetLastError());
      cur[g][s] = 1 - from;
    }
  }

  /* Per-stream lists back to the host, then one merge. Streams that got no chunk are skipped. */
  int count = 0;
  for (int g = 0; g < pl.gpus; ++g) {
    gpu_t &G = S.gpu[g];
    V5_TRY(cudaSetDevice(g));
    const int64_t mine = first[g + 1] - first[g];
    for (int s = 0; s < STREAMS && s < mine; ++s) {
      const vs_hit *best =
          (const vs_hit *)(pool[g] + pl.off_stream + s * pl.stride_stream + pl.off_best);
      V5_TRY(cudaMemcpyAsync(S.h_lists + count * list, best + cur[g][s] * list,
                             list * sizeof(vs_hit), cudaMemcpyDeviceToHost, G.st[s]));
      ++count;
    }
  }
  for (int g = 0; g < pl.gpus; ++g) {
    V5_TRY(cudaSetDevice(g));
    for (int s = 0; s < STREAMS; ++s) V5_TRY(cudaStreamSynchronize(S.gpu[g].st[s]));
  }
  V5_TRY(cudaSetDevice(home));
  merge_host(S.h_lists, count, p->b, p->k, out, S.h_tmp);
  return VS_OK;
}

static size_t ws_one(const vs_gpu_problem *p) {
  const plan_t pl = cached_plan(p, 1);
  return pl.ok ? pl.pool : 0;
}
static size_t ws_two(const vs_gpu_problem *p) {
  if (!gpus_available(2)) return 0;
  const plan_t pl = cached_plan(p, 2);
  return pl.ok ? pl.pool : 0;
}

static vs_status run_one(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out,
                         void *ws, cudaStream_t stream) {
  (void)stream; /* every transfer and kernel runs on v5's own streams, all synchronised */
  return run_gpus(p, x, q, out, ws, 1);
}
static vs_status run_two(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out,
                         void *ws, cudaStream_t stream) {
  (void)stream;
  return run_gpus(p, x, q, out, ws, 2);
}

extern const vs_gpu_impl vs_impl_v5_stream = {
    "v5_stream", "chunked pipeline from host memory, streams, one GPU (T08)", 1e-4, 1, ws_one,
    run_one};
extern const vs_gpu_impl vs_impl_v5_stream_2gpu = {
    "v5_stream_2gpu", "v5_stream with the chunks split over two GPUs (T08)", 1e-4, 1, ws_two,
    run_two};
