/* T05: v1's tiled score computation followed by block-local and grid-level Top-K.
 * Scores stay materialised here so the v1 -> v2 comparison isolates selection. */
#include "topk_block.cuh"
#include "vs_cuda.h"

namespace {

constexpr int TX = 16, TY = 16, RQ = 4, RN = 4, TD = 16;
constexpr int TQ = TY * RQ, TN = TX * RN, THREADS = TX * TY;
constexpr int PAD = 1, CHUNK = 8192;

/* Same tile layout and arithmetic as v1_tiled: only the selection stage changes. */
template <int ROWS>
__device__ __forceinline__ void load_chunk(float (*sh)[ROWS + PAD], const float *m,
                                           int64_t rows, int d, int64_t r0, int k0, int t) {
#pragma unroll
  for (int l = 0; l < ROWS * TD / THREADS; ++l) {
    int e = t + l * THREADS;
    int r = e / TD, c = e % TD;
    int64_t gr = r0 + r;
    int gc = k0 + c;
    sh[c][r] = (gr < rows && gc < d) ? m[gr * d + gc] : 0.0f;
  }
}

__global__ void __launch_bounds__(THREADS)
score_tiled_v2(const float *__restrict__ x, const float *__restrict__ q,
               float *__restrict__ scores, int64_t n, int d, int b) {
  __shared__ float qs[TD][TQ + PAD];
  __shared__ float xs[TD][TN + PAD];
  const int tx = threadIdx.x, ty = threadIdx.y, t = ty * TX + tx;
  const int64_t i0 = (int64_t)blockIdx.x * TN;
  const int q0 = blockIdx.y * TQ;
  float acc[RQ][RN] = {};
  for (int k0 = 0; k0 < d; k0 += TD) {
    load_chunk<TQ>(qs, q, b, d, q0, k0, t);
    load_chunk<TN>(xs, x, n, d, i0, k0, t);
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TD; ++k) {
      float a[RQ], v[RN];
#pragma unroll
      for (int r = 0; r < RQ; ++r) a[r] = qs[k][ty + TY * r];
#pragma unroll
      for (int c = 0; c < RN; ++c) v[c] = xs[k][tx + TX * c];
#pragma unroll
      for (int r = 0; r < RQ; ++r)
#pragma unroll
        for (int c = 0; c < RN; ++c) acc[r][c] += a[r] * v[c];
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < RQ; ++r) {
    int qi = q0 + ty + TY * r;
#pragma unroll
    for (int c = 0; c < RN; ++c) {
      int64_t i = i0 + tx + TX * c;
      if (qi < b && i < n) scores[(size_t)qi * n + i] = acc[r][c];
    }
  }
}

template <int CAP, int BLOCK_THREADS>
__global__ void block_topk(const float *scores, vs_hit *partials,
                           int64_t n, int k, int groups) {
  __shared__ vs_hit shared[CAP * BLOCK_THREADS];
  int qi = blockIdx.y, group = blockIdx.x;
  int64_t first = (int64_t)group * CHUNK;
  int64_t last = first + CHUNK < n ? first + CHUNK : n;
  vs_topk_block_scores<CAP, BLOCK_THREADS>(scores + (size_t)qi * n, first, last, k,
      partials + ((size_t)qi * groups + group) * k, shared);
}

template <int CAP, int BLOCK_THREADS>
__global__ void final_topk(const vs_hit *partials, vs_hit *out,
                           int b, int k, int groups) {
  __shared__ vs_hit shared[CAP * BLOCK_THREADS];
  int qi = blockIdx.x;
  if (qi >= b) return;
  int64_t count = (int64_t)groups * k;
  vs_topk_block_hits<CAP, BLOCK_THREADS>(partials + (size_t)qi * count, 0, count, k,
                                         out + (size_t)qi * k, shared);
}

template <int CAP, int BLOCK_THREADS>
vs_status launch_topk(const vs_gpu_problem *p, const float *scores, vs_hit *partials,
                      vs_hit *out, cudaStream_t stream) {
  int groups = (int)((p->n + CHUNK - 1) / CHUNK);
  block_topk<CAP, BLOCK_THREADS><<<dim3(groups, p->b), BLOCK_THREADS, 0, stream>>>(
      scores, partials, p->n, p->k, groups);
  VS_CUDA_TRY(cudaGetLastError());
  final_topk<CAP, BLOCK_THREADS><<<p->b, BLOCK_THREADS, 0, stream>>>(
      partials, out, p->b, p->k, groups);
  VS_CUDA_TRY(cudaGetLastError());
  return VS_OK;
}

size_t score_bytes(const vs_gpu_problem *p) {
  size_t bytes = (size_t)p->b * p->n * sizeof(float);
  return (bytes + alignof(vs_hit) - 1) & ~(size_t)(alignof(vs_hit) - 1);
}

size_t ws_bytes(const vs_gpu_problem *p) {
  if (p->k > 256) return 0;
  size_t groups = (size_t)(p->n + CHUNK - 1) / CHUNK;
  return score_bytes(p) + (size_t)p->b * groups * p->k * sizeof(vs_hit);
}

vs_status run(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out,
              void *ws, cudaStream_t stream) {
  if (p->k > 256) return VS_ERR_UNSUPPORTED;
  float *scores = static_cast<float *>(ws);
  vs_hit *partials = reinterpret_cast<vs_hit *>(static_cast<char *>(ws) + score_bytes(p));
  dim3 grid((unsigned)((p->n + TN - 1) / TN), (unsigned)((p->b + TQ - 1) / TQ));
  score_tiled_v2<<<grid, dim3(TX, TY), 0, stream>>>(x, q, scores, p->n, p->d, p->b);
  VS_CUDA_TRY(cudaGetLastError());

  if (p->k <= 1) return launch_topk<1, 128>(p, scores, partials, out, stream);
  if (p->k <= 2) return launch_topk<2, 128>(p, scores, partials, out, stream);
  if (p->k <= 4) return launch_topk<4, 128>(p, scores, partials, out, stream);
  if (p->k <= 8) return launch_topk<8, 128>(p, scores, partials, out, stream);
  if (p->k <= 16) return launch_topk<16, 128>(p, scores, partials, out, stream);
  if (p->k <= 32) return launch_topk<32, 64>(p, scores, partials, out, stream);
  if (p->k <= 64) return launch_topk<64, 32>(p, scores, partials, out, stream);
  if (p->k <= 128) return launch_topk<128, 16>(p, scores, partials, out, stream);
  return launch_topk<256, 8>(p, scores, partials, out, stream);
}

}  // namespace

extern const vs_gpu_impl vs_impl_v2_blocktopk = {
    "v2_blocktopk", "tiled scores + hierarchical block top-k (T05)", 1e-4, 0, ws_bytes, run};
