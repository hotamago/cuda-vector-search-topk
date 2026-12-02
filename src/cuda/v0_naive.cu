/* v0: correctness anchor, deliberately unoptimised.
 * Stage 1 writes the full B*N score matrix, one thread per (query, row); neighbouring threads
 * read rows that are D floats apart, so loads are uncoalesced.
 * Stage 2 runs one thread per query over N scores with a sorted array of size K. */
#include "topk_naive.cuh"
#include "vs_cuda.h"

static __global__ void score_naive(const float *x, const float *q, float *s, int64_t n, int d) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int qi = blockIdx.y;
  if (i < n) s[(size_t)qi * n + i] = vs_dot(x + (size_t)i * d, q + (size_t)qi * d, d);
}

static size_t ws_bytes(const vs_gpu_problem *p) { return (size_t)p->b * p->n * sizeof(float); }

static vs_status run(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out, void *ws,
                     cudaStream_t stream) {
  float *scores = (float *)ws;
  dim3 grid((unsigned)((p->n + 255) / 256), (unsigned)p->b);
  score_naive<<<grid, 256, 0, stream>>>(x, q, scores, p->n, p->d);
  VS_CUDA_TRY(cudaGetLastError());
  topk_naive<<<(p->b + 31) / 32, 32, 0, stream>>>(scores, out, p->n, p->b, p->k);
  VS_CUDA_TRY(cudaGetLastError());
  return VS_OK;
}

extern const vs_gpu_impl vs_impl_v0_naive = {
    "v0_naive", "global-memory scores + one thread per query selection", 1e-4, 0, ws_bytes, run};
