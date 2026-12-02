/* v1 (T04): tiled score computation.
 * Only stage 1 differs from v0, so the ablation isolates tiling; stage 2 is v0's selection.
 * Each block computes a TQ x TN tile of S = Q * X^T. The D axis is walked in chunks of TD:
 * the block stages the Q and X chunks in shared memory once, and every thread reuses them for an
 * RQ x RN micro-tile held in registers. Global reads per score drop by about TQ times. */
#include "topk_naive.cuh"
#include "vs_cuda.h"

/* Tuning knobs, overridable at compile time (-DV1_TUNE -DV1_TD=8 ...) so one session can sweep
 * them; scripts/t04_bench.sh does this. A tuned build gets its own impl name, so CSV rows of
 * different tiles never mix with the default v1_tiled. */
#ifndef V1_TD
#define V1_TD 16
#endif
#ifndef V1_RQ
#define V1_RQ 4
#endif
#ifndef V1_RN
#define V1_RN 4
#endif
#define V1_STR_(x) #x
#define V1_STR(x) V1_STR_(x)
#ifdef V1_TUNE
#define V1_NAME "v1_tiled_td" V1_STR(V1_TD) "_rq" V1_STR(V1_RQ) "_rn" V1_STR(V1_RN)
#else
#define V1_NAME "v1_tiled"
#endif

constexpr int TX = 16, TY = 16;            /* thread layout of a block */
constexpr int RQ = V1_RQ, RN = V1_RN;      /* micro-tile computed by one thread */
constexpr int TQ = TY * RQ, TN = TX * RN;  /* tile computed by one block: 64 x 64 by default */
constexpr int TD = V1_TD;                  /* D chunk staged per iteration */
constexpr int THREADS = TX * TY;
/* Shared rows of 64 floats would map every column of a row to the same bank; one extra float
 * shifts each row by one bank so the transposed stores spread out. */
constexpr int PAD = 1;

/* Copies rows [r0, r0 + ROWS) x columns [k0, k0 + TD) of a row-major matrix into sh[col][row].
 * Consecutive threads take consecutive columns of one row, so each warp reads contiguous runs of
 * global memory. Out-of-range elements become 0, which adds nothing to a dot product; this is how
 * N, B and D that are not tile multiples are handled without branching in the compute loop. */
template <int ROWS>
static __device__ __forceinline__ void load_chunk(float (*sh)[ROWS + PAD], const float *__restrict__ m,
                                                  int64_t rows, int d, int64_t r0, int k0, int t) {
  static_assert(ROWS * TD % THREADS == 0, "every thread must load the same number of elements");
#pragma unroll
  for (int l = 0; l < ROWS * TD / THREADS; ++l) {
    int e = t + l * THREADS;
    int r = e / TD, c = e % TD;
    int64_t gr = r0 + r;
    int gc = k0 + c;
    sh[c][r] = (gr < rows && gc < d) ? m[gr * d + gc] : 0.0f;
  }
}

static __global__ void __launch_bounds__(THREADS)
    score_tiled(const float *__restrict__ x, const float *__restrict__ q, float *__restrict__ s,
                int64_t n, int d, int b) {
  __shared__ float qs[TD][TQ + PAD];
  __shared__ float xs[TD][TN + PAD];
  const int tx = threadIdx.x, ty = threadIdx.y, t = ty * TX + tx;
  const int64_t i0 = (int64_t)blockIdx.x * TN;
  const int q0 = blockIdx.y * TQ;

  float acc[RQ][RN] = {};
  for (int k0 = 0; k0 < d; k0 += TD) {
    load_chunk<TQ>(qs, q, b, d, q0, k0, t);
    load_chunk<TN>(xs, x, n, d, i0, k0, t);
    __syncthreads(); /* the whole chunk must be staged before anyone reads it */

#pragma unroll
    for (int k = 0; k < TD; ++k) {
      /* A thread owns rows ty + TY*r and columns tx + TX*c (strided, not contiguous), so the 16
       * threads of a half-warp read 16 neighbouring xs words: distinct banks, no conflict. */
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
    __syncthreads(); /* everyone must finish reading before the next chunk overwrites it */
  }

#pragma unroll
  for (int r = 0; r < RQ; ++r) {
    int qi = q0 + ty + TY * r;
#pragma unroll
    for (int c = 0; c < RN; ++c) {
      int64_t i = i0 + tx + TX * c;
      if (qi < b && i < n) s[(size_t)qi * n + i] = acc[r][c];
    }
  }
}

static size_t ws_bytes(const vs_gpu_problem *p) { return (size_t)p->b * p->n * sizeof(float); }

static vs_status run(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out, void *ws,
                     cudaStream_t stream) {
  float *scores = (float *)ws;
  dim3 block(TX, TY);
  dim3 grid((unsigned)((p->n + TN - 1) / TN), (unsigned)((p->b + TQ - 1) / TQ));
  score_tiled<<<grid, block, 0, stream>>>(x, q, scores, p->n, p->d, p->b);
  VS_CUDA_TRY(cudaGetLastError());
  topk_naive<<<(p->b + 31) / 32, 32, 0, stream>>>(scores, out, p->n, p->b, p->k);
  VS_CUDA_TRY(cudaGetLastError());
  return VS_OK;
}

extern const vs_gpu_impl vs_impl_v1_tiled = {
    V1_NAME, "shared-memory tiled scores + v0 selection", 1e-4, 0, ws_bytes, run};
