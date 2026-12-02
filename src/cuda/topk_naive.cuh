/* Naive selection shared by v0 and v1: one thread per query keeps a sorted array of size K.
 * Kept identical across both versions so the v0 -> v1 ablation measures only the score stage. */
#ifndef TOPK_NAIVE_CUH_
#define TOPK_NAIVE_CUH_

#include "vs_cuda.h"

static __global__ void topk_naive(const float *s, vs_hit *out, int64_t n, int b, int k) {
  int qi = blockIdx.x * blockDim.x + threadIdx.x;
  if (qi >= b) return;
  vs_hit *a = out + (size_t)qi * k;
  int count = 0;
  for (int64_t i = 0; i < n; ++i) {
    vs_hit h = {s[(size_t)qi * n + i], (int32_t)i};
    vs_sorted_insert(a, k, &count, h);
  }
}

#endif /* TOPK_NAIVE_CUH_ */
