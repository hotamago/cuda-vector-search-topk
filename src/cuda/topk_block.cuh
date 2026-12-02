/* Block-local exact Top-K over a contiguous range of one query's score row.
 * Preconditions: blockDim.x == THREADS, 1 <= k <= CAP, and indices fit int32_t.
 * The caller provides THREADS * CAP shared hits and an output array of k hits. */
#ifndef TOPK_BLOCK_CUH_
#define TOPK_BLOCK_CUH_

#include <limits.h>
#include <math.h>

#include "vs_cuda.h"

template <int CAP, int THREADS, bool INPUT_HITS>
static __device__ void vs_topk_block_select(const float *scores, const vs_hit *candidates,
                                            int64_t first, int64_t last, int k,
                                            vs_hit *out, vs_hit *shared) {
  static_assert(CAP > 0 && (CAP & (CAP - 1)) == 0, "CAP must be a power of two");
  static_assert(THREADS > 0 && (THREADS & (THREADS - 1)) == 0,
                "THREADS must be a power of two");
  const int tid = threadIdx.x;
  const vs_hit empty = {-INFINITY, INT32_MAX};
  vs_hit mine[CAP];
  int count = 0;

  /* Adjacent lanes read adjacent scores; private lists are small for the fast K cases. */
  for (int64_t i = first + tid; i < last; i += THREADS) {
    vs_hit h;
    if constexpr (INPUT_HITS) h = candidates[i];
    else h = {scores[i], (int32_t)i};
    if (h.idx != INT32_MAX) vs_sorted_insert(mine, k, &count, h);
  }
  for (int j = 0; j < CAP; ++j)
    shared[(size_t)tid * CAP + j] = j < count ? mine[j] : empty;
  __syncthreads();

  /* At each level, the first CAP slots of a group hold its sorted Top-K. */
  for (int group_size = 2; group_size <= THREADS; group_size *= 2) {
    const int group = tid / group_size;
    const int lane = tid % group_size;
    const int left = group * group_size * CAP;
    const int right = left + (group_size / 2) * CAP;

    /* Pair opposite ranks: only the better member can belong to the union's Top-K. */
    for (int j = lane; j < CAP; j += group_size) {
      vs_hit a = shared[left + j];
      vs_hit b = shared[right + CAP - 1 - j];
      shared[left + j] = vs_better(b, a) ? b : a;
    }
    __syncthreads();

    /* Sort the retained CAP values best-first using a shared-memory bitonic network. */
    for (int width = 2; width <= CAP; width *= 2) {
      for (int stride = width / 2; stride > 0; stride /= 2) {
        for (int j = lane; j < CAP; j += group_size) {
          const int partner = j ^ stride;
          if (partner > j) {
            vs_hit a = shared[left + j];
            vs_hit b = shared[left + partner];
            const bool descending = (j & width) == 0;
            if ((descending && vs_better(b, a)) || (!descending && vs_better(a, b))) {
              shared[left + j] = b;
              shared[left + partner] = a;
            }
          }
        }
        __syncthreads();
      }
    }
  }

  for (int j = tid; j < k; j += THREADS) out[j] = shared[j];
}

template <int CAP, int THREADS>
static __device__ void vs_topk_block_scores(const float *scores, int64_t first, int64_t last,
                                            int k, vs_hit *out, vs_hit *shared) {
  vs_topk_block_select<CAP, THREADS, false>(scores, nullptr, first, last, k, out, shared);
}

template <int CAP, int THREADS>
static __device__ void vs_topk_block_hits(const vs_hit *candidates, int64_t first, int64_t last,
                                          int k, vs_hit *out, vs_hit *shared) {
  vs_topk_block_select<CAP, THREADS, true>(nullptr, candidates, first, last, k, out, shared);
}

#endif /* TOPK_BLOCK_CUH_ */
