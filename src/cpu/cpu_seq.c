/* Sequential reference: one pass over the database per query, bounded heap for selection.
 * Time O(B*N*(D + log K)), extra memory O(K). */
#include "cpu_impl.h"

vs_status vs_cpu_seq(const float *x, const float *q, int64_t n, int d, int b, int k, vs_hit *out) {
  for (int qi = 0; qi < b; ++qi) {
    vs_hit *heap = out + (size_t)qi * k;
    int count = 0;
    for (int64_t i = 0; i < n; ++i) {
      vs_hit h = {vs_dot(x + (size_t)i * d, q + (size_t)qi * d, d), (int32_t)i};
      vs_heap_push(heap, k, &count, h);
    }
    vs_heap_sort(heap, count);
  }
  return VS_OK;
}
