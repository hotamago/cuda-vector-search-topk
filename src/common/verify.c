#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs_lib.h"

static double dot64(const float *a, const float *b, int d) {
  double s = 0.0;
  for (int i = 0; i < d; ++i) s += (double)a[i] * b[i];
  return s;
}

void vs_ground_truth(const float *x, const float *q, int64_t n, int d, int queries, int k,
                     vs_hit *ref) {
  for (int qi = 0; qi < queries; ++qi) {
    vs_hit *h = ref + (size_t)qi * k;
    int count = 0;
    for (int64_t i = 0; i < n; ++i) {
      vs_hit c = {(float)dot64(x + (size_t)i * d, q + (size_t)qi * d, d), (int32_t)i};
      vs_heap_push(h, k, &count, c);
    }
    vs_heap_sort(h, count);
  }
}

/* Float rounding can legitimately reorder near-ties, so exact index equality is too strict.
 * A result is correct when its indices are valid and unique, its order is consistent, its
 * scores are accurate, and position j is within eps of the true j-th best score. */
vs_verify_report vs_verify(const float *x, const float *q, int64_t n, int d, int queries, int k,
                           const vs_hit *got, const vs_hit *ref, double eps) {
  vs_verify_report r;
  memset(&r, 0, sizeof(r));
  r.checked_queries = queries;
  long long found = 0;
#define VS_FAIL(...)                                                               \
  do {                                                                             \
    if (!r.failures) snprintf(r.first_error, sizeof(r.first_error), __VA_ARGS__);  \
    ++r.failures;                                                                  \
  } while (0)
  for (int qi = 0; qi < queries; ++qi) {
    const vs_hit *g = got + (size_t)qi * k, *t = ref + (size_t)qi * k;
    const float *qv = q + (size_t)qi * d;
    for (int j = 0; j < k; ++j) {
      if (g[j].idx < 0 || g[j].idx >= n) {
        VS_FAIL("q%d pos%d: index %d out of range", qi, j, g[j].idx);
        continue;
      }
      for (int m = 0; m < j; ++m)
        if (g[m].idx == g[j].idx) VS_FAIL("q%d: duplicate index %d", qi, g[j].idx);
      if (j && vs_better(g[j], g[j - 1])) VS_FAIL("q%d pos%d: not sorted best-first", qi, j);
      double exact = dot64(x + (size_t)g[j].idx * d, qv, d);
      if (!(fabs(exact - g[j].score) <= eps))
        VS_FAIL("q%d pos%d: score %.7g but exact %.7g", qi, j, g[j].score, exact);
      if (exact < (double)t[j].score - eps)
        VS_FAIL("q%d pos%d: exact %.7g below true %.7g", qi, j, exact, t[j].score);
      for (int m = 0; m < k; ++m)
        if (t[m].idx == g[j].idx) { ++found; break; }
    }
  }
#undef VS_FAIL
  r.recall = queries ? (double)found / ((double)queries * k) : 0.0;
  return r;
}
