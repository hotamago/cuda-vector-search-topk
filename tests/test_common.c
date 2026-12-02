/* CPU-only tests for everything that does not need a GPU: `make test`. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/cpu/cpu_impl.h"
#include "vs_lib.h"

static int failures = 0;
#define CHECK(c)                                                     \
  do {                                                               \
    if (!(c)) {                                                      \
      printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);            \
      ++failures;                                                    \
    }                                                                \
  } while (0)

static int cmp_hit(const void *a, const void *b) {
  vs_hit x = *(const vs_hit *)a, y = *(const vs_hit *)b;
  return vs_better(x, y) ? -1 : vs_better(y, x) ? 1 : 0;
}

/* Scores are drawn from a small set so ties are common. */
static void test_selection(void) {
  enum { N = 2000 };
  static vs_hit all[N];
  srand(7);
  for (int trial = 0; trial < 50; ++trial) {
    int ks[] = {1, 2, 10, 64, 1000, N};
    for (int i = 0; i < N; ++i) all[i] = (vs_hit){(float)(rand() % 37), i};
    static vs_hit sorted[N], heap[N], ins[N];
    memcpy(sorted, all, sizeof(all));
    qsort(sorted, N, sizeof(vs_hit), cmp_hit);
    for (size_t t = 0; t < sizeof(ks) / sizeof(ks[0]); ++t) {
      int k = ks[t], hc = 0, ic = 0;
      for (int i = 0; i < N; ++i) {
        vs_heap_push(heap, k, &hc, all[i]);
        if (k <= 64) vs_sorted_insert(ins, k, &ic, all[i]);
      }
      vs_heap_sort(heap, hc);
      CHECK(hc == k);
      CHECK(!memcmp(heap, sorted, (size_t)k * sizeof(vs_hit)));
      if (k <= 64) CHECK(!memcmp(ins, sorted, (size_t)k * sizeof(vs_hit)));
    }
  }
}

static void test_generator(void) {
  enum { N = 64, D = 33 };
  static float a[N * D], b[N * D], tail[D];
  vs_dist dists[] = {VS_DIST_GAUSS, VS_DIST_CLUSTERED, VS_DIST_TIES};
  for (int t = 0; t < 3; ++t) {
    vs_generate(a, N, D, dists[t], 5, 0);
    vs_generate(b, N, D, dists[t], 5, 0);
    CHECK(!memcmp(a, b, sizeof(a)));
    for (int r = 0; r < N; ++r) {
      double s = 0;
      for (int i = 0; i < D; ++i) s += (double)a[r * D + i] * a[r * D + i];
      CHECK(s > 0.999 && s < 1.001);
    }
    vs_generate(b, N, D, dists[t], 6, 0);
    CHECK(memcmp(a, b, sizeof(a)) != 0);
  }
  (void)tail;
}

static void test_fvecs(void) {
  enum { N = 5, D = 3 };
  char path[] = "/tmp/vs_test_XXXXXX";
  int fd = mkstemp(path);
  CHECK(fd >= 0);
  FILE *f = fdopen(fd, "wb");
  float rows[N][D];
  for (int r = 0; r < N; ++r) {
    int32_t d = D;
    for (int i = 0; i < D; ++i) rows[r][i] = (float)(r * D + i);
    fwrite(&d, 4, 1, f);
    fwrite(rows[r], 4, D, f);
  }
  fclose(f);
  int64_t n = 0;
  int d = 0;
  float *x = vs_read_fvecs(path, 0, &n, &d);
  CHECK(x && n == N && d == D && !memcmp(x, rows, sizeof(rows)));
  free(x);
  x = vs_read_fvecs(path, 2, &n, &d);
  CHECK(x && n == 2);
  free(x);
  remove(path);
}

static void test_cpu_and_verifier(void) {
  enum { N = 3000, D = 40, B = 6, K = 12 };
  static float x[N * D], q[B * D];
  static vs_hit out[B * K], ref[B * K], bad[B * K];
  vs_dist dists[] = {VS_DIST_GAUSS, VS_DIST_CLUSTERED, VS_DIST_TIES};
  for (int t = 0; t < 3; ++t) {
    vs_generate(x, N, D, dists[t], 11, 0);
    vs_generate(q, B, D, dists[t], 11, 1);
    CHECK(vs_cpu_seq(x, q, N, D, B, K, out) == VS_OK);
    vs_ground_truth(x, q, N, D, B, K, ref);
    vs_verify_report v = vs_verify(x, q, N, D, B, K, out, ref, 1e-4);
    if (v.failures) printf("dist %d: %s\n", t, v.first_error);
    CHECK(v.failures == 0);

    memcpy(bad, out, sizeof(out)); /* wrong score */
    bad[0].score += 0.5f;
    CHECK(vs_verify(x, q, N, D, B, K, bad, ref, 1e-4).failures > 0);
    memcpy(bad, out, sizeof(out)); /* duplicate index */
    bad[1] = bad[0];
    CHECK(vs_verify(x, q, N, D, B, K, bad, ref, 1e-4).failures > 0);
    memcpy(bad, out, sizeof(out)); /* out of range */
    bad[2].idx = N;
    CHECK(vs_verify(x, q, N, D, B, K, bad, ref, 1e-4).failures > 0);
  }
  /* Dropping the best hit and keeping a far worse one must fail, on data without ties. */
  vs_generate(x, N, D, VS_DIST_GAUSS, 11, 0);
  vs_generate(q, B, D, VS_DIST_GAUSS, 11, 1);
  vs_cpu_seq(x, q, N, D, B, K, out);
  vs_ground_truth(x, q, N, D, B, K, ref);
  memcpy(bad, out, sizeof(out));
  for (int j = 0; j < K; ++j) { /* a valid, sorted answer made of the ranks K..2K-1 */
    static vs_hit deep[2 * K];
    vs_ground_truth(x, q, N, D, 1, 2 * K, deep);
    bad[j] = deep[K + j];
  }
  CHECK(vs_verify(x, q, N, D, 1, K, bad, ref, 1e-4).failures > 0);
}

/* Shapes straddle cpu_opt's 6-row blocks, 16-query panels and row tiles, plus K = N. */
static void test_cpu_opt(void) {
  static const struct { int n, d, b, k; } cases[] = {
      {1, 1, 1, 1},     {37, 3, 5, 37},   {1000, 33, 7, 1},   {4099, 127, 33, 100},
      {5, 8, 16, 5},    {1543, 1, 17, 64}, {1500, 40, 3, 1024}, {3000, 768, 2, 12},
      {20011, 64, 17, 64}};
  vs_dist dists[] = {VS_DIST_GAUSS, VS_DIST_CLUSTERED, VS_DIST_TIES};
  for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    int n = cases[c].n, d = cases[c].d, b = cases[c].b, k = cases[c].k;
    float *x = malloc((size_t)n * d * sizeof(float)), *q = malloc((size_t)b * d * sizeof(float));
    vs_hit *out = malloc((size_t)b * k * sizeof(vs_hit));
    vs_hit *ref = malloc((size_t)b * k * sizeof(vs_hit));
    CHECK(x && q && out && ref);
    for (int t = 0; t < 3 && x && q && out && ref; ++t) {
      vs_generate(x, n, d, dists[t], 13, 0);
      vs_generate(q, b, d, dists[t], 13, 1);
      CHECK(vs_cpu_opt(x, q, n, d, b, k, out) == VS_OK);
      vs_ground_truth(x, q, n, d, b, k, ref);
      vs_verify_report v = vs_verify(x, q, n, d, b, k, out, ref, 1e-4);
      if (v.failures)
        printf("cpu_opt n=%d d=%d b=%d k=%d dist %d: %s\n", n, d, b, k, t, v.first_error);
      CHECK(v.failures == 0);
    }
    free(x);
    free(q);
    free(out);
    free(ref);
  }
}

int main(void) {
  test_selection();
  test_generator();
  test_fvecs();
  test_cpu_and_verifier();
  test_cpu_opt();
  printf(failures ? "%d test assertion(s) failed\n" : "all CPU tests passed\n", failures);
  return failures != 0;
}
