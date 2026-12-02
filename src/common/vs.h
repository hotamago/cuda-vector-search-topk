/* Shared types and pure helpers. Host-only C and CUDA device code both include this file,
 * so the ordering rule below is identical everywhere. */
#ifndef VS_H_
#define VS_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define VS_HD static __host__ __device__ __forceinline__
#else
#define VS_HD static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VS_MAX_K 1024

typedef struct {
  float score;
  int32_t idx;
} vs_hit;

typedef enum {
  VS_OK = 0,
  VS_ERR_NOT_IMPLEMENTED = 1,
  VS_ERR_UNSUPPORTED = 2,
  VS_ERR_CUDA = 3,
  VS_ERR_OOM = 4
} vs_status;

/* Total order on hits: higher score first, lower index breaks ties. */
VS_HD int vs_better(vs_hit a, vs_hit b) {
  return a.score > b.score || (a.score == b.score && a.idx < b.idx);
}

VS_HD float vs_dot(const float *a, const float *b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) s += a[i] * b[i];
  return s;
}

/* Keeps a[0..*count) sorted best-first with at most k entries. */
VS_HD void vs_sorted_insert(vs_hit *a, int k, int *count, vs_hit h) {
  int c = *count;
  if (c == k) {
    if (!vs_better(h, a[k - 1])) return;
    c = k - 1;
  }
  int j = c;
  while (j > 0 && vs_better(h, a[j - 1])) {
    a[j] = a[j - 1];
    --j;
  }
  a[j] = h;
  *count = c + 1;
}

/* Binary heap whose root is the worst retained hit. */
VS_HD void vs_heap_sift_down(vs_hit *h, int n, int i) {
  for (;;) {
    int l = 2 * i + 1, r = l + 1, w = i;
    if (l < n && vs_better(h[w], h[l])) w = l;
    if (r < n && vs_better(h[w], h[r])) w = r;
    if (w == i) return;
    vs_hit t = h[i];
    h[i] = h[w];
    h[w] = t;
    i = w;
  }
}

VS_HD void vs_heap_push(vs_hit *h, int k, int *count, vs_hit x) {
  int n = *count;
  if (n == k) {
    if (!vs_better(x, h[0])) return;
    h[0] = x;
    vs_heap_sift_down(h, n, 0);
    return;
  }
  int i = n;
  h[i] = x;
  while (i > 0) {
    int p = (i - 1) / 2;
    if (!vs_better(h[p], h[i])) break;
    vs_hit t = h[i];
    h[i] = h[p];
    h[p] = t;
    i = p;
  }
  *count = n + 1;
}

/* Turns a heap into an array sorted best-first, in place. */
VS_HD void vs_heap_sort(vs_hit *h, int n) {
  for (int end = n - 1; end > 0; --end) {
    vs_hit t = h[0];
    h[0] = h[end];
    h[end] = t;
    vs_heap_sift_down(h, end, 0);
  }
}

#ifdef __cplusplus
}
#endif
#endif /* VS_H_ */
