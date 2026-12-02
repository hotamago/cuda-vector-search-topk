/* Strongest single-threaded C baseline (T03): the same contract as vs_cpu_seq, no BLAS.
 *
 * Scores are computed like a GEMM micro-kernel: a block of ROWS database rows against a panel
 * of LANES queries, with ROWS*LANES independent accumulators. Vectorising across queries rather
 * than across D keeps each score summed in plain j = 0..D-1 order, so SIMD needs no -ffast-math.
 * Scores still differ from cpu_seq in the last bit: here every step is a fused multiply-add,
 * while GCC compiles cpu_seq's reduction as a rounded multiply followed by a rounded add.
 *
 * Blocking: a tile of X (ROW_TILE_BYTES) is read from DRAM once and reused by every query panel
 * while it sits in L2; the transposed query panel (D*LANES floats) is reused by every row block.
 * X therefore crosses the memory bus once instead of B times.
 *
 * Selection: rows are visited in increasing index order for every query, so once a heap holds K
 * hits a later row can only enter with a strictly higher score than the root. One comparison
 * against that threshold rejects almost every candidate before the heap is touched.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cpu_impl.h"

/* GCC/Clang vector extension, not a library: lowered to AVX2, AVX-512 or SSE by -march. Plain
 * nested loops were vectorised along j by GCC 13 with the accumulators spilled to the stack. */
typedef float vf8 __attribute__((vector_size(32)));

/* 6 rows x 2 vectors = 12 accumulators, leaving 4 of the 16 AVX2 registers for the two query
 * vectors and the broadcast row value. */
enum { ROWS = 6, VECS = 2, LANES = 8 * VECS };
#define ROW_TILE_BYTES (128 * 1024)

/* acc[r][l] = dot(x row r, query l); qt is one panel laid out as qt[j * LANES + l]. */
static void score_block(const float *restrict x, int d, const float *restrict qt,
                        float acc[ROWS][LANES]) {
  vf8 a[ROWS][VECS] = {{{0}}};
  for (int j = 0; j < d; ++j) {
    vf8 q0, q1; /* memcpy, not a vf8* cast: avoids strict-aliasing UB, still one vector load */
    memcpy(&q0, qt + (size_t)j * LANES, sizeof(q0));
    memcpy(&q1, qt + (size_t)j * LANES + 8, sizeof(q1));
#pragma GCC unroll 6
    for (int r = 0; r < ROWS; ++r) {
      float xv = x[(size_t)r * d + j];
      a[r][0] += xv * q0;
      a[r][1] += xv * q1;
    }
  }
  memcpy(acc, a, sizeof(a));
}

/* Rows [first, first+rows) against one query panel. Padded lanes carry thr = +inf. */
static void select_block(float acc[ROWS][LANES], int64_t first, int rows, int k, int lanes,
                         vs_hit *heaps, int *count, float *thr) {
  for (int r = 0; r < rows; ++r) {
    int64_t idx = first + r;
    /* Branch-free test vectorises; the heap is only reached on the rare hit. */
    int any = idx < k;
    for (int l = 0; l < LANES; ++l) any |= acc[r][l] > thr[l];
    if (!any) continue;
    for (int l = 0; l < lanes; ++l) {
      if (idx >= k && !(acc[r][l] > thr[l])) continue;
      vs_hit h = {acc[r][l], (int32_t)idx};
      vs_hit *heap = heaps + (size_t)l * k;
      vs_heap_push(heap, k, &count[l], h);
      if (count[l] == k) thr[l] = heap[0].score;
    }
  }
}

vs_status vs_cpu_opt(const float *x, const float *q, int64_t n, int d, int b, int k, vs_hit *out) {
  int panels = (b + LANES - 1) / LANES, bpad = panels * LANES;
  float *qt = aligned_alloc(64, (size_t)bpad * d * sizeof(float));
  float *thr = malloc((size_t)bpad * sizeof(float));
  int *count = calloc((size_t)bpad, sizeof(int));
  float *tail = calloc((size_t)ROWS * d, sizeof(float));
  if (!qt || !thr || !count || !tail) {
    free(qt);
    free(thr);
    free(count);
    free(tail);
    return VS_ERR_OOM;
  }
  for (int p = 0; p < panels; ++p)
    for (int j = 0; j < d; ++j)
      for (int l = 0; l < LANES; ++l) {
        int qi = p * LANES + l;
        qt[((size_t)p * d + j) * LANES + l] = qi < b ? q[(size_t)qi * d + j] : 0.0f;
      }
  for (int qi = 0; qi < bpad; ++qi) thr[qi] = qi < b ? -INFINITY : INFINITY;

  int64_t tile = ROW_TILE_BYTES / ((int64_t)d * sizeof(float)) / ROWS * ROWS;
  if (tile < ROWS) tile = ROWS;
  float acc[ROWS][LANES];
  for (int64_t t0 = 0; t0 < n; t0 += tile) {
    int64_t t1 = t0 + tile < n ? t0 + tile : n;
    for (int p = 0; p < panels; ++p) {
      int q0 = p * LANES, lanes = b - q0 < LANES ? b - q0 : LANES;
      const float *panel = qt + (size_t)p * d * LANES;
      vs_hit *heaps = out + (size_t)q0 * k;
      for (int64_t r0 = t0; r0 < t1; r0 += ROWS) {
        int rows = t1 - r0 < ROWS ? (int)(t1 - r0) : ROWS;
        const float *xb = x + (size_t)r0 * d;
        if (rows < ROWS) { /* zero-padded copy keeps a single fixed-size kernel */
          memcpy(tail, xb, (size_t)rows * d * sizeof(float));
          xb = tail;
        }
        score_block(xb, d, panel, acc);
        select_block(acc, r0, rows, k, lanes, heaps, count + q0, thr + q0);
      }
    }
  }
  for (int qi = 0; qi < b; ++qi) vs_heap_sort(out + (size_t)qi * k, count[qi]);
  free(qt);
  free(thr);
  free(count);
  free(tail);
  return VS_OK;
}
