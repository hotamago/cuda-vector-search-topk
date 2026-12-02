#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "registry.h"
#include "vs_lib.h"

#define MAIN_CHECK(expr)                                                                \
  do {                                                                                  \
    cudaError_t e_ = (expr);                                                            \
    if (e_ != cudaSuccess) {                                                            \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));       \
      exit(1);                                                                          \
    }                                                                                   \
  } while (0)

static const char *status_name(vs_status s) {
  switch (s) {
    case VS_OK: return "OK";
    case VS_ERR_NOT_IMPLEMENTED: return "NOT_IMPLEMENTED";
    case VS_ERR_UNSUPPORTED: return "UNSUPPORTED";
    case VS_ERR_OOM: return "OOM";
    default: return "CUDA_ERROR";
  }
}

/* --impl takes one name, a comma-separated list, or "all"; selected versions run in registry order
 * on the same data, which matters when generating it takes minutes (E8). */
static int selected(const char *list, const char *name) {
  if (!strcmp(list, "all")) return 1;
  const size_t len = strlen(name);
  for (const char *s = list; *s;) {
    const char *e = strchr(s, ',');
    const size_t n = e ? (size_t)(e - s) : strlen(s);
    if (n == len && !strncmp(s, name, n)) return 1;
    if (!e) break;
    s = e + 1;
  }
  return 0;
}

/* Times one implementation and verifies it. Returns the process exit code contribution. */
static int bench_one(const vs_gpu_impl *impl, vs_options *o, const float *x, const float *q,
                     const vs_hit *ref, int nq, const char *device) {
  vs_gpu_problem p = {o->n, o->d, o->b, o->k};
  size_t x_bytes = (size_t)o->n * o->d * sizeof(float);
  size_t q_bytes = (size_t)o->b * o->d * sizeof(float);
  size_t out_bytes = (size_t)o->b * o->k * sizeof(vs_hit);
  size_t ws_bytes = impl->workspace_bytes(&p);
  vs_record r = {impl->name, device, o, 0, 0, 0, 0, ws_bytes / 1048576.0, 0, "SKIP", "OK"};

  size_t free_b = 0, total_b = 0;
  MAIN_CHECK(cudaMemGetInfo(&free_b, &total_b));
  size_t need = ws_bytes + (impl->host_input ? 0 : x_bytes + q_bytes + out_bytes);
  vs_status st = need > free_b ? VS_ERR_OOM : VS_OK;

  float *d_x = NULL, *d_q = NULL;
  vs_hit *d_out = NULL, *h_out = (vs_hit *)malloc(out_bytes);
  void *d_ws = NULL;
  cudaStream_t stream;
  cudaEvent_t start, stop;
  MAIN_CHECK(cudaStreamCreate(&stream));
  MAIN_CHECK(cudaEventCreate(&start));
  MAIN_CHECK(cudaEventCreate(&stop));
  if (!h_out) { fprintf(stderr, "out of host memory\n"); exit(1); }

  const float *run_x = x, *run_q = q;
  vs_hit *run_out = h_out;
  if (st == VS_OK) {
    if (ws_bytes) MAIN_CHECK(cudaMalloc(&d_ws, ws_bytes));
    if (!impl->host_input) {
      MAIN_CHECK(cudaMalloc(&d_x, x_bytes));
      MAIN_CHECK(cudaMalloc(&d_q, q_bytes));
      MAIN_CHECK(cudaMalloc(&d_out, out_bytes));
      double t0 = vs_now_ms();
      MAIN_CHECK(cudaMemcpy(d_x, x, x_bytes, cudaMemcpyHostToDevice));
      MAIN_CHECK(cudaMemcpy(d_q, q, q_bytes, cudaMemcpyHostToDevice));
      r.h2d_ms = vs_now_ms() - t0;
      run_x = d_x;
      run_q = d_q;
      run_out = d_out;
    }
  }

  double *times = (double *)malloc((size_t)o->iters * sizeof(double));
  if (!times) { fprintf(stderr, "out of host memory\n"); exit(1); }
  for (int i = 0; i < o->warmup && st == VS_OK; ++i) {
    st = impl->run(&p, run_x, run_q, run_out, d_ws, stream);
    if (st == VS_OK) MAIN_CHECK(cudaStreamSynchronize(stream));
  }
  for (int i = 0; i < o->iters && st == VS_OK; ++i) {
    float ms = 0;
    MAIN_CHECK(cudaEventRecord(start, stream));
    st = impl->run(&p, run_x, run_q, run_out, d_ws, stream);
    MAIN_CHECK(cudaEventRecord(stop, stream));
    MAIN_CHECK(cudaEventSynchronize(stop));
    MAIN_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times[i] = ms;
  }

  int rc = 0;
  if (st == VS_OK) {
    r.ms_median = vs_median(times, o->iters); /* sorts times */
    r.ms_min = times[0];
    r.ms_max = times[o->iters - 1];
    if (!impl->host_input) MAIN_CHECK(cudaMemcpy(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost));
    if (nq > 0) {
      vs_verify_report v =
          vs_verify(x, q, o->n, o->d, nq, o->k, h_out, ref, o->eps >= 0 ? o->eps : impl->eps);
      r.recall = v.recall;
      r.verified = v.failures ? "FAIL" : "PASS";
      if (v.failures) {
        fprintf(stderr, "%s VERIFY FAIL (%d): %s\n", impl->name, v.failures, v.first_error);
        rc = 1;
      }
    }
  } else if (st == VS_ERR_CUDA) {
    rc = 1;
  }
  r.status = status_name(st);
  vs_print_record(&r);
  if (vs_csv_append(&r)) rc = 1;

  free(times);
  free(h_out);
  cudaFree(d_x);
  cudaFree(d_q);
  cudaFree(d_out);
  cudaFree(d_ws);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaStreamDestroy(stream);
  return rc;
}

int main(int argc, char **argv) {
  vs_options o;
  if (vs_parse_args(argc, argv, &o)) return 2;
  if (o.list) {
    for (int i = 0; i < VS_GPU_IMPL_COUNT; ++i)
      printf("%-14s %s\n", VS_GPU_IMPLS[i]->name, VS_GPU_IMPLS[i]->desc);
    return 0;
  }
  /* Every listed name must exist, checked before the data is generated: a typo must neither
   * silently drop a version nor cost minutes of generation first. */
  int found = 0, wanted = 1, rc = 0;
  for (int i = 0; i < VS_GPU_IMPL_COUNT; ++i) found += selected(o.impl, VS_GPU_IMPLS[i]->name);
  for (const char *c = o.impl; *c; ++c) wanted += *c == ',';
  if (!found || (strcmp(o.impl, "all") && found != wanted)) {
    fprintf(stderr, "unknown name in --impl %s (try --list)\n", o.impl);
    return 2;
  }
  cudaDeviceProp prop;
  MAIN_CHECK(cudaGetDeviceProperties(&prop, 0));
  float *x = NULL, *q = NULL;
  if (vs_load_problem(&o, &x, &q)) return 1;

  int nq = o.verify_queries < o.b ? o.verify_queries : o.b;
  vs_hit *ref = NULL;
  if (nq > 0) {
    ref = (vs_hit *)malloc((size_t)nq * o.k * sizeof(vs_hit));
    if (!ref) { fprintf(stderr, "out of host memory\n"); return 1; }
    vs_ground_truth(x, q, o.n, o.d, nq, o.k, ref);
  }
  for (int i = 0; i < VS_GPU_IMPL_COUNT; ++i)
    if (selected(o.impl, VS_GPU_IMPLS[i]->name))
      rc |= bench_one(VS_GPU_IMPLS[i], &o, x, q, ref, nq, prop.name);
  free(ref);
  free(x);
  free(q);
  return rc;
}
