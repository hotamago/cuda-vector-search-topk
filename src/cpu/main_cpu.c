#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cpu_impl.h"
#include "vs_lib.h"

static const vs_cpu_impl IMPLS[] = {
    {"cpu_seq", "plain sequential scan with a bounded heap", vs_cpu_seq},
    {"cpu_opt", "cache-blocked sequential scan (T03)", vs_cpu_opt},
};
#define N_IMPLS ((int)(sizeof(IMPLS) / sizeof(IMPLS[0])))

static const char *status_name(vs_status s) {
  return s == VS_OK ? "OK" : s == VS_ERR_NOT_IMPLEMENTED ? "NOT_IMPLEMENTED" : "UNSUPPORTED";
}

int main(int argc, char **argv) {
  vs_options o;
  if (vs_parse_args(argc, argv, &o)) return 2;
  if (o.list) {
    for (int i = 0; i < N_IMPLS; ++i) printf("%-10s %s\n", IMPLS[i].name, IMPLS[i].desc);
    return 0;
  }
  const vs_cpu_impl *impl = NULL;
  for (int i = 0; i < N_IMPLS; ++i)
    if (!strcmp(o.impl, IMPLS[i].name)) impl = &IMPLS[i];
  if (!impl) { fprintf(stderr, "unknown --impl %s (try --list)\n", o.impl); return 2; }

  float *x = NULL, *q = NULL;
  if (vs_load_problem(&o, &x, &q)) return 1;
  vs_hit *out = malloc((size_t)o.b * o.k * sizeof(vs_hit));
  double *times = malloc((size_t)o.iters * sizeof(double));
  if (!out || !times) { fprintf(stderr, "out of host memory\n"); return 1; }

  vs_status st = VS_OK;
  for (int i = 0; i < o.warmup && st == VS_OK; ++i) st = impl->run(x, q, o.n, o.d, o.b, o.k, out);
  double lo = 0, hi = 0, med = 0;
  for (int i = 0; i < o.iters && st == VS_OK; ++i) {
    double t0 = vs_now_ms();
    st = impl->run(x, q, o.n, o.d, o.b, o.k, out);
    times[i] = vs_now_ms() - t0;
  }
  vs_record r = {impl->name, "cpu", &o, 0, 0, 0, 0, 0, 0, "SKIP", status_name(st)};
  int rc = 0;
  if (st == VS_OK) {
    med = vs_median(times, o.iters); /* sorts times */
    lo = times[0];
    hi = times[o.iters - 1];
    r.ms_min = lo;
    r.ms_median = med;
    r.ms_max = hi;
    int nq = o.verify_queries < o.b ? o.verify_queries : o.b;
    if (nq > 0) {
      vs_hit *ref = malloc((size_t)nq * o.k * sizeof(vs_hit));
      if (!ref) { fprintf(stderr, "out of host memory\n"); return 1; }
      vs_ground_truth(x, q, o.n, o.d, nq, o.k, ref);
      vs_verify_report v =
          vs_verify(x, q, o.n, o.d, nq, o.k, out, ref, o.eps >= 0 ? o.eps : 1e-4);
      r.recall = v.recall;
      r.verified = v.failures ? "FAIL" : "PASS";
      if (v.failures) {
        fprintf(stderr, "VERIFY FAIL (%d): %s\n", v.failures, v.first_error);
        rc = 1;
      }
      free(ref);
    }
  } else if (st != VS_ERR_NOT_IMPLEMENTED) {
    rc = 1;
  }
  vs_print_record(&r);
  if (vs_csv_append(&r)) rc = 1;
  free(times);
  free(out);
  free(x);
  free(q);
  return rc;
}
