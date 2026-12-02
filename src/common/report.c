#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vs_lib.h"

double vs_now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

double vs_median(double *v, int n) {
  qsort(v, (size_t)n, sizeof(double), cmp_double);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* Throughput metrics are derived here so that every implementation reports them identically.
 * gbytes counts one read of the database and queries plus one write of the results. */
static void metrics(const vs_record *r, double *qps, double *gflops, double *gbps) {
  const vs_options *o = r->opt;
  double s = r->ms_median / 1e3;
  double bytes = 4.0 * o->n * o->d + 4.0 * o->b * o->d + 8.0 * o->b * o->k;
  *qps = s > 0 ? o->b / s : 0;
  *gflops = s > 0 ? 2.0 * o->n * o->d * o->b / s / 1e9 : 0;
  *gbps = s > 0 ? bytes / s / 1e9 : 0;
}

int vs_csv_append(const vs_record *r) {
  const vs_options *o = r->opt;
  if (!o->csv) return 0;
  FILE *probe = fopen(o->csv, "r");
  int exists = probe != NULL;
  if (probe) fclose(probe);
  FILE *f = fopen(o->csv, "a");
  if (!f) { perror(o->csv); return 1; }
  if (!exists)
    fprintf(f,
            "timestamp,git_sha,member,device,impl,n,d,b,k,dist,seed,data,warmup,iters,h2d_ms,"
            "ms_min,ms_median,ms_max,qps,gflops,gbps,workspace_mb,recall,verified,status\n");
  char ts[32];
  time_t now = time(NULL);
  strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%SZ", gmtime(&now));
  const char *sha = getenv("VS_GIT_SHA"), *member = getenv("VS_MEMBER");
  double qps, gflops, gbps;
  metrics(r, &qps, &gflops, &gbps);
  fprintf(f, "%s,%s,%s,\"%s\",%s,%lld,%d,%d,%d,%s,%llu,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.6f,%s,%s\n",
          ts, sha ? sha : "unknown", member ? member : "unknown", r->device, r->impl,
          (long long)o->n, o->d, o->b, o->k, vs_dist_name(o->dist), (unsigned long long)o->seed,
          o->base_fvecs ? "fvecs" : "synthetic", o->warmup, o->iters, r->h2d_ms, r->ms_min,
          r->ms_median, r->ms_max, qps, gflops, gbps, r->workspace_mb, r->recall, r->verified,
          r->status);
  fclose(f);
  return 0;
}

void vs_print_record(const vs_record *r) {
  double qps, gflops, gbps;
  metrics(r, &qps, &gflops, &gbps);
  printf("%-14s status=%s verify=%s recall=%.4f median=%.3f ms min=%.3f ms qps=%.1f "
         "gflops=%.1f gbps=%.1f ws=%.1f MB\n",
         r->impl, r->status, r->verified, r->recall, r->ms_median, r->ms_min, qps, gflops, gbps,
         r->workspace_mb);
}
