/* Host-side services shared by the C and CUDA executables. */
#ifndef VS_LIB_H_
#define VS_LIB_H_

#include "vs.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { VS_DIST_GAUSS, VS_DIST_CLUSTERED, VS_DIST_TIES } vs_dist;

typedef struct {
  const char *impl;
  int64_t n;
  int d, b, k;
  vs_dist dist;
  uint64_t seed;
  int warmup, iters;
  int verify_queries; /* 0 disables verification */
  double eps;         /* <0 means use the implementation default */
  const char *base_fvecs, *query_fvecs;
  const char *csv;
  int list;
} vs_options;

typedef struct {
  const char *impl, *device;
  const vs_options *opt;
  double h2d_ms, ms_min, ms_median, ms_max;
  double workspace_mb;
  double recall;
  const char *verified; /* PASS, FAIL, SKIP */
  const char *status;   /* OK, NOT_IMPLEMENTED, UNSUPPORTED, OOM, CUDA_ERROR */
} vs_record;

typedef struct {
  int checked_queries;
  int failures;
  double recall;
  char first_error[160];
} vs_verify_report;

int vs_parse_args(int argc, char **argv, vs_options *opt);
const char *vs_dist_name(vs_dist d);

/* Rows are L2-normalised; a row depends only on (seed, stream, row). */
void vs_generate(float *out, int64_t n, int d, vs_dist dist, uint64_t seed, int stream);
void vs_normalize_rows(float *x, int64_t n, int d);
/* Loads at most `limit` rows when limit > 0. Returns malloc'd data, or NULL on error. */
float *vs_read_fvecs(const char *path, int64_t limit, int64_t *n, int *d);
/* Fills x and q from the options, updating n/d/b when loading fvecs. Returns 0 on success. */
int vs_load_problem(vs_options *opt, float **x, float **q);

/* Exact top-k in double precision for the first `queries` queries. */
void vs_ground_truth(const float *x, const float *q, int64_t n, int d, int queries, int k,
                     vs_hit *ref);
vs_verify_report vs_verify(const float *x, const float *q, int64_t n, int d, int queries, int k,
                           const vs_hit *got, const vs_hit *ref, double eps);

double vs_now_ms(void);
double vs_median(double *v, int n);
int vs_csv_append(const vs_record *r);
void vs_print_record(const vs_record *r);

#ifdef __cplusplus
}
#endif
#endif /* VS_LIB_H_ */
