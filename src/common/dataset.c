#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "vs_lib.h"

#define VS_CLUSTERS 256
#define VS_CLUSTER_NOISE 0.25
#define VS_PI 3.14159265358979323846

static uint64_t splitmix(uint64_t *s) {
  uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static uint64_t row_state(uint64_t seed, int stream, int64_t row) {
  uint64_t s = seed ^ (0xA24BAED4963EE407ULL * (uint64_t)(stream + 1));
  s ^= 0x9FB21C651E98DF25ULL * (uint64_t)(row + 1);
  (void)splitmix(&s);
  return s;
}

static double uniform01(uint64_t *s) {
  return ((double)(splitmix(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static void gauss_fill(float *row, int d, uint64_t *s, double scale) {
  for (int i = 0; i < d; i += 2) {
    double r = sqrt(-2.0 * log(uniform01(s))), t = 2.0 * VS_PI * uniform01(s);
    row[i] += (float)(scale * r * cos(t));
    if (i + 1 < d) row[i + 1] += (float)(scale * r * sin(t));
  }
}

void vs_normalize_rows(float *x, int64_t n, int d) {
  for (int64_t r = 0; r < n; ++r) {
    float *row = x + (size_t)r * d;
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += (double)row[i] * row[i];
    if (s == 0.0) {
      row[0] = 1.0f;
      continue;
    }
    float inv = (float)(1.0 / sqrt(s));
    for (int i = 0; i < d; ++i) row[i] *= inv;
  }
}

void vs_generate(float *out, int64_t n, int d, vs_dist dist, uint64_t seed, int stream) {
  float *centers = NULL;
  if (dist == VS_DIST_CLUSTERED) {
    centers = calloc((size_t)VS_CLUSTERS * d, sizeof(float));
    if (!centers) { fprintf(stderr, "out of host memory\n"); exit(1); }
    for (int c = 0; c < VS_CLUSTERS; ++c) {
      uint64_t s = row_state(seed, 1000, c);
      gauss_fill(centers + (size_t)c * d, d, &s, 1.0);
    }
    vs_normalize_rows(centers, VS_CLUSTERS, d);
  }
  for (int64_t r = 0; r < n; ++r) {
    float *row = out + (size_t)r * d;
    uint64_t s = row_state(seed, stream, r);
    if (dist == VS_DIST_TIES) {
      for (int i = 0; i < d; ++i) row[i] = (float)((int)(splitmix(&s) % 3) - 1);
      continue;
    }
    for (int i = 0; i < d; ++i) row[i] = 0.0f;
    if (dist == VS_DIST_CLUSTERED) {
      const float *c = centers + (size_t)(splitmix(&s) % VS_CLUSTERS) * d;
      for (int i = 0; i < d; ++i) row[i] = c[i];
      gauss_fill(row, d, &s, VS_CLUSTER_NOISE / sqrt((double)d));
    } else {
      gauss_fill(row, d, &s, 1.0);
    }
  }
  vs_normalize_rows(out, n, d);
  free(centers);
}

float *vs_read_fvecs(const char *path, int64_t limit, int64_t *n_out, int *d_out) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return NULL; }
  int32_t d = 0;
  if (fread(&d, 4, 1, f) != 1 || d <= 0 || d > (1 << 20)) {
    fprintf(stderr, "%s: bad fvecs header\n", path);
    fclose(f);
    return NULL;
  }
  fseek(f, 0, SEEK_END);
  long long bytes = ftell(f);
  fseek(f, 0, SEEK_SET);
  long long rec = 4LL + 4LL * d;
  if (bytes % rec) {
    fprintf(stderr, "%s: size is not a multiple of the record size\n", path);
    fclose(f);
    return NULL;
  }
  int64_t n = bytes / rec;
  if (limit > 0 && limit < n) n = limit;
  float *x = malloc((size_t)n * d * sizeof(float));
  if (!x) { fprintf(stderr, "out of host memory\n"); fclose(f); return NULL; }
  for (int64_t r = 0; r < n; ++r) {
    int32_t dr = 0;
    if (fread(&dr, 4, 1, f) != 1 || dr != d ||
        fread(x + (size_t)r * d, 4, (size_t)d, f) != (size_t)d) {
      fprintf(stderr, "%s: malformed record %lld\n", path, (long long)r);
      free(x);
      fclose(f);
      return NULL;
    }
  }
  fclose(f);
  *n_out = n;
  *d_out = d;
  return x;
}

int vs_load_problem(vs_options *o, float **x, float **q) {
  if (o->base_fvecs) {
    int64_t n = 0, b = 0;
    int d = 0, dq = 0;
    *x = vs_read_fvecs(o->base_fvecs, o->n, &n, &d);
    *q = *x ? vs_read_fvecs(o->query_fvecs, o->b, &b, &dq) : NULL;
    if (!*x || !*q) return 1;
    if (d != dq) { fprintf(stderr, "base d=%d but query d=%d\n", d, dq); return 1; }
    o->n = n;
    o->d = d;
    o->b = (int)b;
    if (o->k > o->n) { fprintf(stderr, "k exceeds the number of base vectors\n"); return 1; }
    vs_normalize_rows(*x, n, d);
    vs_normalize_rows(*q, b, d);
    return 0;
  }
  *x = malloc((size_t)o->n * o->d * sizeof(float));
  *q = malloc((size_t)o->b * o->d * sizeof(float));
  if (!*x || !*q) { fprintf(stderr, "out of host memory\n"); return 1; }
  vs_generate(*x, o->n, o->d, o->dist, o->seed, 0);
  vs_generate(*q, o->b, o->d, o->dist, o->seed, 1);
  return 0;
}
