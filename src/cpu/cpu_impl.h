#ifndef CPU_IMPL_H_
#define CPU_IMPL_H_

#include "vs.h"

typedef struct {
  const char *name, *desc;
  vs_status (*run)(const float *x, const float *q, int64_t n, int d, int b, int k, vs_hit *out);
} vs_cpu_impl;

vs_status vs_cpu_seq(const float *x, const float *q, int64_t n, int d, int b, int k, vs_hit *out);
vs_status vs_cpu_opt(const float *x, const float *q, int64_t n, int d, int b, int k, vs_hit *out);

#endif /* CPU_IMPL_H_ */
