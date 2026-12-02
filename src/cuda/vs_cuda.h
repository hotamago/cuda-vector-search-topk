/* Plug-in contract for GPU implementations. One implementation lives in one .cu file. */
#ifndef VS_CUDA_H_
#define VS_CUDA_H_

#include <cuda_runtime.h>
#include <stdio.h>

#include "vs.h"

struct vs_gpu_problem {
  int64_t n;
  int d, b, k;
};

struct vs_gpu_impl {
  const char *name, *desc;
  double eps;     /* score tolerance used by the verifier */
  int host_input; /* 1: x, q and out are host pointers and the implementation owns all transfers */
  size_t (*workspace_bytes)(const vs_gpu_problem *p);
  /* x is row-major n*d, q is row-major b*d, out is row-major b*k and sorted with vs_better.
   * Must enqueue on `stream` and must not synchronise it unless host_input is 1. */
  vs_status (*run)(const vs_gpu_problem *p, const float *x, const float *q, vs_hit *out, void *ws,
                   cudaStream_t stream);
};

#define VS_CUDA_TRY(expr)                                                                 \
  do {                                                                                    \
    cudaError_t vs_err_ = (expr);                                                         \
    if (vs_err_ != cudaSuccess) {                                                         \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(vs_err_));    \
      return VS_ERR_CUDA;                                                                 \
    }                                                                                     \
  } while (0)

extern const vs_gpu_impl vs_impl_v0_naive, vs_impl_v1_tiled, vs_impl_v2_blocktopk,
    vs_impl_v3_fused, vs_impl_v4_half, vs_impl_v5_stream, vs_impl_v5_stream_2gpu;

#endif /* VS_CUDA_H_ */
