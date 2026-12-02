#include "registry.h"

const vs_gpu_impl *const VS_GPU_IMPLS[] = {
    &vs_impl_v0_naive, &vs_impl_v1_tiled, &vs_impl_v2_blocktopk,
    &vs_impl_v3_fused, &vs_impl_v4_half,  &vs_impl_v5_stream,    &vs_impl_v5_stream_2gpu,
};
const int VS_GPU_IMPL_COUNT = sizeof(VS_GPU_IMPLS) / sizeof(VS_GPU_IMPLS[0]);
