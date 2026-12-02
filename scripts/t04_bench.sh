#!/usr/bin/env bash
# T04 experiments in one GPU session, so the Kaggle queue is paid once. Usage: t04_bench.sh OUT.csv
#   1. E1 timing of v0_naive and v1_tiled (protocol warmup/iters).
#   2. Per-kernel GPU time, because end-to-end time is dominated by the shared naive selection
#      and would hide what tiling changes.
#   3. A sweep of v1 tile parameters, each built as its own binary with its own impl name.
# A failed step is recorded and the run continues.
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: t04_bench.sh OUT.csv}"
E1=(--n 1000000 --d 128 --b 64 --k 10)
rc=0

timed() { "$1" --impl "$2" --warmup 3 --iters 10 --verify-queries 8 --csv "$out" "${E1[@]}" || rc=1; }

kernels() { # bin impl: GPU time per kernel; nsys only traces, ncu needs counter permissions
  local rep=/tmp/t04_$2
  echo "### kernel times: $2"
  if command -v nsys >/dev/null; then
    nsys profile -t cuda -s none --cpuctxsw=none -o "$rep" --force-overwrite true \
      "$1" --impl "$2" --warmup 1 --iters 5 --verify-queries 1 "${E1[@]}" >/dev/null &&
      nsys stats -r cuda_gpu_kern_sum "$rep.nsys-rep" || rc=1
  elif command -v ncu >/dev/null; then
    ncu --metrics gpu__time_duration.sum \
      "$1" --impl "$2" --warmup 1 --iters 2 --verify-queries 1 "${E1[@]}" || rc=1
  else
    echo "no nsys or ncu on this machine"
  fi
}

export PATH="/usr/local/cuda/bin:$PATH"
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
flags="-O3 -std=c++17 -arch=sm_${arch:-75} -lineinfo -Isrc/common -Isrc/cuda -Xcompiler -Wall"

cp bin/vs_cuda bin/vs_cuda_default
for impl in v0_naive v1_tiled; do timed bin/vs_cuda_default "$impl"; done
for impl in v0_naive v1_tiled; do kernels bin/vs_cuda_default "$impl"; done

# TD RQ RN; tile is (16*RQ) x (16*RN). 16 4 4 repeats the default to check the tuned build.
for cfg in "16 4 4" "8 4 4" "32 4 4" "16 2 2" "16 8 4" "16 4 8" "16 8 8" "8 8 8" "32 8 8"; do
  set -- $cfg
  tag="td$1_rq$2_rn$3"
  echo "### build v1_tiled_$tag"
  if ! make -s cuda BUILD="build/$tag" NVFLAGS="$flags -DV1_TUNE -DV1_TD=$1 -DV1_RQ=$2 -DV1_RN=$3"; then
    rc=1
    continue
  fi
  cp bin/vs_cuda "bin/vs_cuda_$tag"
  timed "bin/vs_cuda_$tag" "v1_tiled_$tag"
  kernels "bin/vs_cuda_$tag" "v1_tiled_$tag"
done
exit "$rc"
