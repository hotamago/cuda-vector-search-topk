#!/usr/bin/env bash
# T07 experiments in one GPU session: v4_half (FP16 database) against v3_fused. Usage: t07_bench.sh OUT.csv
#   0. Randomised correctness test of v4 (scripts/stress_cuda.sh), every query against FP64.
#   1. E1, v3 / v4 / v4 converting on every call, interleaved over three rounds.
#   2. Batch sweep: halving the bytes of X should help where v3 is bandwidth-bound (small B) and
#      matter little where it is compute-bound (docs/de-tai.md, 3; report/sections/parallel.tex).
#   3. Dimension and size sweeps, and K = 100 with the three distributions (recall under ties).
#   4. Per-kernel times (nsys) at B = 1, 64 and 1024, so the fused kernels compare without the merge.
# Next to OUT.csv it writes kernels.csv, clocks.csv (the T4 is capped at 70 W) and the CPU model.
# A failed step is recorded and the run continues.
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: t07_bench.sh OUT.csv}"
dir="$(dirname "$out")"
kcsv="$dir/kernels.csv"
rc=0
E1=(--n 1000000 --d 128 --b 64 --k 10)

lscpu | grep -E 'Model name|^CPU\(s\)' || true
nvidia-smi -i 0 -lms 500 --format=csv \
  --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active \
  >"$dir/clocks.csv" 2>/dev/null &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT

timed() { # bin impl args...
  local bin=$1 impl=$2
  shift 2
  echo "@ $(date -u +%H:%M:%S)"
  "$bin" --impl "$impl" --warmup 3 --iters 10 --verify-queries 8 --csv "$out" "$@" || rc=1
}

nrep=0
kernels() { # bin impl args...: nsys kernel summary, one CSV row per kernel, tagged with the config
  local bin=$1 impl=$2
  shift 2
  command -v nsys >/dev/null || { echo "no nsys on this machine"; return 0; }
  nrep=$((nrep + 1))
  local rep="/tmp/t07_kern_$nrep" tag
  tag=$(echo "$*" | sed 's/--//g')
  if ! nsys profile -t cuda -s none --cpuctxsw=none -o "$rep" --force-overwrite true \
    "$bin" --impl "$impl" --warmup 1 --iters 5 --verify-queries 0 "$@" >/dev/null 2>&1; then
    echo "nsys profile failed for $impl $tag"
    rc=1
    return
  fi
  nsys stats -r cuda_gpu_kern_sum -f csv -o "$rep" --force-overwrite true --force-export true \
    "$rep.nsys-rep" >/dev/null 2>&1
  if [ ! -f "${rep}_cuda_gpu_kern_sum.csv" ]; then
    echo "nsys stats produced no csv for $impl $tag"
    rc=1
    return
  fi
  [ -f "$kcsv" ] || { printf 'impl,config,'; head -1 "${rep}_cuda_gpu_kern_sum.csv"; } >"$kcsv"
  tail -n +2 "${rep}_cuda_gpu_kern_sum.csv" | sed "s|^|$impl,\"$tag\",|" >>"$kcsv"
}

export PATH="/usr/local/cuda/bin:$PATH"
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
flags="-O3 -std=c++17 -arch=sm_${arch:-75} -lineinfo -Isrc/common -Isrc/cuda -Xcompiler -Wall"
# Only v4 changes in the variant build, so the other objects of the default build are reused.
objs=$(ls build/common/*.o build/cuda/*.o | grep -v '/v4_half\.o$')
echo "### build v4 variant convert"
conv=0
# shellcheck disable=SC2086
nvcc $flags -DV4_CONVERT_EACH -c src/cuda/v4_half.cu -o build/v4_convert.o &&
  nvcc $flags -o bin/vs_cuda_convert $objs build/v4_convert.o -lm && conv=1 || rc=1

echo "### 0. stress"
scripts/stress_cuda.sh v4_half || rc=1

echo "### 1. E1, interleaved"
for round in 1 2 3; do
  echo "round $round"
  timed bin/vs_cuda v3_fused "${E1[@]}"
  timed bin/vs_cuda v4_half "${E1[@]}"
  [ "$conv" = 1 ] && timed bin/vs_cuda_convert v4_half_convert "${E1[@]}"
done

echo "### 2. batch sweep"
for b in 1 2 4 8 16 32 64 128 256 1024; do
  for impl in v3_fused v4_half; do timed bin/vs_cuda "$impl" --n 1000000 --d 128 --b "$b" --k 10; done
done

echo "### 3. D, N, distributions"
for d in 32 64 256 768; do
  for impl in v3_fused v4_half; do timed bin/vs_cuda "$impl" --n 1000000 --d "$d" --b 64 --k 10; done
done
for n in 100000 10000000; do
  for impl in v3_fused v4_half; do timed bin/vs_cuda "$impl" --n "$n" --d 128 --b 64 --k 10; done
done
for dist in gauss clustered ties; do
  for impl in v3_fused v4_half; do
    timed bin/vs_cuda "$impl" --n 1000000 --d 128 --b 64 --k 100 --dist "$dist"
  done
done

echo "### 4. per-kernel times"
for b in 1 64 1024; do
  for impl in v3_fused v4_half; do kernels bin/vs_cuda "$impl" --n 1000000 --d 128 --b "$b" --k 10; done
done
[ "$conv" = 1 ] && kernels bin/vs_cuda_convert v4_half_convert "${E1[@]}"
exit "$rc"
