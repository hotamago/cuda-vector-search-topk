#!/usr/bin/env bash
# T06, power-cap check on the T4. Usage: t06_power.sh OUT.csv
# A T4 is capped at 70 W: a kernel that runs back to back soon gets a lower SM clock. In v1 the
# score kernel runs between long selection kernels that draw little power, so it may see higher
# clocks than v3, whose kernels run back to back. To compare them under the same load, this builds
# v1 without its selection launch (impl v1_scoreonly: its output is not an answer, so it is only
# profiled into kernels.csv, never timed into OUT.csv) and profiles it and v3 back to back, three
# times in alternation, with the SM clock logged every 100 ms into clocks.csv. Lines "@ start" and
# "@ end" in the log delimit each profiled run for matching with the clock log.
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: t06_power.sh OUT.csv}"
dir="$(dirname "$out")"
kcsv="$dir/kernels.csv"
rc=0
P=(--n 1000000 --d 128)

nvidia-smi -i 0 -lms 100 --format=csv \
  --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active \
  >"$dir/clocks.csv" 2>/dev/null &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT

nrep=0
kernels() { # bin impl tag args...: 5 + 40 launches under nsys, one CSV row per kernel
  local bin=$1 impl=$2 tag=$3
  shift 3
  nrep=$((nrep + 1))
  local rep="/tmp/t06p_kern_$nrep"
  echo "@ start $(date -u +%H:%M:%S.%N) $impl $tag"
  nsys profile -t cuda -s none --cpuctxsw=none -o "$rep" --force-overwrite true \
    "$bin" --impl "$impl" --warmup 5 --iters 40 --verify-queries 0 "${P[@]}" "$@" >/dev/null 2>&1 ||
    { echo "nsys profile failed for $impl $tag"; rc=1; return; }
  echo "@ end $(date -u +%H:%M:%S.%N) $impl $tag"
  nsys stats -r cuda_gpu_kern_sum -f csv -o "$rep" --force-overwrite true --force-export true \
    "$rep.nsys-rep" >/dev/null 2>&1
  [ -f "${rep}_cuda_gpu_kern_sum.csv" ] || { echo "nsys stats produced no csv for $impl $tag"; rc=1; return; }
  [ -f "$kcsv" ] || { printf 'impl,config,'; head -1 "${rep}_cuda_gpu_kern_sum.csv"; } >"$kcsv"
  tail -n +2 "${rep}_cuda_gpu_kern_sum.csv" | sed "s|^|$impl,\"$tag\",|" >>"$kcsv"
}

export PATH="/usr/local/cuda/bin:$PATH"
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
flags="-O3 -std=c++17 -arch=sm_${arch:-75} -lineinfo -Isrc/common -Isrc/cuda -Xcompiler -Wall"
sed -e '/topk_naive<<</d' -e 's/"v1_tiled"/"v1_scoreonly"/' src/cuda/v1_tiled.cu >build/v1_scoreonly.cu
objs=$(ls build/common/*.o build/cuda/*.o | grep -v '/v1_tiled\.o$')
# shellcheck disable=SC2086
nvcc $flags -c build/v1_scoreonly.cu -o build/v1_scoreonly.o &&
  nvcc $flags -o bin/vs_cuda_v1s $objs build/v1_scoreonly.o -lm || exit 1

for r in 1 2 3; do
  for b in 64 1024; do
    kernels bin/vs_cuda_v1s v1_scoreonly "n 1000000 d 128 b $b k 10 rep $r" --b "$b" --k 10
    kernels bin/vs_cuda v3_fused "n 1000000 d 128 b $b k 10 rep $r" --b "$b" --k 10
  done
  kernels bin/vs_cuda v3_fused "n 1000000 d 128 b 64 k 1 rep $r" --b 64 --k 1
done

# Verified rows of the same problems, under the protocol (3 + 10 launches).
for impl in v1_tiled v3_fused; do
  bin/vs_cuda --impl "$impl" --warmup 3 --iters 10 --verify-queries 8 --csv "$out" "${P[@]}" \
    --b 64 --k 10 || rc=1
done
exit "$rc"
