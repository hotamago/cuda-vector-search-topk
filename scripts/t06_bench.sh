#!/usr/bin/env bash
# T06 experiments in one GPU session, so the Kaggle queue is paid once. Usage: t06_bench.sh OUT.csv
#   0. Randomised correctness test of v3 (scripts/stress_cuda.sh).
#   1. E1 for every GPU version (protocol warmup/iters).
#   2. Batch sweep of v1 and v3 with per-kernel times: the roofline check of docs/de-tai.md, 3.
#   3. N sweep: v3's workspace must stay flat while v1's grows with B * N.
#   4. K sweep and data distributions: what selection inside the fused kernel costs.
#   5. Ablations: contiguous chunks per block (-DV3_CONTIG) against interleaved sub-tiles, and
#      loading each chunk when needed (-DV3_NO_PREFETCH) against prefetching it into registers.
#   6. A sweep of V3_CAP and V3_WAVES, each built as its own impl name.
# Next to OUT.csv it writes kernels.csv (nsys per-kernel GPU times) and clocks.csv (SM clock,
# temperature and power every 500 ms, because a T4 is capped at 70 W and slows down under load).
# A failed step is recorded and the run continues.
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: t06_bench.sh OUT.csv}"
dir="$(dirname "$out")"
kcsv="$dir/kernels.csv"
rc=0
E1=(--n 1000000 --d 128 --b 64 --k 10)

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
  local rep="/tmp/t06_kern_$nrep" tag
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
# Only v3 changes between variant builds, so the other objects of the default build are reused.
objs=$(ls build/common/*.o build/cuda/*.o | grep -v '/v3_fused\.o$')
variant() { # tag defines...: builds bin/vs_cuda_TAG with v3 compiled under the given -D flags
  local tag=$1
  shift
  echo "### build v3 variant $tag"
  # shellcheck disable=SC2086
  nvcc $flags "$@" -c src/cuda/v3_fused.cu -o "build/v3_$tag.o" &&
    nvcc $flags -o "bin/vs_cuda_$tag" $objs "build/v3_$tag.o" -lm
}

echo "### 0. stress"
scripts/stress_cuda.sh v3_fused || rc=1

echo "### 1. E1"
for impl in v0_naive v1_tiled v2_blocktopk v3_fused; do timed bin/vs_cuda "$impl" "${E1[@]}"; done
kernels bin/vs_cuda v3_fused "${E1[@]}"

echo "### 2. batch sweep (roofline)"
for b in 1 2 4 8 16 32 64 128 256 512 1024; do
  for impl in v1_tiled v3_fused; do
    timed bin/vs_cuda "$impl" --n 1000000 --d 128 --b "$b" --k 10
    kernels bin/vs_cuda "$impl" --n 1000000 --d 128 --b "$b" --k 10
  done
done

echo "### 3. N sweep (workspace)"
for n in 100000 10000000; do
  for impl in v1_tiled v3_fused; do timed bin/vs_cuda "$impl" --n "$n" --d 128 --b 64 --k 10; done
done

echo "### 4. K sweep and distributions"
for k in 1 32 100 256 1024; do
  timed bin/vs_cuda v3_fused --n 1000000 --d 128 --b 64 --k "$k"
  kernels bin/vs_cuda v3_fused --n 1000000 --d 128 --b 64 --k "$k"
done
for dist in clustered ties; do timed bin/vs_cuda v3_fused --n 1000000 --d 128 --b 64 --k 100 --dist "$dist"; done

echo "### 5. ablations: row order, prefetch"
# Each variant alternates with the default build, so slow clock drift hits both alike.
for v in contig:-DV3_CONTIG noprefetch:-DV3_NO_PREFETCH; do
  tag=${v%%:*}
  variant "$tag" "${v#*:}" || {
    rc=1
    continue
  }
  for args in "--b 1 --k 10" "--b 16 --k 10" "--b 64 --k 10" "--b 1024 --k 10" "--b 64 --k 100"; do
    for bin_impl in "bin/vs_cuda v3_fused" "bin/vs_cuda_$tag v3_fused_$tag"; do
      # shellcheck disable=SC2086
      timed $bin_impl --n 1000000 --d 128 $args
    done
  done
done

echo "### 6. V3_CAP x V3_WAVES"
for cap in 8 16 32; do
  for w in 1 2; do
    tag="cap${cap}_w${w}"
    variant "$tag" -DV3_TUNE -DV3_CAP=$cap -DV3_WAVES=$w || {
      rc=1
      continue
    }
    timed "bin/vs_cuda_$tag" "v3_fused_$tag" "${E1[@]}"
    timed "bin/vs_cuda_$tag" "v3_fused_$tag" --n 1000000 --d 128 --b 64 --k 100
  done
done
exit "$rc"
