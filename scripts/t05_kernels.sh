#!/usr/bin/env bash
# Per-kernel GPU time of v1 and v2 at E1, so the report can say how much of v2 is still selection.
# Usage: t05_kernels.sh OUT.csv. Next to OUT.csv it writes kernels.csv (nsys kernel summary) and
# clocks.csv (SM clock and power every 500 ms, because the 70 W cap of a T4 skews single runs).
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: t05_kernels.sh OUT.csv}"
if [ -e "$out" ]; then echo "Output already exists: $out" >&2; exit 1; fi
dir="$(dirname "$out")"
kcsv="$dir/kernels.csv"
python="${PYTHON:-python3}"
rc=0
E1=(--n 1000000 --d 128 --b 64 --k 10)

nvidia-smi -i 0 -lms 500 --format=csv \
  --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active \
  >"$dir/clocks.csv" 2>/dev/null &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT

nrep=0
kernels() { # impl args...: nsys kernel summary, one CSV row per kernel, tagged with the config
  local impl=$1
  shift
  command -v nsys >/dev/null || { echo "no nsys on this machine"; rc=1; return; }
  nrep=$((nrep + 1))
  local rep="/tmp/t05_kern_$nrep" tag
  tag=$(echo "$*" | sed 's/--//g')
  echo "### kernel times: $impl $tag"
  if ! nsys profile -t cuda -s none --cpuctxsw=none -o "$rep" --force-overwrite true \
    bin/vs_cuda --impl "$impl" --warmup 1 --iters 5 --verify-queries 1 "$@"; then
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
  cat "${rep}_cuda_gpu_kern_sum.csv"
  [ -f "$kcsv" ] || { printf 'impl,config,'; head -1 "${rep}_cuda_gpu_kern_sum.csv"; } >"$kcsv"
  tail -n +2 "${rep}_cuda_gpu_kern_sum.csv" | sed "s|^|$impl,\"$tag\",|" >>"$kcsv"
}

# End-to-end event timing in the same session, interleaved to expose clock drift.
expected=()
for impl in v1_tiled v2_blocktopk v2_blocktopk v1_tiled; do
  bin/vs_cuda --impl "$impl" "${E1[@]}" --warmup 3 --iters 10 --verify-queries 8 --csv "$out" || rc=1
  expected+=("$impl")
done
"$python" scripts/check_cuda_results.py "$out" "${expected[@]}" || rc=1

for impl in v1_tiled v2_blocktopk v2_blocktopk v1_tiled; do kernels "$impl" "${E1[@]}"; done
# Large K: where the 8-thread blocks of v2 are expected to dominate.
kernels v2_blocktopk --n 1000000 --d 128 --b 64 --k 256

[ "$rc" -eq 0 ] && echo "T05 KERNELS: PASS" || echo "T05 KERNELS: FAIL"
exit "$rc"
