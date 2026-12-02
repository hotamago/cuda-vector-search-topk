#!/usr/bin/env bash
# Runs every implemented GPU version on sizes chosen to break tiling and tie handling.
set -uo pipefail
cd "$(dirname "$0")/.."
bin/vs_cuda --list || exit 1
tmp=$(mktemp -d) || exit 1
trap 'rm -rf -- "$tmp"' EXIT
python="${PYTHON:-python3}"
fail=0
run() {
  local impl=$1
  shift
  local expected=("$impl")
  # Only the two-GPU version may skip, and only as UNSUPPORTED on a machine with one GPU.
  local allowed=(--allow-unsupported v5_stream_2gpu)
  if [ "$impl" = all ]; then
    expected=(v0_naive v1_tiled v2_blocktopk v3_fused v4_half v5_stream v5_stream_2gpu)
  fi
  echo "--- $*"
  rm -f -- "$tmp/results.csv"
  if ! bin/vs_cuda --impl "$impl" --warmup 1 --iters 1 --verify-queries 64 \
      "$@" --csv "$tmp/results.csv"; then
    fail=1
  fi
  "$python" scripts/check_cuda_results.py "$tmp/results.csv" "${expected[@]}" \
    "${allowed[@]}" || fail=1
}
run all --n 1 --d 1 --b 1 --k 1
run all --n 37 --d 3 --b 5 --k 37
run all --n 1000 --d 33 --b 7 --k 1
run all --n 4099 --d 127 --b 33 --k 100
run all --n 100003 --d 128 --b 16 --k 10 --dist clustered
run all --n 20011 --d 64 --b 17 --k 64 --dist ties
run all --n 1009 --d 33 --b 5 --k 256 --dist ties
# Exercise every v2 dispatch capacity and both sides of its 8192-vector chunk boundary.
for k in 2 3 5 17; do
  run v2_blocktopk --n 8193 --d 33 --b 3 --k "$k"
done
run v2_blocktopk --n 8191 --d 33 --b 3 --k 128 --dist ties
run v2_blocktopk --n 8192 --d 33 --b 3 --k 129 --dist ties
run v2_blocktopk --n 8193 --d 33 --b 3 --k 256 --dist ties
run v2_blocktopk --n 200000 --d 33 --b 3 --k 256
# v5 with tiny chunks, so that the copy pipeline, the stream rotation and the merges across chunks
# and GPUs all run; with ties, a wrong index offset or merge order shows up as a failure. The
# chunk size 1 case gives N / K chunks, each holding the minimum of K rows.
for impl in v5_stream v5_stream_2gpu; do
  VS_V5_CHUNK_ROWS=1000 run "$impl" --n 20011 --d 64 --b 17 --k 64 --dist ties
  VS_V5_CHUNK_ROWS=300 run "$impl" --n 4099 --d 127 --b 33 --k 100
  VS_V5_CHUNK_ROWS=1 run "$impl" --n 1009 --d 33 --b 5 --k 256 --dist ties
  VS_V5_CHUNK_ROWS=4096 run "$impl" --n 100003 --d 128 --b 16 --k 10 --dist clustered
done
if [ "$fail" -ne 0 ]; then echo "SMOKE: FAIL"; exit 1; fi
echo "SMOKE: PASS"
