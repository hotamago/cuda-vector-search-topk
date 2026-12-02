#!/usr/bin/env bash
# Compare v1 and v2 within one T4 session; repeated in reverse order to expose clock drift.
set -eu
cd "$(dirname "$0")/.."
out="${1:?usage: t05_bench.sh OUT.csv}"
# A fresh output prevents old successful rows from masking an incomplete run.
if [ -e "$out" ]; then echo "Output already exists: $out" >&2; exit 1; fi
python="${PYTHON:-python3}"
expected=()
args=(--n 1000000 --d 128 --b 64 --k 10 --warmup 3 --iters 10 --verify-queries 8)
for impl in v1_tiled v2_blocktopk v2_blocktopk v1_tiled; do
  bin/vs_cuda --impl "$impl" "${args[@]}" --csv "$out"
  expected+=("$impl")
  "$python" scripts/check_cuda_results.py "$out" "${expected[@]}"
done
echo "T05 BENCH: PASS"
