#!/usr/bin/env bash
# Check every query, including large-K final merges; v2 supports only K <= 256.
set -euo pipefail
cd "$(dirname "$0")/.."
runs="${1:-30}"
[[ "$runs" =~ ^[0-9]+$ ]] || { echo "usage: t05_stress.sh [RUNS]" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python="${PYTHON:-python3}"
RANDOM=7
count=0
check() {
  rm -f -- "$tmp/results.csv"
  echo "--- v2 stress $*"
  bin/vs_cuda --impl v2_blocktopk --warmup 0 --iters 1 --verify-queries 65535 \
    "$@" --csv "$tmp/results.csv"
  "$python" scripts/check_cuda_results.py "$tmp/results.csv" v2_blocktopk
  count=$((count + 1))
}

# Both sides of every dispatch switch, and a final chunk with fewer than K candidates.
ks=(1 2 3 4 5 8 9 16 17 32 33 64 65 128 129 255 256)
for n in 8191 8192 8193 16385; do
  for k in "${ks[@]}"; do
    for dist in gauss ties; do
      check --n "$n" --d 33 --b 3 --k "$k" --dist "$dist"
    done
  done
done
for k in 129 256; do
  for dist in gauss ties; do
    check --n 200000 --d 65 --b 3 --k "$k" --dist "$dist"
  done
done
check --n 256 --d 1 --b 5 --k 256 --dist ties
check --n 8193 --d 768 --b 1 --k 256
check --n 37 --d 3 --b 129 --k 37 --dist ties

dists=(gauss clustered ties)
for ((i=0; i<runs; i++)); do
  n=$(((RANDOM * 32768 + RANDOM) % 200000 + 1))
  d=$((RANDOM % 200 + 1))
  b=$((RANDOM % 5 + 1))
  k=${ks[$((RANDOM % ${#ks[@]}))]}
  [ "$k" -le "$n" ] || k=$n
  dist=${dists[$((RANDOM % ${#dists[@]}))]}
  check --n "$n" --d "$d" --b "$b" --k "$k" --dist "$dist"
done
echo "T05 STRESS: PASS ($count runs)"
