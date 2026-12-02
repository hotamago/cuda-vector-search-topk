#!/usr/bin/env bash
# Randomised correctness test of one GPU version: every query of every run is checked against the
# FP64 reference. Complements smoke_cuda.sh, whose sizes are fixed. Usage: stress_cuda.sh IMPL [RUNS]
set -u
cd "$(dirname "$0")/.."
impl="${1:?usage: stress_cuda.sh IMPL [RUNS]}"
runs="${2:-60}"
RANDOM=7 # fixed seed: the same configurations on every machine
# Shape switches of v3 (K = 72, 144, 288 with CAP = 16), warp and power-of-two edges.
ks=(1 2 5 10 16 31 32 33 64 72 73 100 128 129 144 145 255 256 257 288 289 500 1000 1024)
dists=(gauss clustered ties)
fail=0
count=0

check() {
  local res
  res=$(bin/vs_cuda --impl "$impl" --warmup 0 --iters 1 "$@" 2>&1)
  local rc=$?
  count=$((count + 1))
  if [ $rc -ne 0 ] || ! grep -q "verify=PASS" <<<"$res"; then
    fail=$((fail + 1))
    echo "FAIL $*: $res"
  fi
}

for _ in $(seq 1 "$runs"); do
  n=$(((RANDOM * 32768 + RANDOM) % 200000 + 1))
  d=$((RANDOM % 200 + 1))
  b=$((RANDOM % 300 + 1))
  k=${ks[$((RANDOM % ${#ks[@]}))]}
  [ "$k" -gt "$n" ] && k=$n
  dist=${dists[$((RANDOM % 3))]}
  [ $((n * b)) -gt 20000000 ] && b=$((20000000 / n + 1))
  check --n "$n" --d "$d" --b "$b" --k "$k" --dist "$dist" --verify-queries "$b"
done
# Edges: K = N, B = 1 with the largest K, tiny N with many queries, wide D, many small queries,
# then each side of v3's three shape switches with a batch that selects the larger tile.
for args in "--n 1024 --d 8 --b 3 --k 1024" "--n 1025 --d 1 --b 70 --k 1024" \
  "--n 65 --d 300 --b 129 --k 65" "--n 300000 --d 96 --b 1 --k 1024" \
  "--n 50000 --d 768 --b 64 --k 10" "--n 5000 --d 16 --b 2000 --k 3" \
  "--n 30000 --d 40 --b 40 --k 72" "--n 30000 --d 40 --b 40 --k 73" \
  "--n 30000 --d 41 --b 20 --k 144" "--n 30000 --d 41 --b 20 --k 145" \
  "--n 30000 --d 42 --b 8 --k 288" "--n 30000 --d 42 --b 8 --k 289"; do
  # shellcheck disable=SC2086
  check $args --dist ties --verify-queries 2000
done
echo "STRESS $impl: $count runs, $fail failures"
[ "$fail" -eq 0 ]
