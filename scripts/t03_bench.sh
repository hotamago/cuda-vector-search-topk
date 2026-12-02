#!/usr/bin/env bash
# T03 acceptance and the E1 re-run asked for in T09: cpu_seq, cpu_opt and every GPU version at
# E1 in one Kaggle session, so all speedups share one CPU and one clock state.
# Usage: t03_bench.sh OUT.csv
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: t03_bench.sh OUT.csv}"
e1=(--n 1000000 --d 128 --b 64 --k 10)
rc=0

# The CSV only says "cpu"; the log keeps the model and ISA that cpu_opt was compiled for.
grep -m1 'model name' /proc/cpuinfo
grep -m1 -oE 'avx512f|avx2' /proc/cpuinfo | sort -u | tr '\n' ' '; echo
gcc -march=native -Q --help=target 2>/dev/null | grep -E '^\s+-march=' | head -1

for impl in cpu_seq cpu_opt; do
  bin/vs_cpu --impl "$impl" "${e1[@]}" --warmup 0 --iters 3 --verify-queries 2 --csv "$out" || rc=1
done
bin/vs_cuda --impl all "${e1[@]}" --warmup 3 --iters 10 --verify-queries 8 --csv "$out" || rc=1
exit "$rc"
