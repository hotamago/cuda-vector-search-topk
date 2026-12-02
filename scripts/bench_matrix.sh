#!/usr/bin/env bash
# The official experiment matrix (docs/benchmark-protocol.md). Usage: bench_matrix.sh OUT.csv
# A failed configuration is recorded and the run continues.
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: bench_matrix.sh OUT.csv}"
rc=0
gpu() { bin/vs_cuda --impl all --warmup 3 --iters 10 --verify-queries 8 --csv "$out" "$@" || rc=1; }
cpu() { bin/vs_cpu --impl "$1" --warmup 0 --iters 3 --verify-queries 2 --csv "$out" "${@:2}" || rc=1; }

# E1: headline comparison of every version.
for impl in cpu_seq cpu_opt; do cpu "$impl" --n 1000000 --d 128 --b 64 --k 10; done
gpu --n 1000000 --d 128 --b 64 --k 10

# E2: scaling in database size. E3: batch size. E4: K. E5: dimension.
for n in 100000 300000 1000000 3000000 10000000; do gpu --n "$n" --d 128 --b 64 --k 10; done
for b in 1 4 16 64 256 1024; do gpu --n 1000000 --d 128 --b "$b" --k 10; done
for k in 1 10 32 100 256 1024; do gpu --n 1000000 --d 128 --b 64 --k "$k"; done
for d in 32 64 128 256 768; do gpu --n 1000000 --d "$d" --b 64 --k 10; done

# E6: data distribution changes how often the top-k buffer is updated.
for dist in gauss clustered ties; do gpu --n 1000000 --d 128 --b 64 --k 100 --dist "$dist"; done
exit "$rc"
