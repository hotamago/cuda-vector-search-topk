#!/usr/bin/env bash
# E7 (T02): the E1 comparison on real embeddings instead of synthetic Gaussian data.
# Fetches each dataset first, so the first run needs internet. Usage: e7_bench.sh OUT.csv [DATA_DIR]
# A failed configuration is recorded and the run continues.
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: e7_bench.sh OUT.csv [DATA_DIR]}"
data="${2:-data}"
# --n caps the rows read from a .fvecs file; this cap exceeds every dataset, so all rows load.
all_rows=100000000
rc=0
for ds in glove-100 sift-128; do
  python3 scripts/fetch_dataset.py "$ds" --out "$data" || { rc=1; continue; }
  files=(--base-fvecs "$data/${ds}_base.fvecs" --query-fvecs "$data/${ds}_query.fvecs"
         --n "$all_rows" --b 64)
  for k in 10 100; do
    for impl in cpu_seq cpu_opt; do
      bin/vs_cpu --impl "$impl" "${files[@]}" --k "$k" --warmup 0 --iters 3 --verify-queries 2 \
        --csv "$out" || rc=1
    done
    bin/vs_cuda --impl all "${files[@]}" --k "$k" --warmup 3 --iters 10 --verify-queries 8 \
      --csv "$out" || rc=1
  done
done
exit "$rc"
