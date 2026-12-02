#!/usr/bin/env bash
# The course forbids existing libraries for the implementation; fail on any known one.
set -u
cd "$(dirname "$0")/.."
pattern='cublas|cusparse|cudnn|cutlass|thrust/|<cub/|cub::|thrust::|faiss|cuvs|raft::|mkl\.h|cblas|openblas|Eigen/'
if grep -RInE --include='*.c' --include='*.h' --include='*.cu' --include='*.cuh' "$pattern" src; then
  echo "FAIL: forbidden library reference in src/ (see docs/de-tai.md, ràng buộc)" >&2
  exit 1
fi
if grep -nE -- '-l(cublas|cusparse|cudnn|faiss|openblas|mkl)' Makefile; then
  echo "FAIL: forbidden library in Makefile" >&2
  exit 1
fi
echo "check-libs: OK"
