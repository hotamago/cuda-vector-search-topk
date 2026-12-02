#!/usr/bin/env bash
# T08 / E8 in one GPU session: databases larger than one GPU's memory, streamed from host memory by
# v5_stream (one GPU) and v5_stream_2gpu (two). Usage: e8_bench.sh OUT.csv
#   0. Randomised correctness test of both versions with small chunks, every query against FP64, so
#      that each run crosses many chunk boundaries and, for the two-GPU version, both devices.
#   1. N = 10^7, which fits in VRAM: v3_fused with the database already resident (its CSV row keeps
#      the one-off copy in h2d_ms) against the streaming versions, whose time includes every copy.
#   2. N such that X exceeds one GPU's memory (about 18 GB at D = 128, as host memory allows):
#      v3_fused must report OOM, the streaming versions must run and verify.
# Each configuration runs B = 64 (E8 in docs/benchmark-protocol.md), then B = 1 and B = 1024: the
# copy of X costs the same for every B, while the search grows with B.
# Next to OUT.csv it writes clocks.csv with both GPUs. A failed step is recorded and the run continues.
set -u
cd "$(dirname "$0")/.."
out="${1:?usage: e8_bench.sh OUT.csv}"
dir="$(dirname "$out")"
rc=0
IMPLS=v3_fused,v5_stream,v5_stream_2gpu

lscpu | grep -E 'Model name|^CPU\(s\)' || true
grep -E 'MemTotal|MemAvailable' /proc/meminfo
nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
nvidia-smi topo -m || true
nvidia-smi -lms 500 --format=csv \
  --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active \
  >"$dir/clocks.csv" 2>/dev/null &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT

echo "== 0. stress, chunks of 3000 rows"
for impl in v5_stream v5_stream_2gpu; do
  VS_V5_CHUNK_ROWS=3000 scripts/stress_cuda.sh "$impl" 30 || rc=1
done

timed() {
  echo "@ $(date -u +%H:%M:%S) $*"
  bin/vs_cuda --impl "$IMPLS" --csv "$out" --verify-queries 8 "$@" || rc=1
}

echo "== 1. N = 10^7, resident against streamed"
for b in 64 1 1024; do
  timed --n 10000000 --d 128 --b "$b" --k 10 --warmup 2 --iters 10
done

echo "== 2. database larger than one GPU"
avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
vram_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0)
# About 6 GB of host memory stays free for the process and the system; at most 36 M rows (18.4 GB).
n_big=$(((avail_kb * 1024 - 6000000000) / 512 / 1000000 * 1000000))
[ "$n_big" -gt 36000000 ] && n_big=36000000
x_bytes=$((n_big * 512))
vram_bytes=$((vram_mib * 1048576))
echo "N = $n_big, X = $x_bytes bytes, VRAM of GPU 0 = $vram_bytes bytes"
if [ "$x_bytes" -le "$vram_bytes" ]; then
  echo "host memory too small for a database larger than VRAM"
  rc=1
else
  for b in 64 1 1024; do
    timed --n "$n_big" --d 128 --b "$b" --k 10 --warmup 1 --iters 5
  done
fi
echo "E8 BENCH: exit $rc"
exit $rc
