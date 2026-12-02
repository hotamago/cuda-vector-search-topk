#!/usr/bin/env bash
# Builds report/main.pdf and slides/slides.pdf. Usage: scripts/build_docs.sh [report|slides|all]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
tectonic_bin="$(command -v tectonic || true)"
for c in "$root/.tools/bin/tectonic" "$root/../.tools/bin/tectonic"; do
  if [ -z "$tectonic_bin" ] && [ -x "$c" ]; then tectonic_bin="$c"; fi
done
if [ -z "$tectonic_bin" ]; then
  echo "tectonic not found; run scripts/install_tectonic.sh or compile on Overleaf (XeLaTeX)" >&2
  exit 1
fi
target="${1:-all}"
if [ "$target" = report ] || [ "$target" = all ]; then (cd "$root/report" && "$tectonic_bin" main.tex); fi
if [ "$target" = slides ] || [ "$target" = all ]; then (cd "$root/slides" && "$tectonic_bin" slides.tex); fi
