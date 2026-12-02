#!/usr/bin/env bash
# Installs the LaTeX engine into .tools/bin (x86_64 Linux). No root needed.
set -euo pipefail
cd "$(dirname "$0")/.."
version=0.15.0
mkdir -p .tools/bin
url="https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40${version}/tectonic-${version}-x86_64-unknown-linux-musl.tar.gz"
curl -fsSL "$url" | tar -xz -C .tools/bin
.tools/bin/tectonic --version
