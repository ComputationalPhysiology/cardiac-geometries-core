#!/usr/bin/env bash
# Build the docs locally exactly as CI does (.github/workflows/build_docs.yml):
# same container, same system packages, same jupyter-book command.
# Usage: scripts/build_docs.sh   (from the repository root; needs Docker)
set -euo pipefail

docker run --rm -v "$PWD":/work -w /work ghcr.io/fenics/dolfinx/lab:stable bash -c '
  apt-get update && apt-get install -y libosmesa6 libgl1 &&
  python3 -m pip install ".[docs]" &&
  jupyter-book build -W --keep-going .
'
echo "Built: _build/html/index.html"
