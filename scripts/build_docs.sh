#!/usr/bin/env bash
# Build the docs locally exactly as CI does (.github/workflows/build_docs.yml):
# same container, same system packages, same jupyter-book command.
# Usage: scripts/build_docs.sh   (needs Docker; runs from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."

# The container runs as root; hand what it writes in the checkout back to the caller.
docker run --rm -v "$PWD":/work -w /work -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  ghcr.io/fenics/dolfinx/lab:stable bash -c '
  status=0
  apt-get update &&
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libosmesa6 libgl1 &&
    python3 -m pip install ".[docs]" &&
    jupyter-book build -W --keep-going . || status=$?
  chown -R "$HOST_UID:$HOST_GID" _build build src/*.egg-info 2>/dev/null || true
  exit $status
'
echo "Built: _build/html/index.html"
