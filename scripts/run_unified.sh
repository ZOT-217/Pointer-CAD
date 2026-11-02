#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/root/miniconda/envs/zero2cad-rp/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${QWEN35_RUNTIME:-/mnt/afs/L202500475/Pointer-CAD-qwen35-backbone-20261102/.runtime}:$ROOT:$ROOT/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch
exec /root/miniconda/envs/zero2cad-rp/bin/python -u "$@"
