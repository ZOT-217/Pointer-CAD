#!/usr/bin/env bash
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PCAD_ROOT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DGLBACKEND=pytorch
export PYTHONPATH="$PCAD_ROOT:/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src:${PYTHONPATH:-}"
if [[ "${1:-}" == "--model" ]]; then
  shift
  export PYTHONPATH="/mnt/afs/L202500475/Pointer-CAD-qwen35-backbone-20261102/.runtime:$PYTHONPATH"
  export LD_LIBRARY_PATH="/root/miniconda/envs/zero2cad-rp/lib:${LD_LIBRARY_PATH:-}"
  exec "${PCAD_PYTHON:-/root/miniconda/envs/zero2cad-rp/bin/python}" -u "$@"
fi
exec /root/miniconda/envs/cadquery2crs/bin/python -u "$@"
