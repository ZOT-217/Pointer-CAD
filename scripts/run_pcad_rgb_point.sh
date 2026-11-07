#!/usr/bin/env bash
# Portable runtime wrapper; override paths when staging into the PhD workspace.
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PCAD_ROOT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DGLBACKEND=pytorch
export PYTHONPATH="${PCAD_RUNTIME:-/mnt/afs/L202500475/Pointer-CAD-qwen35-backbone-20261102/.runtime}:$PCAD_ROOT:${PCAD_CRS_SRC:-/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PCAD_TORCH_LIB:-/root/miniconda/envs/zero2cad-rp/lib}:${LD_LIBRARY_PATH:-}"
exec "${PCAD_PYTHON:-/mnt/afs/L202500475/Pointer-CAD-qwen35-utonia-small-20261104/.venv/bin/python}" -u "$@"
