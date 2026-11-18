#!/usr/bin/env bash
# Portable runtime wrapper; override paths when staging into the PhD workspace.
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PCAD_ROOT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DGLBACKEND=pytorch
export PYTHONPATH="${PCAD_RUNTIME:-/mnt/afs/L202500475/experiments/runtime/qwen35}:$PCAD_ROOT:${PCAD_CRS_SRC:-/mnt/afs/L202500475/CAD-MLLM-Pipeline/src}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PCAD_TORCH_LIB:-/root/miniconda/envs/zero2cad-rp/lib}:${LD_LIBRARY_PATH:-}"
exec "${PCAD_PYTHON:-/mnt/afs/L202500475/experiments/runtime/utonia-small/bin/python}" -u "$@"
