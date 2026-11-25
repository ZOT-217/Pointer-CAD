#!/usr/bin/env bash
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PCAD_ROOT"
if [[ -z "${CAD_MLLM_PATH_MAP+x}" && -f "$PCAD_ROOT/../runtime/workspace-paths.json" ]]; then
  export CAD_MLLM_PATH_MAP="$PCAD_ROOT/../runtime/workspace-paths.json"
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DGLBACKEND=pytorch
export PYTHONPATH="$PCAD_ROOT/src:$PCAD_ROOT:${PCAD_CRS_SRC:-$PCAD_ROOT/../CAD-MLLM-Pipeline/src}:${PYTHONPATH:-}"
if [[ "${1:-}" == "--model" ]]; then
  shift
  export PYTHONPATH="/mnt/afs/L202500475/runtime/model/qwen35:$PYTHONPATH"
  export LD_LIBRARY_PATH="/root/miniconda/envs/zero2cad-rp/lib:${LD_LIBRARY_PATH:-}"
  exec "${PCAD_PYTHON:-/root/miniconda/envs/zero2cad-rp/bin/python}" -u "$@"
fi
exec /root/miniconda/envs/cadquery2crs/bin/python -u "$@"
