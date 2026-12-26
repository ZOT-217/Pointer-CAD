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
  runtime="${QWEN35_RUNTIME:-$PCAD_ROOT/../runtime/model/qwen35}"
  if [[ -d "$runtime" ]]; then export PYTHONPATH="$runtime:$PYTHONPATH"; fi
  if [[ -n "${PCAD_TORCH_LIB:-}" ]]; then
    export LD_LIBRARY_PATH="$PCAD_TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  exec "${PCAD_PYTHON:-python}" -u "$@"
fi
exec "${CAD_PYTHON:-${PCAD_PYTHON:-python}}" -u "$@"
