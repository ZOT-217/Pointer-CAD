#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -z "${CAD_MLLM_PATH_MAP+x}" && -f "$ROOT/../runtime/workspace-paths.json" ]]; then
  export CAD_MLLM_PATH_MAP="$ROOT/../runtime/workspace-paths.json"
fi
if [[ -n "${EXP3_ENV_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="$EXP3_ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$ROOT/src:$ROOT:${PCAD_CRS_SRC:-$ROOT/../CAD-MLLM-Pipeline/src}:${PYTHONPATH:-}"
runtime="${QWEN35_RUNTIME:-$ROOT/../runtime/model/qwen35}"
if [[ -d "$runtime" ]]; then export PYTHONPATH="$runtime:$PYTHONPATH"; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
exec "${EXP3_PYTHON:-python}" -u "$@"
