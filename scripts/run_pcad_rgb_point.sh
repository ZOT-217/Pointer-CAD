#!/usr/bin/env bash
# Portable runtime wrapper; override paths when staging into the PhD workspace.
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PCAD_ROOT"
if [[ -z "${CAD_MLLM_PATH_MAP+x}" && -f "$PCAD_ROOT/../runtime/workspace-paths.json" ]]; then
  export CAD_MLLM_PATH_MAP="$PCAD_ROOT/../runtime/workspace-paths.json"
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DGLBACKEND=pytorch
runtime="${PCAD_RUNTIME:-$PCAD_ROOT/../runtime/model/qwen35}"
pipeline="${PCAD_CRS_SRC:-$PCAD_ROOT/../CAD-MLLM-Pipeline/src}"
export PYTHONPATH="$runtime:$PCAD_ROOT/src:$PCAD_ROOT:$pipeline${PYTHONPATH:+:$PYTHONPATH}"
tb_deps="${PCAD_TB_DEPS:-$PCAD_ROOT/../runtime/model/tensorboard}"
if [[ -d "$tb_deps/tensorboard" ]]; then
  export PCAD_TB_DEPS="$tb_deps"
fi
python_bin="${PCAD_PYTHON:-$PCAD_ROOT/../runtime/model/utonia-small/bin/python}"
if [[ -z "${PCAD_PYTHON:-}" && ! -x "$python_bin" ]]; then python_bin=python; fi
if [[ -n "${PCAD_TORCH_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="$PCAD_TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
elif [[ -z "${PCAD_PYTHON:-}" && -x "$PCAD_ROOT/../runtime/model/utonia-small/bin/python" ]]; then
  torch_lib="$(dirname "$(readlink -f "$python_bin")")/../lib"
  export LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$python_bin" -u "$@"
