#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
TASK_ROOT="$(pwd)"
TASK_OUTPUT="${1:?pass an isolated output root}"
TASK_PYTHON="${UNIFIED_PYTHON:-/root/miniconda/envs/zero2cad-rp/bin/python}"
export LD_LIBRARY_PATH="/root/miniconda/envs/zero2cad-rp/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${QWEN35_RUNTIME:-/mnt/afs/L202500475/Pointer-CAD-qwen35-backbone-20261102/.runtime}:$TASK_ROOT:$TASK_ROOT/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch
mkdir -p "$TASK_OUTPUT"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%S)"
# Check completion before consuming the single allocated smoke invocation.
"$TASK_PYTHON" -c 'import json,pathlib; from models.crs_pointercad.token_v1 import VERSION; c=json.load(open("configs/unified_v1/production.json")); p=json.load(open(pathlib.Path(c["compiled_train"])/"complete.json")); assert p["format"]==VERSION and p["records"]==41285 and p["actions"]==500018 and p["failed"]==0'
# Exactly one four-GPU smoke. Production starts only if this invocation succeeds.
"$TASK_PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 -m scripts.train_unified_v1 --config configs/unified_v1/smoke.json --output "$TASK_OUTPUT/smoke" > "$TASK_OUTPUT/smoke-$TASK_STAMP.log" 2>&1
exec "$TASK_PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 -m scripts.train_unified_v1 --config configs/unified_v1/production.json --output "$TASK_OUTPUT/production" > "$TASK_OUTPUT/production-$TASK_STAMP.log" 2>&1
