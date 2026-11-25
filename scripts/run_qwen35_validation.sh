#!/usr/bin/env bash
# Bounded local single-GPU validation only. Never submits ACP jobs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="/root/miniconda/envs/zero2cad-rp/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT/.runtime:$ROOT/src:$ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch
RUN_DIR="$(mktemp -d "$ROOT/outputs/qwen35-validation/run-XXXXXX")"
exec > >(tee "$RUN_DIR/console.log") 2>&1
exec /root/miniconda/envs/zero2cad-rp/bin/python -u scripts/validate_qwen35_backbone.py --output "$RUN_DIR" "$@"
