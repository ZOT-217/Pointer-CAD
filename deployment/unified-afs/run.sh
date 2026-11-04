#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
TASK_MODE="${1:?smoke, production or resume}"
TASK_OUTPUT="${2:?isolated output directory}"
TASK_CKPT="${3:-}"
TASK_CODE="$CAD_DATA_ROOT/code"
TASK_CONFIG="$TASK_CODE/configs/unified_v1/production.json"
TASK_ARGS=()
case "$TASK_MODE" in
  smoke) TASK_CONFIG="$TASK_CODE/configs/unified_v1/smoke.json" ;;
  production) ;;
  resume) test -n "$TASK_CKPT"; TASK_ARGS+=(--resume "$TASK_CKPT") ;;
  *) echo "mode must be smoke, production or resume" >&2; exit 2 ;;
esac
# Keep the target absent for fresh runs; log next to it, including startup errors.
mkdir -p "$(dirname "$TASK_OUTPUT")"
TASK_LOG="${TASK_OUTPUT}-$(date -u +%Y%m%dT%H%M%S).log"
exec bash "$TASK_CODE/scripts/run_unified.sh" -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m scripts.train_unified_v1 --config "$TASK_CONFIG" --output "$TASK_OUTPUT" "${TASK_ARGS[@]}" > "$TASK_LOG" 2>&1
