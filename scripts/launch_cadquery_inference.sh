#!/usr/bin/env bash
# Manual ACP startup, two independent generation workers, no evaluator.
set -euo pipefail
CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${IMAGE_POINT_INFERENCE_CONFIG:?Set the frozen inference configuration path}"
: "${IMAGE_POINT_INFERENCE_OUTPUT:?Set an isolated generation output directory}"
mkdir -p "$IMAGE_POINT_INFERENCE_OUTPUT/logs"
LOG="$IMAGE_POINT_INFERENCE_OUTPUT/logs/launcher-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
ARGS=(--config "$IMAGE_POINT_INFERENCE_CONFIG" --output "$IMAGE_POINT_INFERENCE_OUTPUT")
if [[ "${IMAGE_POINT_INFERENCE_RESUME:-0}" == 1 ]]; then ARGS+=(--resume); fi
exec bash "$CODE/scripts/run_cadquery_image_point.sh" -m cadquery_baseline.inference.generate_parallel "${ARGS[@]}" > "$LOG" 2>&1
