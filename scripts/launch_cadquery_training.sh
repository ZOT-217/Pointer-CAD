#!/usr/bin/env bash
# Manual invocation only, after preparing the allocation and staging inputs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${IMAGE_POINT_OUTPUT:?Set a distinct output directory; never reuse the Image-only run}"
CONFIG="${IMAGE_POINT_CONFIG:?Set the experiment configuration path}"
mkdir -p "$IMAGE_POINT_OUTPUT"
LOG="$IMAGE_POINT_OUTPUT/console-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$LOG") 2>&1
echo "$(date -u +%FT%TZ) Launching four-rank cadquery_baseline.training.train; config=$CONFIG; console=$LOG"
ARGS=(--config "$CONFIG" --output "$IMAGE_POINT_OUTPUT")
if [[ -n "${IMAGE_POINT_RESUME:-}" ]]; then ARGS+=(--resume "$IMAGE_POINT_RESUME"); fi
exec bash "$ROOT/scripts/run_cadquery_image_point.sh" -m torch.distributed.run --standalone \
  --nproc_per_node=4 -m cadquery_baseline.training.train "${ARGS[@]}"
