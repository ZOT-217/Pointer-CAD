#!/usr/bin/env bash
# Run inside the manually allocated FOUR-GPU ACP job, never submit a job here.
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PCAD_ROOT"
CONFIG="${1:?Usage: launch_pcad_rgb_point.sh CONFIG OUTPUT [RESUME_CHECKPOINT]}"
OUTPUT="${2:?output must be a dedicated AFS directory}"
RESUME="${3:-}"
mkdir -p "$OUTPUT"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
# Exec redirects persist all startup errors and preserve torchrun's status/signals.
exec > >(tee -a "$OUTPUT/console-$STAMP.log") 2>&1
if [[ -n "$RESUME" ]]; then
  exec scripts/run_pcad_rgb_point.sh -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m scripts.train_pcad_rgb_point --config "$CONFIG" --output "$OUTPUT" --resume "$RESUME"
fi
# Checks metadata only. Partial releases fail before model allocation or smoke.
scripts/run_pcad_rgb_point.sh -m scripts.preflight_pcad_rgb_point --config "$CONFIG" --metadata-only
SMOKE="$OUTPUT/startup-$STAMP"
scripts/run_pcad_rgb_point.sh -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m scripts.train_pcad_rgb_point --config "$CONFIG" --output "$SMOKE" --smoke
# Fresh initialization; the two startup updates are NOT resumed into production.
exec scripts/run_pcad_rgb_point.sh -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m scripts.train_pcad_rgb_point --config "$CONFIG" --output "$OUTPUT"
