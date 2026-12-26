#!/usr/bin/env bash
# Run inside the manually allocated ACP job, never submit a job here.
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PCAD_ROOT"
CONFIG="${1:?Usage: launch_pcad_rgb_point.sh CONFIG OUTPUT [RESUME_CHECKPOINT]}"
OUTPUT="${2:?output must be a dedicated AFS directory}"
RESUME="${3:-}"
GPUS="$(scripts/run_pcad_rgb_point.sh -c '
import json, sys
with open(sys.argv[1]) as stream:
    count = json.load(stream)["world_size"]
if type(count) is not int or count not in (1, 2, 4):
    raise SystemExit("world_size must be 1, 2 or 4")
print(count)
' "$CONFIG")"
LAUNCH=(scripts/run_pcad_rgb_point.sh -m torch.distributed.run --standalone "--nproc_per_node=$GPUS"
  -m pcad_extended.training.train --config "$CONFIG")
mkdir -p "$OUTPUT"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
# Exec redirects persist all startup errors and preserve torchrun's status/signals.
exec > >(tee -a "$OUTPUT/console-$STAMP.log") 2>&1
if [[ -n "$RESUME" ]]; then
  exec "${LAUNCH[@]}" --output "$OUTPUT" --resume "$RESUME"
fi
# Checks metadata only. Partial releases fail before model allocation or smoke.
scripts/run_pcad_rgb_point.sh -m pcad_extended.training.preflight --config "$CONFIG" --metadata-only
SMOKE="$OUTPUT/startup-$STAMP"
"${LAUNCH[@]}" --output "$SMOKE" --smoke
# Fresh initialization; the two startup updates are NOT resumed into production.
exec "${LAUNCH[@]}" --output "$OUTPUT"
