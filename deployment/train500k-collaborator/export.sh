#!/usr/bin/env bash
set -euo pipefail
W=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k
O="$W/checkpoints/train500k-actions-ddp4-batch16-owner-state-context"
STEP="${1:?Use 00031251 or 00062502 after fixed Dev512 checkpoint selection}"
case "$STEP" in 00031251|00062502) ;; *) exit 1;; esac
# Unique export directory: do not replace existing output objects.
DEST="/mnt/aoss/train500k-zero-balanced-20261027/outputs/$(date -u +%Y%m%dT%H%M%SZ)-step-$STEP-$(python3 -c 'import uuid;print(uuid.uuid4().hex[:8])')"
for f in "step-$STEP.pt" metrics.jsonl "fixed-eval-step-$STEP.json" "internal-dev-step-$STEP-records-512.json"; do test -s "$O/$f"; done
mkdir -p "$DEST"
rsync -r --partial "$O/step-$STEP.pt" "$O/metrics.jsonl" "$O/fixed-eval-step-$STEP.json" "$O/internal-dev-step-$STEP-records-512.json" "$DEST/"
rsync -r --partial "$W/evaluation/" "$DEST/evaluation/"
rsync -r --partial "$O/logs/" "$DEST/logs/"
printf '%s\n' "$DEST"
