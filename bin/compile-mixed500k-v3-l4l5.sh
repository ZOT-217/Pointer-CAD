#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Prepared for a separate authorized production execution, never run by validation.
RELEASE_ROOT="${CAD_V3_RELEASE_ROOT:-/mnt/aoss/mixed500k-v3}"
OUTPUT_ROOT="${CAD_L4L5_OUTPUT_ROOT:-/mnt/afs/L202500475/supervision/mixed500k-v3-sketch-v22-contract-20261103}"
test -f "$RELEASE_ROOT/complete.json"
mkdir -p "$OUTPUT_ROOT"
for split in train val test; do
  test ! -e "$OUTPUT_ROOT/${split}.console.log"
  "$PROJECT_ROOT/scripts/run_unified.sh" -m scripts.compile_pre500k_contract \
    --production --release-root "$RELEASE_ROOT" \
    --index "$RELEASE_ROOT/indexes/${split}_records.jsonl" \
    --output "$OUTPUT_ROOT/$split" > "$OUTPUT_ROOT/${split}.console.log" 2>&1
done
