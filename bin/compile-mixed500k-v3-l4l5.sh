#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Prepared for a separate authorized production execution, never run by validation.
RELEASE_ROOT="${CAD_V3_RELEASE_ROOT:-/mnt/aoss/mixed500k-v3}"
OUTPUT_ROOT="${CAD_L4L5_OUTPUT_ROOT:-/mnt/afs/L202500475/outputs/data/legacy/supervision/mixed500k-v3-sketch-v22-contract-20261103}"
test -f "$RELEASE_ROOT/complete.json"
mkdir -p "$OUTPUT_ROOT"
RESUME_ARGS=()
if [[ "${1:-}" == "--resume" ]]; then RESUME_ARGS=(--resume); elif [[ $# -ne 0 ]]; then exit 2; fi
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
for split in train val test; do
  SPLIT_RESUME=()
  if [[ ${#RESUME_ARGS[@]} -gt 0 && -f "$OUTPUT_ROOT/$split/records.jsonl" ]]; then SPLIT_RESUME=(--resume); fi
  "$PROJECT_ROOT/scripts/run_unified.sh" -m scripts.compile_pre500k_contract \
    --production --release-root "$RELEASE_ROOT" \
    --index "$RELEASE_ROOT/indexes/${split}_records.jsonl" \
    --output "$OUTPUT_ROOT/$split" "${SPLIT_RESUME[@]}" > "$OUTPUT_ROOT/${split}.${STAMP}.console.log" 2>&1
done
