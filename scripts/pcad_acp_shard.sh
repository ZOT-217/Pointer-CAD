#!/usr/bin/env bash
# Run manually inside ONE user-submitted ACP job with 64 allocated CPUs.
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PCAD_SHARD="${1:?Usage: pcad_acp_shard.sh SHARD_NUMBER}"
[[ "$PCAD_SHARD" =~ ^[0-9]+$ ]] || exit 2
printf -v PCAD_ID '%03d' "$PCAD_SHARD"
PCAD_OUTPUT="/mnt/afs/L202500475/outputs/data/builds/pcad-extended-v1.1/shards/$PCAD_ID"
PCAD_LOGS="/mnt/afs/L202500475/outputs/data/builds/pcad-extended-v1.1/logs"
mkdir -p "$PCAD_LOGS"
PCAD_LOG="$PCAD_LOGS/shard-$PCAD_ID-$(date -u +%Y%m%dT%H%M%S)-$$.log"
exec "$PCAD_ROOT/scripts/run_pcad.sh" -m scripts.pcad_shards produce \
  --manifest "$PCAD_ROOT/configs/pcad_extended_v1_1/shards/shard-$PCAD_ID.jsonl" \
  --output "$PCAD_OUTPUT" --workers 64 > "$PCAD_LOG" 2>&1
