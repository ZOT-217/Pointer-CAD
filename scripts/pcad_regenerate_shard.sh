#!/usr/bin/env bash
# Run inside one user-submitted ACP CPU job; does not submit ACP.
set -euo pipefail
PCAD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PCAD_SHARD="${1:?Usage: pcad_regenerate_shard.sh SHARD_NUMBER}"
[[ "$PCAD_SHARD" =~ ^[0-7]$ ]] || exit 2
printf -v PCAD_ID '%03d' "$PCAD_SHARD"
PCAD_DATA="/mnt/afs/L202500475/outputs/data/builds/pcad-extended-v1.1/regenerated-01"
mkdir -p "$PCAD_DATA/logs"
PCAD_LOG="$PCAD_DATA/logs/shard-$PCAD_ID-$(date -u +%Y%m%dT%H%M%S)-$$.log"
exec bash "$PCAD_ROOT/scripts/run_pcad.sh" -m scripts.pcad_shards produce \
  --manifest "$PCAD_ROOT/configs/pcad_extended_v1_1/regeneration/shard-$PCAD_ID.jsonl" \
  --output "$PCAD_DATA/shards/$PCAD_ID" --workers 64 > "$PCAD_LOG" 2>&1
