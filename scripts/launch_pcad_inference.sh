#!/usr/bin/env bash
# Run only inside an allocation provided by the user; never submits ACP jobs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 3 ]]; then
  echo 'Usage: bash scripts/launch_pcad_inference.sh CHECKPOINT OUTPUT INDEX [--workers 4 --max-records 12 | --keys-json FILE] [--resume]' >&2
  exit 2
fi
CKPT="$1"
OUT="$2"
INDEX="$3"
shift 3
if [[ -n "${PCAD_ENVIRONMENT:-}" ]]; then source "$PCAD_ENVIRONMENT"; fi
if [[ -n "${PCAD_INFERENCE_CRS_SRC:-}" ]]; then
  export PCAD_CRS_SRC="$PCAD_INFERENCE_CRS_SRC"
elif [[ -d "$ROOT/../runtime/src/cadquery2crs" ]]; then
  export PCAD_CRS_SRC="$ROOT/../runtime/src"
fi
: "${PCAD_SHARED_ASSETS:?Set PCAD_SHARED_ASSETS to the existing AFS assets directory}"
test -s "$PCAD_SHARED_ASSETS/READY.json"
test -s "$PCAD_SHARED_ASSETS/local-asset-map.json"
export CAD_MLLM_AOSS_MIRROR="$PCAD_SHARED_ASSETS/aoss"
export CAD_MLLM_LOCAL_ASSET_MAP="$PCAD_SHARED_ASSETS/local-asset-map.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$OUT/logs"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec > >(tee -a "$OUT/logs/launcher-$STAMP.log") 2>&1
exec bash "$ROOT/scripts/run_pcad_rgb_point.sh" -m pcad_extended.inference.parallel \
  --checkpoint "$CKPT" --output "$OUT" --index "$INDEX" "$@"
