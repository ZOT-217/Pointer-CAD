#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec /root/miniconda/envs/zero2cad-rp/bin/python "$ROOT/scripts/save_numeric_repair_state.py" "$@"
