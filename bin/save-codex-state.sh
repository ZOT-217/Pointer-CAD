#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec /root/miniconda/envs/zero2cad-rp/bin/python "$ROOT/scripts/save_pre500k_session.py" --session-id 01a19cda-fc75-7841-abc9-efc172eb38a1 --rollout /root/.codex/sessions/2026/11/02/rollout-2026-11-02T15-22-39-01a19cda-fc75-7841-abc9-efc172eb38a1.jsonl "$@"
