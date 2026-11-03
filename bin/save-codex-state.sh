#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec /root/miniconda/envs/zero2cad-rp/bin/python "$ROOT/scripts/save_unified_pointer_state.py" --session-id "${CODEX_THREAD_ID:-${CODEX_SESSION_ID:?current session ID required}}" --project-root /mnt/afs/L202500475/experiments/unified-token-final-integration-20261104 --worktree "$ROOT" "$@"
