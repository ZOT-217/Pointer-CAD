#!/usr/bin/env bash
# Manual CPU ACP entrypoint. Mount authorized AOSS /mnt/aoss and collaborator AFS.
set -euo pipefail
W=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k
S=/mnt/aoss/train500k-zero-balanced-20261027/staging
mkdir -p "$W/transfer" "$W/assets/efs" "$W/assets/aoss" "$W/checkpoints" "$W/logs" "$W/evaluation"
# A workspace lock prevents two updated transfer invocations from overlapping.
exec 9>"$W/transfer/cpu-transfer.lock"
flock -n 9 || { echo 'Another transfer is using this workspace' >&2; exit 1; }
exec > >(tee -a "$W/transfer/cpu-transfer.log") 2>&1
rsync -r --partial --size-only "$S/control/" "$W/transfer/"
rsync -r --partial --size-only "$S/bootstrap/" "$W/transfer/bootstrap/"
export LD_LIBRARY_PATH="$W/transfer/bootstrap/lib:${LD_LIBRARY_PATH:-}"
ZSTD="$W/transfer/bootstrap/bin/zstd"
chmod u+x "$ZSTD"
for archive in model payload; do
  rsync -r --partial --size-only "$S/$archive.tar.zst" "$W/transfer/"
  if [[ ! -e "$W/transfer/$archive.extracted" ]]; then
    "$ZSTD" -dc "$W/transfer/$archive.tar.zst" | tar --no-same-owner --no-same-permissions -xf - -C "$W/assets/efs"
    touch "$W/transfer/$archive.extracted"
  fi
done
python3 "$W/transfer/parallel-copy.py" \
  --source /mnt/aoss --destination "$W/assets/aoss" \
  --file-list "$W/transfer/aoss-all.list0" --sizes "$W/transfer/aoss-record-sizes.jsonl" \
  --state "$W/transfer/parallel-copy" --workers "${TRANSFER_WORKERS:-16}"
CODE="$W/assets/efs/Pointer-CAD-bplus-v06-train500k-actions-20261026"
rsync -r --size-only "$W/transfer/runtime-extra/" "$CODE/"
if ! grep -q B4_V06_MODEL_DIR "$CODE/scripts/pointer_v05_scaleup_common.py"; then
  (cd "$CODE"; patch --forward -p1 < deployment/train500k-collaborator/model-path.patch)
fi
ln -sfn assets/efs/Pointer-CAD-bplus-v06-train500k-actions-20261026 "$W/code"
ln -sfn assets/efs/hf-data/models/Qwen2.5-VL-3B-Instruct "$W/model"
ln -sfn transfer/derived "$W/data"
python3 "$W/transfer/check-selection.py"
python3 "$W/transfer/verify-sizes.py"
printf 'Transfer complete; no GPU work launched. Run CPU readiness in compatible ML environment.\n'
