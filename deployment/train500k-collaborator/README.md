# Zero2CAD Balanced500K collaborator deployment

Frozen source: `abbb85827259a6c6a1366902b9a22ecc43461200`; 25,496 Train records, 500,003 Actions, 512 Internal Dev, 128 E1. Fresh original Qwen2.5-VL-3B initialization, two epochs, global batch16, guarded Batch2, 31,251 updates/epoch and 62,502 total. Older 500,015-Action deployment inventories are not used.

Primary deployment receipts, explicit NUL file inventories, exact selected-object size inventory and relocated manifests are at `/mnt/afs/L202500475/runtime/deployments/pointer-v06-zero-balanced-collaborator-20261027`. `control/deployment-report.json` is the measured transfer receipt. Canonical selections, supervision, numeric targets and assets are unchanged. E1 uses the previously extracted pixel-preserving eight-view PNG subset. Only the staged runtime gets `model-path.patch` to accept `B4_V06_MODEL_DIR`. All 38 runtime Python files were checked against the source commit; the AST import closure and complete crs_pointercad package are included, plus misc.py and cadmodel/coordinatesys.py for the legacy import branch. Authoritative deployment administration scripts are under W/transfer (control publication); the payload retains the earlier packaging-time administration snapshot.

Confirmed collaborator workspace: `/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k` (W below). Confirmed authorized AOSS: `/mnt/aoss`. No sibling project access. `statvfs` reports shared filesystem capacity, not project quota. User must confirm project quota accommodates the measured working set plus 30GB checkpoint reserve. The collaborator CCI lacks transformers and DGL; CPU transfer uses only system Python/rsync/tar and a staged zstd binary with its libraries. A compatible ML environment is required for readiness and GPU smoke; `source-environment.json` records the primary installed versions. No environment installation or ACP submission is automatic.

AOSS staging: `/mnt/aoss/train500k-zero-balanced-20261027/staging/`. Model and compressed primary-AFS payload are new objects. Native records/packs and canonical eight-view assets are reused at their original AOSS paths, with no duplicate upload. The transport model archive includes a few harmless HF cache metadata files from initial packaging; these are excluded from the required logical inventory. `efs-record-sizes.jsonl` and `aoss-record-sizes.jsonl` define required files; no global hashes or geometry certification are repeated.

Manual CPU ACP job: mount G-region bucket `l202500475` at `/mnt/aoss`, collaborator AFS at `/mnt/afs/260010167`; request CPU only. Command:

```bash
bash /mnt/aoss/train500k-zero-balanced-20261027/staging/control/cpu-transfer.sh
```

The resumable script downloads two archives, extracts into W/assets/efs, copies only listed AOSS objects into W/assets/aoss, patches staged model path once, creates convenience links and checks required file sizes. It never deletes source data. Local compressed archive cache needs additional temporary capacity (recorded in report); it is retained for resume. Extraction stamps are written only after success. If a staged file is later damaged, remove the corresponding extraction stamp manually before rerunning.

Final layout: W/code -> assets/efs/Pointer-CAD-bplus-v06-train500k-actions-20261026; W/model -> assets/efs/hf-data/models/Qwen2.5-VL-3B-Instruct; W/data -> transfer/derived; W/checkpoints/train500k-actions-ddp4-batch16-owner-state-context; W/evaluation; W/logs; W/transfer. Relocated full selection/config are W/transfer/derived/selection.json and W/transfer/config.json.

After bulk transfer, run CPU readiness using an ML image compatible with source-environment.json (no weights loaded):

```bash
W=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k
/path/to/compatible/python "$W/transfer/cpu-readiness.py"
```

Manual four-GPU commands, using the same compatible ML environment and production allocation:

```bash
W=/mnt/afs/260010167/cad-mllm-stageone-workspace/zero-balanced-500k
B4_V06_PYTHON_BIN=/path/to/compatible/python bash "$W/transfer/nccl-smoke.sh"
# Only after reviewing smoke, manually launch or resume:
B4_V06_PYTHON_BIN=/path/to/compatible/python bash "$W/transfer/train.sh"
# Fixed E1 and full Dev512 (use epoch-end steps 31251,62502):
B4_V06_PYTHON_BIN=/path/to/compatible/python bash "$W/transfer/evaluate.sh" e1 62502
B4_V06_PYTHON_BIN=/path/to/compatible/python bash "$W/transfer/evaluate.sh" dev512 62502
```

Launchers retain the existing multi-node four-GPU options. Provision according to the original four-H10080GB and approximately 1TiB host-memory planning assumptions pending production smoke. Eager-loader RAM and full memory tail are unresolved production-smoke risks; this migration does not redesign the loader. No GPU, ACP job, or training has run. Additional freegen/termination/official-test suites are not in this minimal deployment.

Checkpoint selection stays minimum full Internal Dev512 mean Action loss across the two epoch ends, ties earlier; E1 is diagnostic. `export.sh 00031251` or `export.sh 00062502` copies the selected checkpoint and reports to a unique new directory under `/mnt/aoss/train500k-zero-balanced-20261027/outputs/`, without replacing earlier exports. No checkpoint exists yet.

Parallel resume update: default `TRANSFER_WORKERS=16` (allowed 1–32). Stop the old serial ACP task before restarting the same entrypoint. Model/payload extraction stamps are reused. Existing destination files of the expected size are skipped by rsync; incomplete files are recopied. No move/delete operation is used. Records are assigned to disjoint workers balanced by trusted inventory bytes. Each worker writes progress and rsync statistics to W/transfer/parallel-copy/worker-NN.log; the main log reports worker completion every 30 seconds. Workspace flock prevents overlapping updated invocations. Final size verification still covers the complete inventory. To override concurrency, use `TRANSFER_WORKERS=8 bash /mnt/aoss/train500k-zero-balanced-20261027/staging/control/cpu-transfer.sh`.

CUDA DDP idle-rank correction: `scripts/pointer_v06_batching.py` now calls
`train_module(action=None)` for idle ranks. PyTorch 2.4.1 CUDA DDP cannot relocate
a completely empty args/kwargs call. The explicit sentinel preserves the existing
zero-loss anchor and Action normalization. Forward/preparation failures now retain
their full traceback. Publish this module as `control/runtime-extra/scripts/pointer_v06_batching.py`
and copy it into the deployed code; the existing transfer entrypoint reapplies it
on resume. `verify-sizes.py` checks this override against its deployed bytes.
This is an additional runtime fix beyond the frozen source commit, with no
selection or supervision changes. CPU Gloo regression covers uneven groups,
idle ranks, gradient equivalence and the actual CUDA input-relocation helper;
the real four-GPU smoke must still be rerun manually.
