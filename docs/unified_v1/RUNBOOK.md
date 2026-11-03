# Working paths and commands

Worktree: `/mnt/afs/L202500475/Pointer-CAD-unified-token-v1-20261103`
Branch: `feat/unified-cad-token-v1-20261103`
Base: `d298b3f` (contract-freeze worktree). Exp3 is untouched.

Run commands from this worktree. `scripts/run_unified.sh` reuses the verified Qwen3.5 runtime and conda environment. CAD commands use the existing separate OCC environment. Neither the compiler nor the CPU validation needs a GPU.

## Evidence and reproducible entrypoints

* `outputs/unified_v1/probe-03/report.json`: seven real records, 160 actions, original quantization/curve measurements and operation probes. Split's corrected execution is in `execution-final/report.json`.
* `outputs/unified_v1/edge-probe-01/report.json`: two real CadQuarry records and one CADEvolve record, including clamped NURBS/arc mixtures.
* `outputs/unified_v1/execution-final/report.json`: 12th operation fix, valid closed NURBS faces, sampled bidirectional curve distance, and two whole quantized programs from empty state.
* `outputs/unified_v1/real-cpu-01/report.json`: real Qwen3.5-2B + Native/GNN forward/backward. No optimizer update. Its saved `new-step0.pt` is a diagnostic readback artifact, **not** the production initialization; its training-mode BN buffers have been exercised.
* `outputs/unified_v1/checkpoint-load/report.json`: actual new-model construction and checkpoint tensor equality, 654 tensors.
* `outputs/unified_v1/tests-final-03/console.log`: causal-feedback/inference/numeric tests.
* `outputs/unified_v1/contract-compiled`: seven-record new supervision used by the four-GPU smoke; assets are references, not repacked copies.
* `outputs/unified_v1/live-bank-check/report.json`: actual live Native keys/order and finite typed Pointer scores.
* `outputs/unified_v1/cache-check/report.json`: real Qwen3.5 incremental cache versus full-forward diagnostic.
* `docs/unified_v1/VALIDATION.json`: combined statistics and actual failed canonical records.

```bash
CUDA_VISIBLE_DEVICES='' scripts/run_unified.sh -m pytest -q tests/test_token_v1.py

PYTHONPATH="$PWD/scripts:$PWD" /root/miniconda/envs/cadquery2crs/bin/python \
  scripts/probe_unified_v1.py --output /tmp/unified-v1-probe --execute

CUDA_VISIBLE_DEVICES='' scripts/run_unified.sh scripts/smoke_unified_v1_cpu.py \
  --compiled outputs/unified_v1/contract-compiled --output /tmp/unified-v1-real-cpu

python scripts/summarize_unified_v1.py
```

These commands reproduce checks; do not repeat the real OCC probes or model load just to inspect already-persisted evidence.

## Production compilation

The attempted new supervision is under `/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-v1-20261103/{train,val,test}`. Every attempted canonical row appears in `records.jsonl`, including failures. A failed split has `incomplete.json`, never `complete.json`. Training refuses such a split. Successful per-record files preserve full sequence lengths and original Native/image/CRS locators. No files are published over the old supervision.

The compiler uses an ordered ProcessPoolExecutor, the existing asset reader, certified B+ atoms/associations, and verified L5 image-conditioning prefixes. It does not tokenize images again or reconstruct/certify CAD. Use the **published** canonical indexes; staging paths can differ even when the underlying record is identical.

For a subsequent corrected codec attempt, use a distinct output directory. The invocation for one split is:

```bash
python scripts/compile_unified_v1.py \
  --index /mnt/aoss/mixed500k-v3/indexes/train_records.jsonl \
  --source-compiled /mnt/afs/L202500475/supervision/mixed500k-v3-sketch-v22-contract-20261103/train \
  --output /mnt/afs/L202500475/supervision/NEW-DISTINCT-ATTEMPT/train \
  --production --workers 4
```

Substitute `val` / `test` consistently. Do not infer that completed syntax compilation proves all-action CAD executability; the production compiler does no OCC replay. The current fixed numeric ranges and endpoint-collapse failures are real release blockers, listed by identity in VALIDATION.json. A failed record cannot silently disappear to make the release complete.

## Manual ACP launch

No GPU job was launched. The prepared configuration is four devices, one action per microstep, 16 global actions/update, LoRA LR 1e−5, other trainables 1e−4, clip norm 1. Checkpointing retains optimizer, per-rank RNG/BN state, exact epoch/cursor, data-index identity and action accounting. The explicit 16,384-token training limit uses the historical `zero_loss_keep_sampler_slot_v1` policy and logs every skipped action; compilation never truncates or drops it.

The single smoke uses two optimizer updates and a fixed 16-action cohort covering the operation families and sample-29574/action0. It audits rank gradient agreement and nonzero Value/Pointer/GNN/LoRA gradients. Production starts from verified original step 0, not from the smoke or obsolete diagnostic heads.

Once the data blockers are resolved and the user has allocated ACP with the required workspace/model/runtime/assets mounted, the one-smoke-then-production command is:

```bash
bash scripts/acp/train_unified_v1_4gpu.sh \
  /mnt/afs/L202500475/experiments/unified-token-v1-4gpu-NEW-RUN
```

The script checks full new Train completion **before** running the smoke. It records actual GPU names/memory per rank. Four 32GB devices have not been admitted; choose memory appropriate to the measured new action lengths and Native bank sizes. No repeated admission runs are scheduled.

For the single smoke alone after allocation (if investigating the model before production data is complete):

```bash
scripts/run_unified.sh -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m scripts.train_unified_v1 --config configs/unified_v1/smoke.json \
  --output /mnt/afs/L202500475/experiments/unified-token-v1-SMOKE \
  > /mnt/afs/L202500475/experiments/unified-token-v1-SMOKE-console.log 2>&1
```

Do not then invoke the combined launcher and unintentionally repeat the smoke. After a successful standalone smoke, invoke the same command with `configs/unified_v1/production.json` and a new production output directory.

Resume the same production trajectory:

```bash
scripts/run_unified.sh -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m scripts.train_unified_v1 --config configs/unified_v1/production.json \
  --output /mnt/afs/L202500475/experiments/unified-token-v1-4gpu-NEW-RUN/production \
  --resume /mnt/afs/L202500475/experiments/unified-token-v1-4gpu-NEW-RUN/production/step-00000500.pt \
  > /mnt/afs/L202500475/experiments/unified-token-v1-resume-NEW-INVOCATION.log 2>&1
```

Collaborator deployment was not performed: the authorized collaborator SSH alias closed its connection. Only the designated project deployment path was requested; no sibling project was accessed and the tunnel was not modified. The local Exp1 source supplied the same DDP fixes. Remote path remapping/staging remains pending access and allocation.

## Inference

The new decoder has no grammar oracle or masks. Use a checkpoint from this architecture; an untrained step 0 is not expected to generate valid programs.

```bash
scripts/run_unified.sh scripts/infer_unified_v1.py \
  --checkpoint /path/to/new-architecture/step-00000500.pt \
  --images /path/to/view_00.png /path/to/view_01.png /path/to/view_02.png /path/to/view_03.png \
           /path/to/view_04.png /path/to/view_05.png /path/to/view_06.png /path/to/view_07.png \
  --output /path/to/new-inference-output
```

Output includes generated token/reference streams, worker errors, and CRS/STEP only on successful completion. Wrong labels, missing parameters, invalid pointers or token-budget exhaustion are failures; no GT fallback is used.
