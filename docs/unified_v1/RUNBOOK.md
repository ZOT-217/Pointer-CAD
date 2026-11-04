# Final vocabulary release runbook

Use `unified-cad-10bit-v1-numeric-r2-vocab-r3`, vocabulary 1172. The numeric codec and Pointer selection contract are unchanged. Source branch: `cleanup/unified-token-vocabulary-final-20261104`. See VOCABULARY_PRUNING.md and FINAL_SUPERVISION_CONTRACT_AUDIT.md for full measured evidence.

The final 500K conversion is **already complete**: 41285 Train records / 500018 actions, plus the original Val and Test. No additional ACP CPU conversion is required. The release is an ID-remapped compact tar with indexed gzip members; the trainer seeks one record, never unpacks the full archive. Original Native/RGB/B+ assets remain in their existing shared storage.

Local AFS supervision:
`/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-vocab-final-20261104`

AOSS supervision:
`/mnt/aoss/cad-mllm-stageone/supervision/mixed500k-v3-unified-token-vocab-final-20261104`

Remote root:
`/mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-vocab-final-20261104`

The remote `code/deployment/unified-afs/environment.sh` selects the new supervision/code and **read-only** old asset root. Do not move/delete/overwrite `mixed500k-v3-unified-token-final-20261104`, `ddp-exp1-exp3-20261103` or `zero-balanced-500k/assets`; Image-to-CQ depends on them. Do not run the historical stage_assets.py/retire_old.py migration scripts. No CQ experiment files are changed by this release.

Manual commands in an allocated four-GPU ACP environment (nothing is submitted automatically):

```bash
cd /mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-vocab-final-20261104/code
bash deployment/unified-afs/run.sh smoke /mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-vocab-final-20261104/runs/smoke
```

Run this **one** smoke first. After inspecting its memory/throughput, launch production separately from fresh verified step-0 (never smoke weights):

```bash
bash deployment/unified-afs/run.sh production /mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-vocab-final-20261104/runs/production
```

Resume only a checkpoint from this same 1172-class run:

```bash
bash deployment/unified-afs/run.sh resume /mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-vocab-final-20261104/runs/production /mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-vocab-final-20261104/runs/production/step-00000500.pt
```

Production configuration: `configs/unified_v1/production.json`. Four-rank DDP, global batch16, BF16/LoRA/checkpointing, GNN ON, no-repeat ON, A+ and random ordering OFF, CE. Length guard20992, largest Train action20175 + conditioning573 =20748. No truncation; existing oversized zero-loss slots remain. A below-guard action can still OOM; GPU memory sufficiency has not been measured.

Validation uses `configs/unified_v1/validation.json`, canonical Val768 records/13811 actions and the frozen36-action subset. Test is excluded from selection/tuning. Use `scripts/evaluate_unified_v1.py --help` for explicit checkpoint evaluation; GT-prefix retrieval, fixed-label predicted-Pointer-prefix selection and free-label termination remain separate. CPU gradient existence is not learned performance.

Reproduce conversion only if needed in a NEW directory (do not repeat completed production):

```bash
bash scripts/run_unified.sh -m scripts.remap_unified_vocabulary \
  --input /mnt/afs/L202500475/experiments/unified-token-remote-afs-20261104/final-supervision.tar \
  --output /path/to/new-empty-supervision \
  --report /path/to/new-audit
```

Reproduce bounded validation on the primary CCI:

```bash
bash scripts/run_unified.sh -m pytest -q tests/test_token_v1.py tests/test_token_v1_numeric_repair.py tests/test_token_v1_selection.py tests/test_token_v1_vocabulary.py tests/test_unified_final_evaluation.py tests/test_unified_afs_reader.py
bash scripts/run_unified.sh -m pytest -q tests/test_pointer_v05_ddp.py tests/test_pointer_v06_batch2_ddp.py tests/test_pointer_v06_inference.py -k 'not image_to_cad and not invalid_predicted_final_root and not empty_cad_snapshot'
bash scripts/run_unified.sh -m scripts.audit_unified_vocabulary_fixtures --report-root /mnt/afs/L202500475/experiments/unified-token-vocabulary-final-20261104 --baseline-codec /mnt/afs/L202500475/Pointer-CAD-unified-token-remote-afs-20261104/models/crs_pointercad/token_v1.py
bash scripts/run_unified.sh -m scripts.smoke_unified_v1_cpu --compiled /mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-vocab-final-20261104/train --output /path/to/new-cpu-evidence
```

Measured:68 unique passing pytest tests (29+39 disjoint sets), no failures;23 real compiled records/404 actions decoded and parsed; real Qwen CPU gradients and selected-entity feedback verified. No four-GPU smoke or training was launched.
