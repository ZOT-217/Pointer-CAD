# Vocabulary r3 deployment

Use docs/unified_v1/RUNBOOK.md. The new root is mixed500k-v3-unified-token-vocab-final-20261104. environment.sh reads the original shared assets without modifying them. Only stage_unified_vocabulary_release.py is the current staging entrypoint; historical migration/deletion scripts below must not be run against CQ dependencies.

## Historical deployment notes

# Final Unified Token remote AFS deployment

Base: `8de7a3cfa5a87a638b37144304a79a1fc43c1d32`. Numeric-r2 and Pointer contracts are unchanged. This deployment reuses the proven local AFS asset reader, relocates config paths, and synchronizes fresh-output directory creation through rank zero. The original integration worktree remains unchanged.

Remote root:
`/mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-final-20261104`

- `supervision/`: original final compiled bytes in `packages/final-supervision.tar`, local `compiled-locations.json`, flat split indexes/completion markers and topology receipts. Reuses the previous compact storage adapter; no re-encoding.
- `assets/`: retained immutable Native/RGB assets from previous staging, plus previously missing original B+ overlay ranges. No geometry or RGB regeneration.
- `release/`: original canonical split indexes.
- `code/`: this committed source snapshot; `SOURCE_PROVENANCE.json` records exact commit.
- `READY.json`: actual local-data readback receipt, not GPU readiness/performance evidence.
- `transfer/`: transfer and cleanup receipts/logs.

Reuse the existing project `ddp-exp1-exp3-20261103/shared/models/Qwen3.5-2B`, `shared/exp1-step0.pt`, and `environment/runtime-extra`. Never use the old Qwen2.5 trained checkpoint. The asset map retains required read-only dependencies under `zero-balanced-500k/assets`; that cache and previous model/training outputs must remain.

The wrapper loads the relocated mapping and fails on missing local assets without AOSS fallback. It writes each invocation's complete stdout/stderr beside the output directory, preserving process exit/signal behavior. It does not automatically chain smoke into production.

Inside a manually allocated four-GPU environment with these AFS mounts, run exactly one smoke:

```bash
ROOT=/mnt/afs/260010167/cad-mllm-stageone-workspace/mixed500k-v3-unified-token-final-20261104
bash "$ROOT/code/deployment/unified-afs/run.sh" smoke "$ROOT/runs/smoke"
```

Only after reviewing the actual smoke and separately deciding to train:

```bash
bash "$ROOT/code/deployment/unified-afs/run.sh" production "$ROOT/runs/production"
# Later, same configuration and a completed checkpoint:
bash "$ROOT/code/deployment/unified-afs/run.sh" resume "$ROOT/runs/production" "$ROOT/runs/production/step-00000500.pt"
```

Use this wrapper rather than the historical `scripts/acp/train_unified_v1_4gpu.sh`, which chains production after smoke. Fresh output directories must not already exist. Global batch remains 16, world size 4, guard 20992; no old blacklist is applied. The longest action is attempted normally. GPU memory fit remains unmeasured.

Deployment checks: local reader direct/range/fail-closed regression; two-rank CPU Gloo output creation/refusal/resume check; published split membership; nine real source/split samples; actual `CompiledActions` CPU loading with a visual stub for ordinary, longest and topology-receipt actions. No model forward, GPU job, full compilation, raw-data hash sweep or OCC replay is needed for staging.

Old Sketch-v2.2 supervision and transfer containers may be retired only after `READY.json` exists. Move immutable assets/release first, save the old deployment receipts, then remove only the exact old deployment directory. Never delete AOSS originals or sibling project caches.

Training metrics include `prepare_sync_seconds` (max rank preparation plus preparation-collective waiting) alongside total `seconds`, using the existing timing gather. This includes CPU preprocessing and is not a pure disk-I/O counter. The small CPU probe found ordinary compiled random reads around 2–16 ms after initial map loading; cold record preparation includes RGB/Native/B+ and can take 1–2 seconds. It does not establish GPU throughput. No record-order changes, prefetch layer or persistent trainable-feature cache was introduced.
