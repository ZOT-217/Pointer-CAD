# Stage One Native V2 VLM session handoff

Date: 2026-10-12 UTC
Worktree: `Pointer-CAD-stageone-vlm-native-v2-pilot`
Base: `a8d31377`
Branch: `feature/stageone-vlm-native-v2-pilot`

## Implemented

- Added packed Native V2 reader with full pack verification at record admission/cache entry and bounded owner-array LRU cache.
- Added provisional audit script. It validates record metadata, pack SHA256/size/ZIP CRC, causal state/view schemas, owner payload arrays and keys, candidate banks, frozen CRS/supervision hashes, and certified eight-view Arrow decoding. It writes only a separate provisional output.
- Added explicit Mirror `PLANE3` / `mirror_plane` omission in sequence materialization and training target handling. Other structured targets remain supervised.
- Added deterministic action-level order helpers. One pre-action state/action pair is one training example; records are cache/group units. Resume cursor advances only after completed optimizer steps, after DataLoader prefetch is ignored.
- Added action-level provisional VLM trainer with fixed base revision metadata, ordered grammar classes, trainable shapes, model/processor/image/V2/split hashes, per-rank RNG state, optimizer cursor, and manual distributed launch support. ACP was not launched.
- Added checkpoint identity/logit verification utility and tests.

## Verified results

- Qwen2.5-VL-3B-Instruct is present at `/mnt/afs/L202500475/hf-data/models/Qwen2.5-VL-3B-Instruct`.
- Revision: `66285546d2b821cf421d4f5eb2576359d3770cd3`.
- Shards match the backbone audit:
  - `model-00001-of-00002.safetensors`: `41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8`
  - `model-00002-of-00002.safetensors`: `365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4`
- Official `Qwen2_5_VLProcessor` loads and both safetensors parse.
- Durable smoke audit: `/mnt/afs/L202500475/experiments/stageone-vlm-v2-provisional-smoke`: 16 accepted, 0 rejected; 240 supervised action examples; grouped split has no validation records because this is a 16-record smoke subset.
- Real CCI one-action Native V2 + eight-view VLM forward/backward completed:
  - loss `7.060965061187744`
  - throughput `0.38965314897374` action examples/s
  - peak reserved GPU memory `13,807,648,768` bytes (`12.86 GiB`)
  - checkpoint files: `/mnt/afs/L202500475/experiments/stageone-vlm-v2-smoke/step-00000001.pt` and `epoch-001.pt`
- Tests: `10 passed` for action order, packed reader and causal input; `7 passed` real multiview/processor tests when model assets were staged; non-real multiview tests also passed.

## Stopped or incomplete

- Full 9,087 record audit was intentionally stopped at about 3,000 checked records as CCI lifetime ended. The output directory was not treated as a release and contains no complete full-corpus manifest. Observed progress reached approximately 2,985 accepted and 15 rejected at the stop, but these are not final counts.
- The first model download produced corrupt/incomplete files and was discarded. A clean retry verified and published the exact pinned model.
- Checkpoint verifier was started but stopped during a second 3B load. It did not produce a PASS result. The checkpoint contains strict metadata and nonzero global step; deterministic forced-prefix parity remains to be rerun.
- No full training pilot, ACP job, Native V2 production restart, or Vector v0.2 work was performed.

## Resume commands

From this worktree with the `PointerCAD` environment:

```bash
# Re-run full read-only audit; output must be a new directory.
PYTHONPATH=. python scripts/audit_provisional_native_v2.py \
  --corpus /mnt/afs/L202500475/cadquery2crs-corpus/stage2-expanded9k-v1 \
  --native /mnt/afs/L202500475/cadquery2crs-corpus/stage2-expanded9k-v1/native-v2 \
  --image-index config/stage2_expanded9k_zero2cad_arrow_index.json \
  --image-certification docs/audits/2026-10-07-stage2-expanded9k-vlm-pilot-handoff/image_mapping_9087.json \
  --arrow-root /mnt/afs/L202500475/hf-data/datasets/Zero-To-CAD-100k \
  --output /mnt/afs/L202500475/experiments/stageone-vlm-v2-provisional-full

# CCI one-action verification.
PYTHONPATH=. python scripts/verify_v2_checkpoint.py \
  --corpus /mnt/afs/L202500475/cadquery2crs-corpus/stage2-expanded9k-v1 \
  --provisional /mnt/afs/L202500475/experiments/stageone-vlm-v2-provisional-smoke \
  --image-index config/stage2_expanded9k_zero2cad_arrow_index.json \
  --arrow-root /mnt/afs/L202500475/hf-data/datasets/Zero-To-CAD-100k \
  --model /mnt/afs/L202500475/hf-data/models/Qwen2.5-VL-3B-Instruct \
  --checkpoint /mnt/afs/L202500475/experiments/stageone-vlm-v2-smoke/step-00000001.pt
```

## Manual ACP commands (prepare only; do not run automatically)

Small pilot on two H100s:

```bash
AFS_ROOT=/mnt/afs/L202500475 NPROC=2 \
  CORPUS=/mnt/afs/L202500475/cadquery2crs-corpus/stage2-expanded9k-v1 \
  PREPARED=/mnt/afs/L202500475/experiments/stageone-vlm-v2-provisional-full \
  MODEL=/mnt/afs/L202500475/hf-data/models/Qwen2.5-VL-3B-Instruct \
  scripts/acp/train_stage2_expanded9k_vlm_4xh100.sh
```

The current launcher still targets the old final-release contract and must not be used until it is adapted to the provisional manifest/action trainer. The 4-H100 large pilot should use the same fixed grouped split and a fresh output directory only after Gate B.

## Gate B recommendation

**Not ready.** The real VLM/V2 smoke is passing at the plumbing level, but the full admitted population, held-out split, checkpoint logit parity, and representative throughput/memory profile are incomplete. The small pilot should wait for those gates.
