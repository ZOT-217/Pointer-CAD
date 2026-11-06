> Current dataset-production amendment: [Pruned CRS regeneration](REGENERATION.md). It supersedes historical single-terminal-STEP production constraints. EOS geometry conditioning and all accepted representation rules remain unchanged. Full regeneration is in progress, not a completed release.

# Pipeline reuse and isolation

**Update: the WorldDatum frame blocker below is resolved.** See [WORLD_DATUM_FRAME.md](WORLD_DATUM_FRAME.md) for the current implementation and focused ACCEPT evidence. Earlier test results and limitations below remain historical.

Current field-specific plane views, exact `NA` sidecars and production blocker are documented in [CONTRACT_RECONCILIATION.md](CONTRACT_RECONCILIATION.md). The component inventory below is retained from the earlier delivery.

Implementation is isolated in `/mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1`, branch `feature/pcad-extended-v1_1`, based on v1 commit `6771e7c` (which already includes aligned `<na>` sidecars). The initial clean source lineage is `c0641eeee813bcafee3930adaea22005d7843b21`. The active v1.1 path does not use old text codecs or migrate checkpoints. The earlier worktree and Integration session are unchanged.

| Component | Reuse and v1.1 change |
|---|---|
| `models/crs_pointercad/backbone_qwen35.py` | Existing Qwen3.5-2B loader, multimodal positions, image prefix, rank-8/alpha-32 language LoRA; vision remains frozen |
| `models/brep_embed.py` | Existing Face/Curve CNN and adjacency GNN; full 128D candidates, Body pooling without truncation, loop roles and Sketch frames |
| `pcad_extended/grammar.py`, `numeric.py` | Shared executable registry now supplies typed pointer decisions, semantic numeric slots, degree labels, reference vector spans and remaining-positive groups |
| `encoder.py`, `geometry.py`, `runtime.py` | Direct CRS fields ↔ grammar ↔ CRS Action IR; five committed candidate banks and atomic Sketch commit; `<em>` returns live Bodies |
| `model.py` | One 1120-class Label/Value head and one shared 128D Pointer query head; stable sigmoid contrastive loss; actual selected embedding feedback |
| `pruning.py` | Backward result dependency closure, deterministic derived IDs, current-use-site binding remap and committed-prefix Native filtering |
| `normalization.py`, `native.py` | Existing global/local normalization and mathematically transformed Face/Edge arrays; declared reference/profile sampling |
| `producer.py` | Prune before normalization, read retained source-step snapshots, rekey owners, write new supervision and derived Native; cheap runtime validation only |
| `scripts/mixed500k_asset_reader.py` | Existing direct-file/range locators and Native pack access; no upstream conversion or full asset copying |
| Certified CRS + Native `execution_bindings.json` | Immutable explicit source fields and current execution CandidateKeys at each use-site; no inference from deduplicated selection IDs |
| Native pre-action arrays / certified STEP | Transform existing sampled owners; sample only missing final single Body from certified STEP; reject insufficient assets |
| `pcad_shards.py`, `pcad_acp_shard.sh`, `pcad_publish.py` | Reuse complete-record CPU workers, action-balanced manifests and merge; isolate v1.1 destinations |
| `pcad_train.py`, `pcad_infer.py` | Local Qwen experiment on new actions plus End; generated candidate feedback and actually executed Native in free inference |

The five banks are EDGE, FACE, BODY, PROFILE and SKETCH_REFERENCE. Geometry is available only after the corresponding retained action commits. Source snapshots may include history; pruning removes unrelated branches and future owners before model input. Direct constructors use action-local ResolvedGeometry, never a persistent bank.

Teacher-forced Native is the normalized certified prefix, not guaranteed identical to quantized replay. The bounded execution/fidelity checks measure this discrepancy. Production reuses certified geometry and cheap per-action validators/Sketch construction; it does not run full-record OCC replay, so static retention is not an execution certificate. Inference rebuilds Native from actually executed state.

The new AFS output root is `/mnt/afs/L202500475/derived/pcad-extended-v1.1`; the prepared publication root is `/mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1.1`. Canonical CRS, Native, CandidateBank, split indexes, RGB/PointCloud and earlier supervision remain read-only. No ACP job, remote CCI operation, upstream conversion, PointCloud regeneration, production training or publication was launched.
