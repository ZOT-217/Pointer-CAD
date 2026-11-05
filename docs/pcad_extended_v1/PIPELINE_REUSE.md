# Pipeline reuse and isolation

The new package is `pcad_extended/`; it does not call an old text codec or load old representation checkpoints. The source baseline is `c0641eeee813bcafee3930adaea22005d7843b21`, in the independent `feature/pcad-extended-v1` worktree.

| Existing component | Reused responsibility | New output |
|---|---|---|
| Qwen3.5-2B at `/mnt/afs/L202500475/hf-data/models/Qwen3.5-2B` | `Qwen3_5ForConditionalGeneration`, 2048 hidden size, 24 text layers, original visual encoder/8-view processor and conditioning prefix | Fresh Label/Value embedding/head, shared 128D Pointer head and selected-candidate feedback |
| `models/crs_pointercad/backbone_qwen35.py` | Qwen loader, multimodal positions, language forward, existing rank-8/alpha-32 LoRA setup | New-representation training and inference |
| `models/brep_embed.py` | 32×32 surface CNN, 32-point curve CNN, adjacency GNN | Full 128D Face/Edge features; mean/max Body readout without truncation; Loop/Profile pooling; typed references |
| CRS runtime at `/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src` | CandidateRegistry, validators, feature execution, Body effects and Native sampler | Direct grammar-to-CRS lowering, committed state and explicit terminal results |
| `scripts/mixed500k_asset_reader.py` | Direct-file and bounded tar-range access, Native ZIP reader | No canonical asset extraction/repacking |
| Certified CRS and Native `execution_bindings.json` | Source fields and current execution CandidateKeys indexed by CRS use-site | Recomputed tokens, pointer positions and grammar-derived slots |
| Native `record.pack` pre-action snapshots | Existing FACE/EDGE arrays, owner adjacency, committed candidate geometry | Affinely transformed global-frame arrays and fresh declarations/snapshots |
| Native current-execution STEP / certified source-reference STEP | Only missing single terminal Body | One necessary terminal Native sampling; no full-program production replay |
| Frozen Mixed500K v3 enriched indexes | Membership and action-count metadata | Deterministic complete-record shards, source-index byte offsets |
| Original RGB | Original eight locator references | Read by the existing image prefix; no new image assets |

`BODY`, `PROFILE`, `FACE`, `EDGE`, `PLANE`, `AXIS`, `PATH`, `ENTITY`, `PROJECT_SOURCE` and `RESULT_BODY` banks are built from the prefix alone. PLANE combines datums, faces and planar SketchReferences. AXIS/PATH combine compatible edges and declared references. Body history remains selectable at terminal. ResolvedGeometry is used only as an action-local CRS selection source; no persistent bank is created.

Teacher-forced Native comes from the normalized certified source prefix; it is not asserted to be bit-identical to a quantized reconstruction. The bounded replay and surface-distance checks measure this discrepancy. In free inference, `inference.rollout()` rebuilds Native from the geometry actually executed. No target action, slot sidecar or future snapshot is accepted by that interface.

Production uses CPU workers, existing validators and cheap Sketch/NURBS construction checks. It does not independently replay each whole program in OCC. Consequently, static compilation retention is distinct from bounded replay success; quantized operations can still fail in a later free execution. Failures are reported without changing candidates or repairing geometry.

Canonical CRS, Native, CandidateBank, previous supervision, RGB and PointCloud remain read-only. The new files live under this primary worktree and `/mnt/afs/L202500475/derived/pcad-extended-v1/`. Publication is restricted to `/mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1/` after completed shards. No collaborator CCI/AFS access, ACP submission, PointCloud regeneration, four-GPU launch, or upstream CQ conversion is part of this implementation.
