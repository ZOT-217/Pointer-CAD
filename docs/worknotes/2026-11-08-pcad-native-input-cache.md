# Strict PCAD Native input cache, 2026-11-08

Heavy Mixed500K actions repeatedly opened per-body JSON/NPZ inside both Native forward and activation-checkpoint recomputation. In the running four-H100 job, record005247/action83 has822 bodies; the associated update345 took132.5s while sampled GPU utilization had median8% on every rank. This change removes repeat raw-input loading without changing model computation.

## Change

`pcad_extended/native_inputs.py` retains only immutable-by-convention CPU tensors, metadata and adjacency indices in a record-local256MiB LRU per rank. The record root and block name identify entries; declared curves are keyed by state index, preserve NPZ order, and are loaded only for the current state. Oversized items still execute, without retention. Cache accounting includes array payload, serialized metadata and adjacency indices; Python object overhead and strong references held by in-flight actions are additional memory.

`GeometryEncoder.prepare()` resolves the current snapshot's raw inputs before `PCADModel.encode_geometry()` enters the activation checkpoint. The captured `NativeInputs` object keeps each action valid even when another action changes record or evicts an entry. Backward recomputation performs no file I/O. Each forward still computes Native features using current trainable parameters. Per-body graph/BN execution, candidate identity/order, BF16/FP32 boundaries, gradient objective and existing BN buffer-restoration context stay unchanged.

The cache has no registered parameters/buffers. State-dict names, optimizer groups and checkpoint schema do not change. No training config, sampling order, action count, vocabulary, assets or supervision changes. Existing ed3c421 checkpoints can resume with a cold cache using the same configuration. Runtime launch/checkpoint `code_commit` records the new deployed revision; do not change numerical config merely to update its historical implementation reference.

## Validation

-18 targeted tests passed, one pre-existing stale release-count fixture deselected. Includes DDP uneven Batch2/idle tail, teacher feedback and RGB/point paths.
-New cache tests compare real GeometryEncoder forward outputs, parameter gradients and all BN buffers exactly over two AdamW updates; two records within a pending batch exercise eviction-safe checkpoint closures. All backward JSON/NPZ reads are forbidden by mocks. Oversized blocks and LRU eviction preserve action data.
-An additional cold-cache model+AdamW restore check matches the next update exactly; the two cache tests pass after this addition.
-Actual H100 BF16 GeometryEncoder comparison against the pre-change source at ed3c421, on real records000003/action2 and005247/action83: outputs, every parameter gradient and all BN buffers match bitwise. No model-training optimizer steps, geometry regeneration or remote process changes were performed by this check.
-For005247/action83 (822 bodies,15,612 output embeddings): original path44.48s forward+backward; new first-load32.28s; new warm-cache24.35s. Original forward and backward each open823 NPZ and822 JSON files. New backward opens zero; warm forward also opens zero, enforced by failing all attempted accesses. Retained CPU payload177,952,741bytes; check-process peak GPU allocation14,389,749,760bytes.
-Timing is one local single-action diagnostic with synthetic geometry loss, not full Qwen/DDP throughput. OS/CUDA cache warmup and host load may affect the comparison. Small-record first baseline includes library initialization and is not a speed benchmark. No whole-run time guarantee follows.

External evidence directory: `/mnt/afs/L202500475/experiments/mixed500k-strict-frame-20261108-preparation/native-cache-evidence/` (`check_real.py`, original source, `real-gpu.log`, `real-results.json`). CPU logs are in the preparation root.

## BatchNorm history requested by user

-`41a0855` (2026-10-19) committed the already accepted `uvnet_bn_batch_stats` evaluator policy: overall eval, only UV-Net BN uses current-input batch statistics, buffers restored afterwards. This was not a removal of BN or a new Pointer-head BN.
-`686b629` (2026-10-22) applied the same policy to B+ `ModelPredictorV06.start_action` inference. See `docs/worknotes/2026-10-22-bplus-inference-p1-fixes.md`.
-`db004c7` (2026-10-26) integrated Qwen Batch2 while keeping Native/BN action-local; see `docs/audits/2026-10-26-bplus-v06-ddp-batch2/REPORT.md`.
-Current PCAD training keeps per-body Native BN and checkpoint buffer restoration. Its validation/generation use ordinary `eval()` running statistics; the historical temporary batch-stat evaluation policy is NOT wired into current PCAD. This cache patch does not change that evaluation policy. A separate controlled comparison is needed before changing metric semantics.
-The configured Obsidian vault index and consult-vault skill were unavailable on this CCI; history above was verified from repository documents, functions and Git commits.

## Deployment boundary

Develop and validate on the primary CCI only. Do not replace remote running code while the user is training. After the user reports exiting at a completed checkpoint, verify its receipt, deploy this frozen revision to the same isolated experiment code location (also used by Image via symlink), and resume with that checkpoint. Preserve the old logs/checkpoints. New environment image or data conversion is not required for this patch.
