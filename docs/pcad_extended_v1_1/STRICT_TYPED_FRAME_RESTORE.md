# Strict typed Pointer / frame restoration — 2026-11-07

Implemented in `fix/pcad-v11-strict-frame-20261107`, based on endpoint/Union revision
`24524a91197b264ae7e7ddd7b266d2f89d38347a`. Worktree:
`/mnt/afs/L202500475/Pointer-CAD-pcad-v11-strict-frame-20261107`.
The original implementation and independent training worktrees are untouched.

This instruction supersedes the WorldDatum and third Sketch PlaneChoice amendments
in CONTRACT_RECONCILIATION.md and REPRESENTATION_SPEC.md. It does not change the
accepted Pointer objective or introduce another normalization scheme.

## Actual behavior

- Exactly five typed banks: EDGE, FACE, BODY, PROFILE, SKETCH_REFERENCE. The
  corresponding five tokens and one shared 128D Pointer head are unchanged.
  Candidate identity and committed/historical ordering are preserved. Plane
  fields use the ordinary typed bank, without separate plane/datum views;
  an invalid nonplanar selection is rejected by the action decoder/runtime.
- Sketch PlaneChoice is only `pface` or `cplane`. WorldDatum and source
  SketchReference planes become explicit direct plane parameters. Neither
  creates a Pointer event or candidate feedback. Existing B-Rep Face choices
  retain their certified FACE key. Persistent `cref` creation and post-commit
  Reference availability remain; later operations may still use `pref`.
- No WorldDatum geometry enters GeometryEncoder, pooled context or feedback.
  S0 has no geometry embedding. Legacy datum snapshots are rejected instead of
  silently influencing the model. `normalization.py`, numeric quantization,
  `datum_frame.source_geometry` inverse transformation and Native coordinates
  are unchanged. The transform remains a sidecar, not a new model input.
- The optional `point_weights` config field activates the existing Image+PC
  input implementation for both training and inference. RGB-only configs still
  use their existing path. PCAD Label/Value CE, sigmoid Pointer loss and selected
  candidate feedback remain unchanged. Frozen point encoder weights are referenced
  externally; the existing checkpoint saves the trainable point projectors.

## Multimodal reuse provenance

The reusable point module was copied unchanged from
`Pointer-CAD-final-rgb-point-unified-v11-20261106/pcad_extended/pointcloud.py`
(revision `0d70830c71a84702bafcc4d81d2ea67707dd7b49`). Its PointCloud,
FrozenUtonia, spatial_reduce, PointTokens and PointCloudConditioner definitions
were compared by AST against the current Image+PC→CQ implementation in
`Pointer-CAD-image-point-cq-retrain-20261106/oneshot/pointcloud_encoder.py`:
all are identical. Only the existing asset-reader adapter differs.

RGB ordering/loading and Qwen soft-point-slot fusion reuse the already prepared
PCAD RGB+PC adapter. Utonia-Small 0.1.2 is frozen/eval/FP32; the same FPS/Voronoi
reducer and feature/coordinate projectors produce up to 128 occupied tokens.
Existing CAD-world-mm assets become metres once, with no centering or extra
scaling. This point input does not define or replace PCAD normalization.

The previous audit's missing-point-path finding was scoped to endpoint-union;
an independent prepared PCAD RGB+PC worktree already existed. This repair reuses
its input integration. It does not alter that worktree or its formal DDP trainer.
The repaired branch's runnable entrypoint is still the existing single-device
`pcad_train.py`; no new distributed training pipeline is claimed here.

## Data update scope — no full data regeneration

Use `scripts.pcad_reencode_strict` for explicit records. It writes a new overlay:

1. Re-encode only Sketch actions whose previous plane key is WORLD_DATUM or
   SKETCH_REFERENCE. Recompute that action's numeric bins, pointer positions,
   NA lane and cref spans with the existing encoder. Other action payloads and
   End are preserved exactly as JSON values.
2. Remove datum parameters and obsolete plane-bank aliases from **all** snapshots,
   including snapshots for unaffected actions. The five original typed banks
   retain their order and keys. Candidate offsets are resolved by key as before.
3. Symlink existing Native arrays, raw candidates, CRS, bindings and normalization.
   No geometry execution, Native sampling, image generation or cloud generation.
4. Optionally attach already available canonical surface-cloud locators after
   identity/variant/split/RGB matching. Do not generate missing assets.
5. Mark the new supervision/checkpoints with `strict-typed-frame-20261107` so old
   datum-conditioned artifacts cannot be mistaken for repaired training inputs.

Example (run from this worktree):

```bash
CUDA_VISIBLE_DEVICES='' bash scripts/run_pcad.sh --model -m scripts.pcad_reencode_strict \
  --records /path/to/existing/record/supervision.json \
  --conditioning /path/to/selected-canonical-rows.json \
  --output /path/to/new-strict-overlay
```

`--conditioning` is optional for RGB-only repair. Its file is a JSON list of
explicitly selected canonical rows. The output `records.json` contains revised
paths/action lengths and repair receipts, not a newly published corpus release.
The overlay uses absolute symlinks; keep the referenced production files available.

**Only three real-record overlays were created in this task.** Before formal
corpus training, apply this lightweight metadata/affected-Sketch update to the
chosen training release and update its lengths/paths in the indexes. That is a
supervision/index revision, not another CRS/Native/RGB/PC production cycle.
The existing 40K release was not rewritten or certified as already migrated.

## Checks actually run

- 24 focused CPU regression tests passed: grammar, endpoint/Union, remaining
  positives, feedback, strict plane/type routing, post-commit references,
  empty-state frame independence, unchanged inverse transform and point influence.
- Three existing real Train records, 11 construction actions plus three End
  samples, verified without OCC. E01/Train05693 needed no token changes.
  E02/Train03762 action0 changed from `pface WORLD_DATUM/XY` to `cplane`;
  18→27 visible tokens, no Pointer event. E08/Train37524 action0 also changed;
  its 2,172-token action2 still selects `FACE/body_000001/3` using `pface`.
  Nine construction actions and all End payloads were unchanged. All Native
  arrays are reused. Every saved bank matches the current frozen-state builder.
- Empty S0 geometry and model prefix are identical under different sidecar frames.
  Normalization equals the original production metadata; transform/inverse
  round-trip passes. No normalization/inverse source edits were made.
- **Actual pretrained Qwen3.5-2B + actual pretrained Utonia-Small, CPU only:**
  E02 action1, original eight RGB views, real 8,192-point cloud, 128 point tokens,
  701 prefix positions + 10 action tokens; one forward/backward, zero optimizer
  updates. Total loss 9.855528 (value 9.128199, pointer 0.727330). Gradient norms:
  LoRA 70.4944, feature projector 77.0141, coordinate projector 9.65237,
  Label/Value head 51.2726, Pointer head 47.3612, feedback 0.272008.
  Frozen point encoder has no gradients. Runtime about 37.5 seconds.
  PyTorch attempted CUDA discovery and emitted a warning; all tensors and
  computation were on CPU with CUDA_VISIBLE_DEVICES empty.

Evidence under `outputs/strict-frame-01/`: `verification.json`, `smoke.json`,
`smoke-01.log`, `tests-01.log`, `point-tests-02.log`, the three overlay directories
and their `strict-repair.json` receipts. These outputs are not committed datasets.
No GPU jobs, optimizer updates, full-corpus scan/replay or bulk hashes occurred.

Reproduce only the bounded CPU model check in a fresh log/result path:

```bash
CUDA_VISIBLE_DEVICES='' \
PCAD_PYTHON=/mnt/afs/L202500475/Pointer-CAD-qwen35-utonia-small-20261104/.venv/bin/python \
bash scripts/run_pcad.sh --model -m scripts.pcad_strict_smoke \
  --record outputs/strict-frame-01/E02/supervision.json --action 1 \
  --model /mnt/afs/L202500475/hf-data/models/Qwen3.5-2B \
  --point-weights /mnt/afs/L202500475/experiments/img-pointcloud-to-cq-20261104/weights/utonia_small.pth \
  --output /path/to/new-smoke.json > /path/to/new-smoke.log 2>&1
```

The restored semantics and bounded multimodal forward/backward are verified;
free-running CAD quality and full-scale training are not claimed by this check.
