# B+ v0.6 inference P1 fixes — 2026-10-22

Implemented the three findings from independent audit `5659e2046e9dafe71140ec41dbd7ff9fc060ba25`, starting from inference commit `2f55b4e9bc6adeaccbf2fc65a958f0337cdb6094` in isolated worktree `/mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022`. The canonical pointer/0.3 grammar, B3 supervision, checkpoint format, inference CLI and both public entrypoints are unchanged. The active Train2K checkout and production lanes were not modified.

## Changes

1. `scripts/pointer_v06_cad_worker.py:CadSession.bind` omits forced inline RESOLVED_GEOMETRY atoms for B3 selection-use roles `reference_plane` and `references[i].source`. Ordinary resolved references retain their candidate's inline geometry.
2. `models/crs_pointercad/inference_v06.py:ModelPredictorV06.start_action` wraps only `_native_maps` extraction with the existing `uvnet_bn_batch_stats(model, True)` helper used by fixed E1. Non-UV-Net modules remain in eval mode, BN running buffers are restored, and the existing no-grad/CUDA BF16 guard is retained.
3. FRAME3 record predictions are projected before queuing numerical atoms. Float64 calculations normalize x, orthogonalize y and construct right-handed z, preserving the predicted origin. Zero, parallel/coplanar or non-finite axes produce typed `GenerationFailure` (`degenerate_frame` or `nonfinite_record`). The existing `.17g` serialization preserves double precision. Training targets, record heads and CRS tolerances are unchanged.

## Focused verification

Run from this worktree:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda/envs/cadquery2crs/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_pointer_v06_cad_worker.py
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda/envs/PointerCAD/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_pointer_v06_inference.py
```

Results: **22 passed** (CAD worker; seven existing third-party deprecation warnings) and **14 passed** (inference), no skips. The regressions exercise:

- Real incremental B3 grammar binding for the authored Sketch plane and declaration-source selection-use fixtures, with no forced geometry; Sketch plane next expects `<frame>`. The ordinary Revolve resolved-axis fixture still receives its inline Line3D atoms.
- Actual `start_action` Native encoding against accepted E1 batch-stat extraction on the saved `sample-20329` pre-action state with six faces. Repeated extraction agrees exactly, all BN buffers stay identical, only UV-Net BN layers temporarily enter training mode, and no gradients are enabled. The same check passes with an empty live CAD snapshot.
- Actual FRAME3 record-head queueing and numeric serialization. A float32-quantized 45-degree frame fails the unmodified CRS validator before projection and passes afterwards; origin is preserved. Axis-aligned and repaired right-handed frames pass; zero, parallel/coplanar and non-finite axes fail explicitly.
- Existing inference regressions, including shared image/continuation execution and partial-result handling.

No unresolved issue remains among these three findings. The full neural GPU acceptance remains the user's next experiment with a trained v0.6 checkpoint. These CPU/tiny-model checks do not establish learned generation quality. No GPU inference/training or ACP job was launched, and no dataset was regenerated or recertified.

## First real-checkpoint smoke (user launched)

Run once the trained checkpoint below is available. These commands were prepared, not executed:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
CHECKPOINT=/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00000050.pt
SAMPLE=/mnt/aoss/zero2cad-train-20261019-A-0001/dataset/train/ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__20329__c951c0fd-5585-d9f3-2fe4-cc0e6f0f6a6e
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 \
  /root/miniconda/envs/PointerCAD/bin/python scripts/infer_pointer_v06.py image_to_cad \
  --checkpoint "$CHECKPOINT" --images "$SAMPLE"/modalities/images/view_0{0..7}.png \
  --max-actions 8 --output-dir /tmp/bplus-v06-first-checkpoint-images
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 \
  /root/miniconda/envs/PointerCAD/bin/python scripts/infer_pointer_v06.py continue_from_state \
  --checkpoint "$CHECKPOINT" --images "$SAMPLE"/modalities/images/view_0{0..7}.png \
  --prefix-crs "$SAMPLE"/variants/000-v000/representations/crs.json --prefix-actions 2 \
  --max-actions 8 --output-dir /tmp/bplus-v06-first-checkpoint-prefix
```

Successful checkpoint loading/forward and successful CAD generation are separate observations. Full generation acceptance requires committed predicted actions and a final CRS/STEP; a handled failure alone is not sufficient.
