# Reproduction

All commands run from the integration worktree on the primary CCI. No ACP submission is included. `scripts/run_unified.sh` uses `/root/miniconda/envs/zero2cad-rp/bin/python`, the validated Backbone `.runtime` and existing local Qwen3.5 weights. Do not upgrade the PointerCAD environment.

Apply `patches/integration.mbox` with `git am` onto `7b27e268554feaee77769b3aef36cb2e26c7476b` in a fresh worktree. `source/` contains changed files plus the inherited v2.1 production dependency files. The package excludes datasets, Native packs and pretrained weights.

Required existing inputs:

- `/mnt/afs/L202500475/hf-data/models/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- `/mnt/afs/L202500475/Pointer-CAD-qwen35-backbone-20261102/.runtime` (or set `QWEN35_RUNTIME`).
- `/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/data-smoke/selection.json` and referenced Native/images.
- `/mnt/afs/L202500475/experiments/pointer-pre500k-20261102/cohort/{selection,manifest}.json` and referenced assets.
- `/mnt/afs/L202500475/outputs/sketch-numeric-20261102/cohort.json` (48 train calibration records only).
- `/mnt/afs/L202500475/outputs/sketch-numeric-20261102/extension30/complex-probe/cohort.json` with exact four archive offsets into existing `/mnt/aoss/mixed500k-v2-20261102/assets/`.
- CAD worker Python `/root/miniconda/envs/cadquery2crs/bin/python`; B3 `/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021`.

CPU regression (81 unique tests):

```bash
scripts/run_unified.sh -m pytest -q tests/test_qwen35_backbone.py tests/test_pointer_selection.py tests/test_pointer_pre500k.py tests/test_sketch_v2.py tests/test_unified_integration.py tests/test_pointer_v06_inference.py tests/test_pointer_v06_consumer.py tests/test_pointer_v06_batch2_ddp.py tests/test_pointer_v05_owner_state_context.py -k 'not fp32-eager and not gloo'
```

Two other unique tests use their required environment, for 83 total:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /root/miniconda/envs/PointerCAD/bin/python -m pytest -q 'tests/test_pointer_v06_inference.py::test_action_local_cache_matches_qwen_mrope_heads_and_pointer_feedback[fp32-eager]'
CUDA_VISIBLE_DEVICES='' scripts/run_unified.sh -m pytest -q tests/test_pointer_v06_batch2_ddp.py::test_batch2_gloo_uneven_fallback_partial_idle_and_collective_failure
```

Gloo needs local socket access. The old Qwen2.5 diagnostic helper expects Transformers 4.x and is intentionally tested in the unchanged legacy environment.

Initialization was created once at the recorded code commit; use the delivered `initialization/step0.pt`. The reproducible creation command at that commit is:

```bash
scripts/run_unified.sh scripts/initialize_unified.py --config config/unified/primary.json --output outputs/new-initialization > outputs/new-initialization.log 2>&1
```

Factory `models.crs_pointercad.unified:factory` loads strictly from `args.initialization`. It restores all non-backbone state, language LoRA, frozen numeric anchor/gain/scales, gate, GNN/candidate/Native tensors and BatchNorm buffers. It never loads an optimizer. Metadata records initialization ID, exact model revision, tokenizer revision, grammar, seed and code commit. New ablation arms must restore this state and create new AdamW. The supplied state is step zero, not the smoke state.

Measured smoke commands (use fresh directories):

```bash
scripts/run_unified.sh scripts/validate_unified.py --initialization initialization/step0.pt --output outputs/new-smoke > outputs/new-smoke.log 2>&1
scripts/run_unified.sh scripts/validate_unified_decode.py --checkpoint outputs/new-smoke/smoke.pt --output outputs/new-decode > outputs/new-decode.log 2>&1
scripts/run_unified.sh scripts/validate_unified_geometry.py --output outputs/new-geometry > outputs/new-geometry.log 2>&1
scripts/run_unified.sh scripts/validate_unified_program.py > outputs/new-program.log 2>&1
```

The smoke explicitly records `config/unified/diagnostic-role-overrides.json`. Those values enable bounded interfaces; do not promote them to production calibration. The primary config fails explicitly on unresolved roles. `validate_unified_program.py` writes only its fixed integration-output subdirectory.

Prepared controlled run, **not started** (four priority arms × 50 = 200 updates, maximum shared budget 350):

```bash
scripts/run_unified.sh scripts/probe_pointer_pre500k.py --factory models.crs_pointercad.unified:factory --initialization initialization/step0.pt --cohort /mnt/afs/L202500475/experiments/pointer-pre500k-20261102/cohort --output outputs/pointer-controlled-01 --variants P1-GNN-0.1 P1-GNN-0.01 P1-GNN-feedback P1 --updates 50 --actions-per-update 4 --shared-budget 350 --role-overrides config/unified/diagnostic-role-overrides.json --filters off > outputs/pointer-controlled-01.log 2>&1
```

For all eight arms use `--updates 43` and list all arms from `config/pointer_pre500k/experiment.json`: 344 updates total. These are alternative allocations of one shared 350-update budget, not additive jobs. Monitor held-out EDGE Hit@1/5, Recall@10, predicted-prefix set recall/exact set, single-pointer regression and 10K+/20K+ stress. Do not decide from train loss alone.

Future trainer interface, **do not launch until v3 final overlays and role calibration are approved**:

```bash
scripts/run_unified.sh scripts/train_pointer_v06_ddp.py --selection FINAL_V3_SKETCH21_INDEX --output NEW_RUN --sketch-version sketch-v2.1 --unified-initialization initialization/step0.pt --unified-config config/unified/primary.json --numeric-role-overrides APPROVED_ROLE_CONFIG
```

The existing scheduler, DDP checkpoint/resume and action sampler are reused. Unified entry requires published v2.1 overlays and validates actual required roles; it does not compile/publish Mixed500K. CLI help was checked; unified multi-GPU training was not started. Inference uses `scripts/infer_pointer_v06.py`, whose checkpoint dispatch restores the contract and chooses Sketch v2.1 grammar by default. Numeric references use cache off; production action cache is separately tested.
