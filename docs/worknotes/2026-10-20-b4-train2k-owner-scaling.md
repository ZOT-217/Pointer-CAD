# B4 Train2K Owner/Construction-State Context Scaling

Date: 2026-10-20

## Readiness

GO for a manual, single-GPU launch. No GPU training or ACP submission was started.

The experiment adds a `train2k` stage to the existing B4 trainer. It retains the Owner/Construction-State Context model, UV-Net/B-Rep encoder, Qwen-VL image conditioning, pre-action owner Body lookup, zero-initialized owner projection, single-positive Pointer CE, B3 v0.5 action order and candidate banks, fixed E1, and existing BatchNorm policy. It uses one process (`world_size=1`).

## Data Selection

The frozen selection is `/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/train2k-owner-state-context/train2k-selection.json` (SHA256 `5a76d5c40410fc0eb776a61f3f80f080c5e3e883ed23b1a7eba1081437717644`). The selector used the existing AOSS group indexes:

- `/mnt/aoss/zero2cad-train-20261019-A-0001`: 9,433 indexed samples.
- `/mnt/aoss/zero2cad-train-20261019-B-0001`: 6,724 indexed samples.

It selected 2,048 distinct physical records deterministically with seed `train2k-owner-state-context-20261020`. All selected sources are Arrow `train` rows. The selected set has 2,048 unique B4 identities and physical `(dataset, UUID)` pairs, with zero overlap against the 128 fixed E1 heldout identities. Eight indexed candidates were skipped because the current B4 reader could not use them. No CRS, Native, B3, or image artifacts were regenerated.

Train512 contributes zero records to this set. Its Arrow image reader addresses the upstream physical `test` split, while Train2K selects actual Arrow `train` records. Keeping Train512 records would also mix image protocols, so none were converted or mixed into Train2K.

Train512 read upstream original Arrow fields `image_0` through `image_7`, at 256x256, from the `test` split. Train2K training uses the sample package's canonical `blender-eight-view-rgb-4` renders with camera contract `signed-diagonal-orthographic-2`; the inspected selected sample is also 256x256 with eight views, but its rendering provenance and camera contract differ. Train2K is uniform within its training set. Fixed E1 continues to use the existing Arrow images so its targets and evaluation definition stay fixed. The Train512-to-Train2K comparison therefore changes training image domain as well as training-record count and optimizer budget.

## Training Budget

The frozen 2,048-record set contains 43,857 supervised actions and 81,037 Pointer targets per epoch. With accumulation of eight actions, that is 5,483 optimizer updates per epoch and 10,966 total updates over two epochs. The final partial accumulation block is included in that calculation.

Training starts from the original Qwen/LoRA/UV-Net initialization with seed `20261016`; the owner projection is zero initialized. It does not load the trained Train512 checkpoint. Optimizer and schedule remain AdamW at `1e-4` with cosine annealing over the derived 10,966-step budget. The checkpoint interval is 50 updates. Fixed E1 runs at step 0, approximately every 800 updates, at the Train512 compute-matched step 2,628, at epoch boundaries, and at completion.

The fixed validation set remains 128 records, 254 actions, and 1,192 EDGE targets. The fixed training fit report uses a deterministic 128-record subset of Train2K; it is a diagnostic subset, not an unbiased estimate of fit over all 2,048 records.

The Train512 final fixed E1 reference is `experiments/pointer-v05-b4-scaleup-20261016/train512-owner-state-context/fixed-eval-step-00002628.json`: ordinary unique EDGE 113/588, full EDGE 205/1,192, duplicate EDGE 90/531 strict and 90/531 inclusive, EDGE MRR 0.3066, and EDGE mean margin -0.8700. BODY was 126/185, FACE 35/69, and PROFILE 15/20.

## Owner Ranking Interpretation

The fixed evaluator sends each full candidate bank to `fixed_slot_ranking`; it does not apply a post-hoc mask for the ground-truth Body. Of the 1,192 E1 EDGE banks, 952 contain candidates from multiple Body owners, so the prediction ranks across owners. The other 240 contain candidates from only the ground-truth Body, so owner membership is constrained by candidate enumeration in those cases. The Train512 report's `wrong_owner_top1: 0/1192` should be read with that distinction; no model inference was run for this check.

## Launch and Resume

Run this one command inside the H100 single-GPU allocation:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-train512-owner-scale && bash config/pointer_v05_train2k_owner_state_context.sh
```

The launcher validates or creates the frozen selection, starts fresh if the Train2K output has no checkpoint, or resumes the highest numbered complete `step-*.pt` checkpoint from the same output directory. The existing checkpoint format restores model, optimizer, scheduler, RNG, global step, and action cursor. Metrics append to the existing JSONL file; an incomplete metrics-only directory is refused rather than restarted. After the final completion event and fixed E1 report exist at step 10,966, the command exits successfully without retraining.

Output directory:

`/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/train2k-owner-state-context`

Read the final fixed E1 report with:

```bash
OUT=/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/train2k-owner-state-context
STEP="$(printf '%08d' "$(jq -r '.optimizer_updates_total' "$OUT/train2k-selection.json")")"
jq '{
  global_step,
  train_action_loss: .train.mean_action_loss,
  validation_action_loss: .validation.mean_action_loss,
  ordinary_unique_EDGE: {
    strict: .validation.groups.ordinary_unique_EDGE.strict_top1,
    total: .validation.groups.ordinary_unique_EDGE.slots,
    MRR: .validation.groups.ordinary_unique_EDGE.tie_aware_mrr,
    mean_margin: .validation.groups.ordinary_unique_EDGE.mean_margin
  },
  EDGE: {
    strict: .validation.groups["type:EDGE"].strict_top1,
    inclusive: .validation.groups["type:EDGE"].inclusive_top1,
    total: .validation.groups["type:EDGE"].slots,
    MRR: .validation.groups["type:EDGE"].tie_aware_mrr,
    mean_margin: .validation.groups["type:EDGE"].mean_margin
  },
  duplicate_EDGE: .validation.groups["EDGE/identity:duplicate"],
  EDGE_candidate_bank_bins: (.validation.groups | with_entries(select(.key | startswith("EDGE/bank:")))),
  BODY: .validation.groups["type:BODY"],
  FACE: .validation.groups["type:FACE"],
  PROFILE: .validation.groups["type:PROFILE"]
}' "$OUT/fixed-eval-step-${STEP}.json"
```

## Cost and Interpretation

Train512 used 2,628 updates in about 4h16m on H100 MIG 3g.40GB and peaked at about 18.76 GiB allocated VRAM. Scaling that measured runtime by `10,966 / 2,628` gives about 17h48m of effective single-GPU time for Train2K. This is an estimate; AOSS storage throughput and evaluation time can change wall time. The model and batch configuration are unchanged, so allocated VRAM is expected to remain near the Train512 measurement, not increase from a larger tensor cache.

Compare final fixed E1 EDGE strict counts, duplicate strict and inclusive counts, MRR, margin, candidate-bank bins, and BODY/FACE/PROFILE against Train512's final report. Also inspect the Train2K checkpoint at update 2,628 for a compute-matched trajectory. A result may support or fail to support continued EDGE-ranking improvement under this scale-up, but it cannot isolate record count as the cause because total updates and training image domain also changed. Treat the fixed 128-record Train2K fit subset as a directional diagnostic only.
