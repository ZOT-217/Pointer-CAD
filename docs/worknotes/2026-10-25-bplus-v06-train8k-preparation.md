# B+ v0.6 Train8K Preparation

Prepared 2026-10-25 from audit commit `2bd5bfcabad0b186f832cec4d831edf6d424f855`. The full training job was not launched.

## Frozen Selection

Train8K is 8,192 records, matching the established `points: 8192` stageone production setting. The exact manifest is `/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/data/selection.json`; summary is `data/selection-summary.json`. It uses all 2,048 Train2K records and adds 6,144 records ranked by `SHA256("pointer-v06-train8k-20261025-sha256-rank-v1|<sample_key>")`, with sample key as the tie-break. Selection excludes the fixed 128-record E1 set and duplicate physical sources.

The stageone index has 69,793 successful rows. Applying the Train2K training eligibility contract yields 69,721 candidates. Only the selected records were checked: each has its published B+ v0.6 overlay, Train Ready Native record and nonempty `record.pack`, CRS, and canonical eight-view image manifest and image files. No overlays, images, or geometry were regenerated. Shared overlay root is `/mnt/afs/L202500475/experiments`; Train8K overlays remain in the stageone output and E1 overlays remain in the Train2K data directory.

Train8K has 178,191 actions and 341,041 pointer targets per epoch (356,382 actions across two epochs). Command Atom lengths across records are min 77, median 621.5, p90 1,307, mean 765.083, max 28,341. The nested Train2K set has 43,857 actions and 81,037 pointer targets per epoch; its command Atom lengths are min 77, median 624, p90 1,292, mean 751.187, max 15,742. The longer Train8K tail is relevant to input memory. These are serialized Atom counts, not tokenizer subtoken counts.

## Training Configuration

`config/pointer_v06_train8k.json` records the frozen settings. Initialization is fresh from the original local Qwen2.5-VL-3B-Instruct base at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`, with new LoRA and task heads; the final Train2K checkpoint is a comparison baseline, not the Train8K initializer.

The existing `CRSExpandedPointerCAD` B+ v0.6 builder is retained: LoRA rank 8, hidden size 2,048, pointer dimension 128, `TYPE_POOLED` registry context, Native B-Rep/UV-Net, numeric profile `v05`, and Owner context. The frozen local AutoProcessor/tokenizer and 121-label grammar (SHA-256 `d51ff734758b4a0d563ec30456d4c42d4efe82018b79cd59473b15b96ffc79ec`) are unchanged. Supervision and ordered pointer candidate banks come from the published `0.6-causal-generative` overlays. Training retains eight canonical rendered views and the certified pre-action Native state/Owner context; fixed E1 retains its existing Arrow eight-view images.

Loss code and weights are unchanged: grammar cross-entropy, single-positive pointer cross-entropy per pointer slot, scalar regression (MSE for parameter/geometry scalars and SmoothL1 beta 1 for the final result-body ordinal), structured-record MSE, and the existing text cross-entropy term; the four `ExpandedLoss` weights remain 1.0. No model architecture or objective was added.

The run is two epochs, two-process DDP on two H100s, BF16, AdamW at `1e-4`, and eight global actions per optimizer update (nominally four actions per rank). Existing action ordering sorts identities then applies the epoch-specific shuffle from seed `20261016`. The trainer derives `22,274` updates per epoch and `44,548` total as `2 * ceil(178191 / 8)`, with a final partial seven-action block each epoch. The existing cosine scheduler uses this derived total. Following the [runtime review](2026-10-25-bplus-v06-train8k-runtime.md), checkpoints are every 500 steps; fixed E1 evaluation remains every 3,000 steps and at epoch/final boundaries. Training skips unused per-action diagnostic statistics; fixed E1 retains every metric. Because both records and action/optimizer exposure scale, Train2K versus Train8K does not isolate dataset size alone.

## ACP Launch and Resume

From the prepared checkout, inside the two-GPU ACP allocation:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
bash config/pointer_v06_train8k_ddp2_acp.sh
```

The output is `/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context`. Each invocation gets a separate `logs/launch-*` console and rank log directory; metrics and `step-XXXXXXXX.pt` checkpoints use the existing trainer layout. To resume, rerun the same command: the trainer finds the latest complete checkpoint and restores model, optimizer, scheduler, per-rank RNG/buffers, and action cursor after checking the run metadata and data identity.

## Fixed E1 Evaluation

The existing Train2K final report remains the baseline: `/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/fixed-eval-step-00010966.json`. On the 128-record E1 set (254 evaluation actions), it reports loss `2.55731`, grammar accuracy `0.77136`, strict EDGE accuracy `291/1192`, EDGE MRR `0.38659`, scalar MAE `0.20847`, and structured-record MAE `0.09662`.

After Train8K completes, evaluate its final checkpoint with the same E1 records and metric definitions:

```bash
/root/miniconda/envs/PointerCAD/bin/python scripts/evaluate_pointer_v06_fixed_e1.py \
  --selection /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/data/selection.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context/step-00044548.pt \
  --report /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/fixed-e1-step-00044548.json \
  --device cuda:0
```

## Sketch Termination Diagnostics

The prepared manifest is `evaluation/termination-probe-manifest.json`. It contains 16 eligible Curve lists across six held-out E1 records (`sample-01530`, `sample-02913`, `sample-03841`, `sample-05081`, `sample-00844`, `sample-05569`), for 48 held-out continue/exit decisions, plus `sample-20329` as a separate train diagnostic (57 decisions total). Each E1 list contributes early-continue, penultimate-continue, and GT-exit points. The existing probe physically truncates every model input at the scored Grammar decision and reports legal `<es>` and `<sx>` logits, ranks, GT label, and continue-minus-best-exit margin.

Run the GT-prefix probe after training:

```bash
/root/miniconda/envs/PointerCAD/bin/python scripts/probe_pointer_v06_termination.py \
  --manifest /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/termination-probe-manifest.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context/step-00044548.pt \
  --output-dir /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/gt-prefix-step-00044548 \
  --device cuda:0
```

The existing numeric-feedback probe uses `sample-20329` after its third Curve, compares raw feedback against `sig6` and `fixed3` numeric serialization, records the written scalar values/subtokens and `<es>`/`<sx>` logits, and runs the current image-to-CAD path if a branch naturally commits. It uses the corrected inference serializer. The accepted Train2K raw trace/reference and E1 GT-prefix results are comparison inputs; only the checkpoint under test changes:

```bash
/root/miniconda/envs/PointerCAD/bin/python scripts/probe_pointer_v06_numeric_feedback.py \
  --manifest /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/termination-probe-manifest.json \
  --reference-summary /mnt/afs/L202500475/outputs/pointer-v06-numeric-rescue-20329-20261024/summary.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context/step-00044548.pt \
  --output-dir /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/numeric-feedback-step-00044548 \
  --device cuda:0
```

The companion rescue probe measures a controlled counterfactual: it substitutes aligned GT scalar values into model context for either every aligned scalar or only the first scalar, and stops alignment at the first structure or scalar-role divergence. It reports the termination decision and whether the Sketch commits. Its accepted step-10,966 Train2K trace remains the baseline input:

```bash
/root/miniconda/envs/PointerCAD/bin/python scripts/probe_pointer_v06_numeric_rescue.py \
  --manifest /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/termination-probe-manifest.json \
  --baseline-trace /mnt/afs/L202500475/outputs/pointer-v06-prefix-divergence-20329-20261024/trace-after-curve-3.json \
  --baseline-summary /mnt/afs/L202500475/outputs/pointer-v06-prefix-divergence-20329-20261024/summary.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context/step-00044548.pt \
  --output-dir /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/numeric-rescue-step-00044548 \
  --device cuda:0
```

For actual free-running generation and Sketch decision traces, the existing inference benchmark supports eight held-out E1 requests in both image-to-CAD and continuation modes. This keeps its fixed input manifest and captures natural termination, failure, or diagnostic limits in generation traces:

```bash
/root/miniconda/envs/PointerCAD/bin/python scripts/benchmark_pointer_v06_freegen.py benchmark \
  --manifest benchmarks/pointer_v06_freegen_20261023/manifest.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context/step-00044548.pt \
  --output-dir /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/freegen-step-00044548 \
  --max-actions 64 --max-atoms-per-action 512 --max-qwen-tokens 8192 \
  --qwen-cache off --grammar-runtime reference --diagnose-sketch

/root/miniconda/envs/PointerCAD/bin/python scripts/evaluate_pointer_v06_freegen.py \
  --results /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/freegen-step-00044548/results.jsonl \
  --output /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/evaluation/freegen-step-00044548/geometry-metrics.jsonl
```

The GT-prefix set is the 16-curve-list held-out termination comparison. Numeric feedback sensitivity and controlled scalar replacement are mechanistic single-sample probes on `sample-20329`; the free-generation benchmark covers eight held-out E1 records. These diagnostics are not evidence of broad free-running CAD success. No CUDA device is available on CCI, so no GPU forward/backward or inference smoke was run; ACP diagnostics remain post-training.
