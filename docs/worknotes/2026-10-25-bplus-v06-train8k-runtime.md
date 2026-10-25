# Train8K runtime review before manual ACP launch

Prepared from `7699e73db05e23aa665c060ee84429d613f28cfc`. No training, GPU benchmark, or ACP allocation was started. Dataset selection and published artifacts were reused without revalidation or hashing.

## Observed Train2K costs

Source: `/mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/metrics.jsonl` (about 5.3 MB), its final checkpoint metadata (CPU mmap), and launch stderr/header. There was one invocation, 10,966 optimizer updates and 87,714 actions. Metadata confirms two epochs, two ranks, four accumulated actions per rank, AdamW LR `1e-4`, fresh pretrained initialization, and cosine `T_max=10966` ending at zero LR.

| Component | Measured total | Per event | Share of invocation |
| --- | ---: | ---: | ---: |
| Training steps, including in-step CPU/I/O and GPU work | 46,569.83 s / 12.936 h | mean 4.247 s; median 3.208 s; p90 9.132 s; max 131.896 s | 89.84% |
| Fixed train + E1 evaluation, 16 events | 4,420.33 s / 1.228 h | mean 276.27 s; median 246.06 s | 8.53% |
| Checkpoint publication, 222 events | 227.89 s / 3.80 min | mean 1.027 s; median 0.874 s; max 8.171 s | 0.44% |
| Remaining startup/control/logging work | 619.00 s / 10.32 min | not separately instrumented | 1.19% |
| Entire invocation | 51,837.07 s / 14.399 h | | 100% |

The evaluation timer includes 256 fixed train actions plus 254 E1 actions, not just validation. A regular checkpoint is 260,118,257 bytes (260.1 MB / 248.1 MiB); all 222 files occupy 57.60 GB. The initial checkpoint is smaller because AdamW moments do not exist yet. Launch header to initial-checkpoint mtime is approximately 464 s; this is an approximate startup observation, not a CPU/data-loading measurement. Step timers encompass collation, state loading, visual encoding on record changes, forward/backward and optimization, and use the maximum across ranks. They exclude gradient reports and some control collectives/logging. There is no recorded CPU/GPU phase breakdown or utilization trace to attribute their individual costs.

Peak allocated CUDA memory was 61,366,442,496 and 61,367,425,536 bytes (about 61.4 GB / 57.2 GiB per rank). GPU utilization and reserved/device memory were not recorded by this trainer. CCI currently exposes a CUDA installation/device name but lacks reliable utilization/memory access; GPU timing is left to the user's ACP allocation.

## Applied changes and code inspection

1. Train8K saves every 500 updates instead of 50. The shared launcher accepts `B4_V06_CHECKPOINT_EVERY`; its historical default stays 50, while Train8K defaults to 500. E1, epoch boundaries, interruption, initial and final checkpoints still force a save. For an uninterrupted run the number of distinct saves falls from 893 to 92, about 232.1 GB to 23.8 GB. At historical mean save latency this saves 822 s (13.7 min, about 0.4% of wall time). Gradient audit reports are also tied to this interval, so their unmeasured cost decreases. Recovery can lose up to roughly 500 updates (about 35 minutes at historical mean step time) after a hard failure.

2. The DDP action wrapper discarded the full per-action metric dictionary, but `training_v05.py` still computed pointer sorting, diagnostic BCE and CE, probability, grammar/text accuracy, and repeated per-scalar error summaries. These detached diagnostics are now optional and skipped by Train8K (`--training-metrics loss`). The pointer diagnostics alone perform up to five host scalar reads per slot: approximately 3.41 million reads over Train8K's two epochs; scalar summaries add more. These reads can synchronize the GPU. All loss terms, target/bank checks, scalar channel accounting, model calls, backward and optimizer behavior are retained. Evaluation and callers requesting details retain complete metrics. `--training-metrics full` restores the old diagnostics for an optional comparison. Expected benefit is removal of this known unused work; a percentage speedup cannot be measured from historical logs and is not credited in the estimate below.

3. Qwen already requests `attn_implementation="flash_attention_2"` with no fallback in `model.py`. The installed environment has Torch 2.4.1+cu124, Transformers 4.51.3, and `flash_attn`. Train2K startup stderr confirms the FA2 load path; the initial CPU-load warning precedes the builder's `.to(device)` and is not evidence of eager attention. Native graph attention already sets `need_weights=False`, reaching PyTorch's SDPA path. Actual native CUDA kernel selection is a runtime dispatch detail, not established by these logs. No attention implementation was changed.

4. Qwen uses non-reentrant gradient checkpointing; Native UV-Net uses non-reentrant activation checkpointing with BatchNorm buffer restoration and BF16 autocast. Both remain enabled. Disabling them risks memory exhaustion, given the observed peak and the longer action/geometry tail. No measured speedup/memory budget justifies that change.

5. This trainer does not use a DataLoader: it serially loads certified state and accumulates one action at a time. Each rank already reuses a collated record and frozen eight-view visual features across adjacent actions. Native packs use the existing bounded one-record cache and published-artifact path. CPU/AFS work may stall the GPU, but its duration was not recorded; no workers or cache system were added. `action_inputs_v05` selects the conditioning prefix plus current action into a batch of one with an all-ones mask, so cross-record padding is not a bottleneck. Full-record Atom maxima are not the lengths of every backbone forward. DDP already uses `no_sync()` for intermediate accumulation microsteps; its dynamic unused-parameter handling is retained.

## Revised estimate and first epoch

With 44,548 updates and the same mean step time, training steps take 189,184.11 s (52.55 h). There are 17 fixed evaluation events: initial, 14 multiples of 3,000, first epoch and final. Historical mean cost gives 4,696.60 s (1.30 h). The 92 saves add about 94.44 s; reusing the observed 619 s residual gives **54.05 h**, versus **54.28 h** with 50-step saves. This corrects the previous approximately 53 h estimate, which mainly described the training-step component.

Plan for approximately **54 h on 2×80 GB H100**, with a practical **50–65 h planning range**, not a statistical confidence interval. Diagnostic removal may reduce this; AFS load, startup, different geometry/action lengths, and the long tail may increase it. No unmeasured percentage improvement is promised. The two epochs, 8,192 records, 178,191 actions/epoch, global batch 8, fresh initialization, losses, AdamW, LR and full cosine schedule are unchanged.

The existing loop automatically saves `step-00022274.pt` and writes `fixed-eval-step-00022274.json` at the first epoch boundary, then continues epoch two. This observation is already visible in `metrics.jsonl` and invocation logs. It is not an early-stop condition, and no `--max-steps 22274` is used. Read that existing E1 report; no extra evaluation is needed while the two GPUs are training. Additional Sketch diagnostics can use that saved checkpoint later through the commands in the preparation note, substituting step 22,274 and separate output paths.

## Manual ACP commands

Launch/resume the actual two-epoch run inside a two-H100 allocation:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
bash config/pointer_v06_train8k_ddp2_acp.sh
```

Output remains `/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/training/train8k-ddp2-owner-state-context`; logs are under `logs/launch-*`, with structured `metrics.jsonl` alongside the checkpoints. Rerun the same command after interruption. Source identity checks remain active: freeze this code revision once training starts.

An ACP timing comparison is optional, not a launch gate. The existing wall-budget option provides a bounded run without changing the full cosine schedule. The following performs two short invocations in separate profile directories; **do not run these concurrently with the actual training job**:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
PROFILE_ROOT="/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/profiling/$(date -u +%Y%m%dT%H%M%SZ)"
for METRIC_MODE in full loss; do
  B4_V06_SELECTION=/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/data/selection.json \
  B4_V06_OUTPUT_ROOT="$PROFILE_ROOT" B4_V06_RUN_NAME="profile-$METRIC_MODE" \
  B4_V06_CHECKPOINT_EVERY=500 B4_V06_EVAL_EVERY=3000 \
  B4_V06_TRAINING_METRICS="$METRIC_MODE" B4_V06_MAX_WALL_SECONDS=1800 \
    bash config/pointer_v06_ddp_acp.sh ddp2 || break
done
```

The trainer reserves 900 s of the wall budget for saving/exiting, so it requests interruption after about 900 elapsed seconds, checked at optimizer boundaries; startup and initial evaluation are included. This is not a hard timeout. Very slow startup can leave few measured updates. Compare the **same global steps** in the two `metrics.jsonl` files after excluding the first ten updates; use their common step range because action costs vary greatly. Do not compare averages over different action ranges. If there are too few common updates, these runs do not establish a speedup. The actual launch above has neither a wall budget nor a step cap.

## Minimal verification

- Bash syntax and captured launcher arguments confirm two ranks, two epochs, global batch 8, checkpoint interval 500, E1 interval 3,000, loss-only training metrics, and no step/wall cap in the normal launch. Capture used a stub Python executable in a temporary output directory, not torchrun.
- CPU tests use the existing small certified Native selection, not the 8K corpus. Three actions cover EDGE, scalar, structured records and final root ordinal; loss, every parameter gradient and Native buffers match bit for bit between complete and skipped diagnostic modes. Patched diagnostic helpers ensure the training path never invokes them.
- Targeted CPU checks passed: `tests/test_pointer_v06_consumer.py` (4), `tests/test_pointer_v05_categorical_objective.py` and `tests/test_pointer_v05_consumer.py` (35), for 39 tests total. The trainer CLI loads with the new metrics option.
- No GPU forward/backward, full-corpus checks, historical evaluation regeneration, model/data hashing or training launch was performed for this review.
