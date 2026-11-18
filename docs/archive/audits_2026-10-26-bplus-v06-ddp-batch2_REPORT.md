# B+ v0.6: opt-in Batch2 DDP integration, 2026-10-26

The future v0.6 trainer now supports Qwen-only Batch2 through `ActionLossModule.forward()`, including when that module is wrapped in DDP. Sequential execution remains the default. Integrated Batch2 measured **2.095 actions/s, 1.28–1.42×** the bracketed sequential baseline on the fixed certified workload. **READY FOR DDP SMOKE**, not production-ready: CCI measurements use one H100 MIG 3g.40gb, without DDP communication.

Development branch: `perf/bplus-v06-ddp-batch2-20261026`, based on performance commit `1bdef0c33609f63329818112c0ed4bd09e931b3f`. Worktree: `/mnt/afs/L202500475/Pointer-CAD-bplus-v06-perf-20261026`. The frozen Train8K worktree, configuration, processes, outputs and checkpoints were not modified. No inference files or defaults were changed; optional KV caching remains disabled by default and numeric feedback serialization is unchanged.

## Implementation and training mathematics

- `scripts/pointer_v05_ddp.py`: the existing action-loss wrapper accepts exactly two prepared actions through `forward(actions=...)`, invokes `training_action_losses_v06()`, and returns both differentiable action losses. Its single-action and idle-anchor paths remain available, including to existing v0.5 callers.
- `scripts/pointer_v06_batching.py`: shared optimizer-update code used by both the trainer and bounded benchmark. Adjacent actions are grouped without reordering. Every trainable forward goes through the wrapper/DDP. The existing helper batches only Qwen; Native UV-Net, BN, Owner context, execution-local states, certified banks and objectives remain action-specific.
- `scripts/train_pointer_v06_ddp.py`: opt-in flags, policy metadata/source identity, and per-update batching counters. DDP retains `find_unused_parameters=True` and `broadcast_buffers=False`. BF16, LoRA, FA2, non-reentrant activation checkpointing, clipping and the optimizer/scheduler definitions remain unchanged.

Each microstep backpropagates `sum(action_losses) * world_size / global_action_count`. DDP's rank averaging therefore yields the same global action mean, including partial final blocks. It never averages by the number of batched forwards. A MAX reduction of local group counts establishes a common schedule; ranks with fewer groups use the existing idle anchor. All but the globally final microstep use `no_sync()` around both forward and backward. This preserves gradients from heads used only in earlier microsteps.

Preparation retains the existing adjacent-record frozen visual cache. It loads the local update's CPU states and frozen visual tensors before trainable forwards, allowing the memory guard and common schedule to be computed. Trainable Native/Qwen graphs exist for one group at a time; no trainable LoRA activations are cached, shared or detached. This preparation order differs from the original streaming loop and can retain several records' frozen visual tensors until the update finishes.

Preparation exceptions, forward exceptions/nonfinite losses and nonfinite clipped gradient norms are checked collectively before backward or any optimizer step, respectively. All ranks reject together with diagnostic messages. Ordinary arbitrary backward failures and CUDA OOM are not recovered; restart/retry machinery was not added. Detached losses are read at update boundaries. Forward finite checks still synchronize once per group deliberately, to support collective failure handling.

Batch2 requires `--training-metrics loss`; requesting full per-action diagnostics with Batch2 raises an error. Fixed E1 behavior remains unchanged. The policy is part of strict checkpoint metadata, so switching execution settings cannot silently resume an incompatible run.

## Memory guard

Defaults: `--batch-actions 1`; opt-in `--batch-actions 2 --batch-max-padded-tokens 2304 --batch-max-native-entities 1024`.

An adjacent pair uses Batch2 only when **both** `2 * max(action_Qwen_lengths) <= 2304` and the pair's total `faces + edges + loose_edges <= 1024`. Token lengths include the conditioning prefix and the action's exact final boundary, including the sequence-final token where applicable. The guard reads existing CPU metadata. A rejected pair becomes two sequential forwards, retaining order and supervision. An odd tail becomes a singleton and is counted separately from guard fallbacks. There is no repacking or runtime OOM retry.

These are explainable size proxies, not a full-dataset memory guarantee. The selected MIG workloads do not cover the historical 61.4 GB full-H100 tail or the population's longest Sketches. Native geometry resolution, head activations, frozen visual retention, allocator behavior and sequence lengths may require stricter thresholds. `--batch-actions 1` is the explicit baseline/fallback for future runs.

## Focused correctness checks

Twelve focused CPU tests passed: six integration/performance tests and six existing wrapper/Gloo/block regressions. Real small certified examples use different execution-local states and pointer banks. The unchanged certified loss verifies every scored bank's complete CandidateKey order and target-index mapping against that action's certified snapshot, including Owner-aware targets.

FP32 sequential versus integrated Batch2 and forced sequential fallback checks compare per-action losses (`atol=rtol=1e-5`), active gradient parameter sets, clipped gradients (`atol=2e-5, rtol=2e-4`) and exact Native BN buffers with stochastic layers disabled while BN stays in training mode. They also establish a successful finite optimizer/scheduler update. Action-local bank reuse retains its prior check.

A real two-process CPU/Gloo test uses tiny checkpointed dynamic FACE/EDGE/Owner heads. Nine actions form a global-eight block plus a global-one tail. One rank rejects a pair, yielding unequal group counts; the other rank has a final idle graph. Owner is active only earlier. Active gradients and post-update parameters match a sequential global-mean reference (`atol=2e-6, rtol=2e-5`); both ranks perform exactly two optimizer/scheduler updates. Injected preparation exceptions, forward exceptions, NaN losses and NaN gradients reject collectively before any optimizer/scheduler step and leave parameters unchanged. This exercises real reducers and `no_sync()`, but does not substitute for NCCL with the actual Qwen graph.

The full-model MIG BF16 comparison uses the identical first four-action update, seed, base weights, real images, clipping and production builder; dropout alone is disabled in both variants. Sequential losses are `[10.403074, 15.783539, 21.205780, 27.107540]`; Batch2 changes only the second to `15.820805`. Maximum absolute/relative loss differences are **0.037266 / 0.2361%**. All **613** active gradient tensor names match and all gradients are finite; overall clipped-gradient relative L2 difference is **0.2870%**, maximum absolute element difference **0.000505**. All **66** saved non-backbone buffers, including Native BN, are bitwise equal.

The bounded BF16 acceptance limits are maximum relative action-loss difference <1%, overall clipped-gradient relative L2 <1%, matching active sets, finite gradients and exact Native buffers. Subgroups are not bitwise equivalent: Qwen LoRA relative L2 **1.1513%**, Native **0.9645%**, B-Rep projection **2.8220%**, context projection **7.3213%**, candidate encoders **6.2448%**, registry context **7.2417%**, Owner **0.0165%**, Grammar **0.1860%**, numeric heads **0.1277%**. Smaller subgroups' differences must not be hidden by the numeric-head-dominated total norm. These differences are consistent with a changed BF16 batched computation shape and are not a training-quality equivalence claim. Focused FP32 checks supply the tighter mathematical comparison. Successful subsequent BF16 optimizer updates run with production dropout in the throughput tests. Full details: [gradient-checks.json](gradient-checks.json).

## CCI throughput and memory results

Hardware: H100 MIG 3g.40gb, 60 SMs, 42,412,802,048 bytes device memory. Four actions/update, two warmup and four measured updates per variant, identical fixed action IDs/order/seed. Model startup, selected-record admission, snapshot saving and final parameter hashing are excluded. Timed updates include record/image collation, frozen visual encoding, state preparation, all trainable forwards/backwards, clipping and AdamW/scheduler. GPU synchronization brackets updates; process CPU seconds are recorded separately, not treated as pure GPU execution time. Bank reuse is enabled in all variants. Throughput uses production dropout; numerical checks use a separate dropout-disabled first update. Weights start from the production builder's base model rather than a Train8K checkpoint.

| Workload / execution | Actions/s | Mean update s | Peak allocated / reserved GiB | Fallback actions | Forwards/update |
|---|---:|---:|---:|---:|---:|
| Fixed, sequential before | 1.480 | 2.704 | 8.259 / 8.926 | 0/16 | 4 |
| Fixed, integrated Batch2 | **2.095** | **1.910** | **8.285 / 9.273** | **0/16 (0%)** | 2 |
| Fixed, Native limit 512 | 1.595 | 2.508 | 8.255 / 9.273 | 8/16 (50%) | 3 |
| Fixed, sequential after | 1.630 | 2.453 | 8.259 / 8.926 | 0/16 | 4 |
| Varied, sequential before | 1.387 | 2.884 | 8.254 / 8.984 | 0/16 | 4 |
| Varied, integrated Batch2 | **1.626** | **2.460** | **8.260 / 8.984** | **8/16 (50%)** | 3 |
| Varied, sequential after | 1.473 | 2.715 | 8.254 / 8.984 | 0/16 | 4 |

Fixed Batch2 speedup is **1.285–1.416×** against its before/after baseline; varied guarded Batch2 is **1.104–1.172×**. The intentionally tighter Native fallback is approximately baseline speed (**0.978–1.078×**); it demonstrates correct fallback, not an independent optimization. Peak values are PyTorch allocated/reserved memory, not total device usage. The guard kept these bounded workloads far below the MIG capacity without a retry mechanism; this establishes only their memory footprint.

The [fixed workload](workload-fixed.json) is unchanged from the prerequisite performance report: sample-20329 actions 1/2, sample-07256 action 2 and sample-09461 action 28. Token lengths are 763/1099/748/791, Native entity counts 0/18/18/802, and the complex action has 12 pointer targets. Both pairs pass the default guard. Native limit 512 rejects the second pair, so exactly two actions/update fall back for the Native reason.

The [varied workload](workload-varied.json) uses sample-09461 action 3, sample-07256 action 11, sample-09461 action 28 and sample-20329 action 3. Lengths are **1290/1072/791/781**, Native entity counts 52/177/802/18. The first pair's padded 2580 positions exceed 2304 and both actions run sequentially; the second pair passes. Actual fallbacks are exactly two actions/update for the token reason, with no reordering. No population-wide fallback rate is inferred from these eight selected actions.

CPU/host availability varies on CCI. Fixed sequential means changed from 2.704 to 2.453 s; varied means changed from 2.884 to 2.715 s, hence both comparisons are bracketed. Fixed Batch2 update times were 1.800–2.015 s; varied Batch2 2.180–2.789 s. A long filesystem wait occurred during one model startup, outside the timed updates. The current sequential rate is much higher than in the prerequisite session, so the old 0.825 actions/s must not be used as this integration's denominator. No new performance optimization or cross-session speedup claim is made. Raw per-update wall/process CPU timings, policy, actual sizes and fallback counts are in [measurements.json](measurements.json).

These results establish a working opt-in single-device integration and useful throughput improvement on the tested cases. They establish neither full-H100 performance nor NCCL correctness/speedup, nor training-quality parity. The remaining essential distributed check is the real two-GPU Qwen/LoRA/checkpointing smoke below; CPU/Gloo has already covered schedule, normalization, dynamic-head and failure coordination logic.

## Reproduction

Run from the development worktree. Raw invocation logs, timing JSON and gradient tensors are retained under `/mnt/afs/L202500475/experiments/bplus-v06-ddp-batch2-20261026`. Use a fresh output directory for every invocation. The harness refuses an existing output and does not evaluate, resume, checkpoint or write training data.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
BATCH2_PY=/root/miniconda/envs/PointerCAD/bin/python
BATCH2_SELECTION=/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/data/selection.json
BATCH2_AUDIT=docs/audits/2026-10-26-bplus-v06-ddp-batch2

CUDA_VISIBLE_DEVICES='' "$BATCH2_PY" -m pytest -q \
  tests/test_pointer_v06_performance.py tests/test_pointer_v06_batch2_ddp.py
CUDA_VISIBLE_DEVICES='' "$BATCH2_PY" -m pytest -q \
  tests/test_pointer_v05_ddp.py tests/test_pointer_v06_consumer.py \
  -k 'gloo or action_blocks or wrapper'

# Baseline: use --batch-actions 1; repeat it after Batch2 to bracket contention.
# Varied set: use workload-varied.json. Native fallback: add
# --batch-max-native-entities 512 to the fixed Batch2 workload.
BATCH2_OUT=/mnt/afs/L202500475/experiments/UNIQUE-batch2-cci
mkdir -p "${BATCH2_OUT}-logs"
set -o pipefail
"$BATCH2_PY" scripts/benchmark_pointer_v06_batch2_ddp.py \
  --selection "$BATCH2_SELECTION" --workload "$BATCH2_AUDIT/workload-fixed.json" \
  --output "$BATCH2_OUT" --global-actions-per-update 4 --batch-actions 2 \
  --warmup 2 --iterations 4 2>&1 | tee "${BATCH2_OUT}-logs/invocation.log"

# Initial-update BF16 comparison only: add to BOTH variants
# --disable-dropout --warmup 0 --iterations 2 --check UNIQUE-snapshot.pt.
# Snapshotting is excluded from throughput.
```

## Manual distributed smoke and future configuration

**Do not launch automatically.** Run the following only after a separate two-GPU allocation is available. It loads base Qwen with the production builder, never a frozen Train8K checkpoint. The nine-action workload deliberately produces unequal fallback counts and a final idle rank. One warmup and two measured passes give six optimizer updates total, covering full and partial blocks. The script checks finite losses/gradients before stepping, identical final trainable parameter digests/active gradient sets and matching optimizer/scheduler counts across ranks, and reports actual max-rank update latency and global actions/s. Retain complete outer logs for startup and timeout failures as well as per-rank logs. Compare `--batch-actions 1` separately on the same allocation if a distributed speedup is to be claimed.

```bash
# From this worktree, after the allocation has been obtained manually:
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
BATCH2_PY=/root/miniconda/envs/PointerCAD/bin/python
BATCH2_SELECTION=/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/data/selection.json
BATCH2_SMOKE=/mnt/afs/L202500475/experiments/bplus-v06-batch2-MANUAL-UNIQUE-smoke
mkdir -p "${BATCH2_SMOKE}-logs"
set -o pipefail
timeout --signal=TERM --kill-after=30s 600s "$BATCH2_PY" -m torch.distributed.run \
  --standalone --nproc_per_node=2 \
  scripts/benchmark_pointer_v06_batch2_ddp.py \
  --selection "$BATCH2_SELECTION" \
  --workload docs/audits/2026-10-26-bplus-v06-ddp-batch2/workload-smoke.json \
  --output "$BATCH2_SMOKE" --global-actions-per-update 8 \
  --batch-actions 2 --batch-max-padded-tokens 2304 --batch-max-native-entities 1024 \
  --warmup 1 --iterations 2 2>&1 | tee "${BATCH2_SMOKE}-logs/invocation.log"
```

After the essential GPU smoke passes and a future run is approved, the exact two-rank configuration is below. This is a launch recipe, **not executed in this task**. Replace the future output with a new unique path; never point it at an existing experiment. The certified selection is read-only.

```bash
BATCH2_FUTURE_OUTPUT=/mnt/afs/L202500475/experiments/FUTURE-UNIQUE-bplus-v06-batch2
mkdir -p "${BATCH2_FUTURE_OUTPUT}/logs"
set -o pipefail
/root/miniconda/envs/PointerCAD/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 \
  --log-dir "${BATCH2_FUTURE_OUTPUT}/logs/ranks" --redirects 3 --tee 3 \
  scripts/train_pointer_v06_ddp.py \
  --selection /mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/data/selection.json \
  --output "$BATCH2_FUTURE_OUTPUT" \
  --require-full-selection --epochs 2 --global-actions-per-update 8 \
  --checkpoint-every 50 --eval-every 800 --lr 1e-4 \
  --training-metrics loss --batch-actions 2 \
  --batch-max-padded-tokens 2304 --batch-max-native-entities 1024 \
  2>&1 | tee "${BATCH2_FUTURE_OUTPUT}/logs/initial-invocation.log"
```

At two ranks, global eight means four actions/rank/update, usually two Batch2 forwards; fallbacks increase forward count without changing the effective batch or schedule. At more ranks, choose global action batch and LR schedule explicitly; DDP communication, unused-head traversal, stragglers, CPU/AFS capacity and padding remain unmeasured scaling costs. Neither MIG throughput nor the CPU test proves full-H100 memory safety or distributed speedup. Existing `config/pointer_v06_ddp_acp.sh` has no pass-through for the new flags; use direct torchrun for the configuration above. No allocation, multi-GPU test or future training run was started in this task.

Safe integration: review this commit on top of the prerequisite performance commit, use a new future-run worktree/output, and retain sequential execution as the default until distributed and representative memory checks pass. Do not apply it to, resume or alter the frozen Train8K experiment.

Changed code: `scripts/pointer_v05_ddp.py`, `scripts/pointer_v06_batching.py`, `scripts/train_pointer_v06_ddp.py`, `scripts/benchmark_pointer_v06_batch2_ddp.py`, `tests/test_pointer_v06_performance.py` and `tests/test_pointer_v06_batch2_ddp.py`. This report, three workload JSONs, `gradient-checks.json` and `measurements.json` hold the small portable evidence; raw logs and tensors remain outside git. The final handoff records the commit hash and clean worktree status. The frozen worktree was checked read-only: HEAD remains `e530335b1d38f8798ae27d591ee850d6fda78976`, with no changes.

**READY FOR DDP SMOKE**
