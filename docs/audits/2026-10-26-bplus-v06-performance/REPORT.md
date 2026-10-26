# B+ v0.6 throughput: bounded CCI measurements, 2026-10-26

Two actions per Qwen forward improved this fixed workload from **0.742–0.802 to 1.552 actions/s (1.94–2.09×)**. Reusing certified pointer banks within an action is a smaller, locally integrable improvement. Qwen batching is implemented and tested as an experimental helper, **not integrated into the DDP trainer**. No inference default was changed: the existing optional KV cache failed the bounded BF16 parity check.

## Scope and measurement limits

- Original frozen worktree: `/mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022`, base `e530335b1d38f8798ae27d591ee850d6fda78976`. No Train8K code, configuration, checkpoint, output, process or allocation was modified.
- Development worktree: `/mnt/afs/L202500475/Pointer-CAD-bplus-v06-perf-20261026`, branch `perf/bplus-v06-20261026`.
- CCI exposes **H100 MIG 3g.40gb: 60 SMs, 42,412,802,048 bytes**, rather than a full H100 80 GB. These are single-device measurements, with **no DDP communication**. They cannot establish full-H100 latency or distributed speedup.
- The shared CPU cgroup has four cores (`cpu.max=400000 100000`). Unrelated preparation/CAD workers competed for them. Wall time exceeded active process CPU time substantially; these jobs were left alone. A second baseline brackets the optimization runs. Exact isolated speedup remains uncertain.
- Production model builder/settings: Qwen2.5-VL-3B, BF16, FA2, LoRA, activation checkpointing, Native V2, Owner context and unchanged certified Grammar/Pointer/Scalar/Record losses. Training benchmarks initialize from the base model with the production builder, not a resumed Train8K checkpoint. Four actions/update, loss sum divided by four, AdamW and clipping. No full training or E1 evaluation.
- Two warmup updates and four measured updates per final variant. Same action IDs/order/seed; production dropout enabled for throughput. Startup, model loading, profiler capture and gradient serialization are excluded. Only three selected records were loaded; description inventoried the first four records (57 actions).
- Existing adjacent-record frozen visual cache is retained. No trainable prefix activations are detached or shared. Warm timings are not a cold-AFS benchmark.

Full invocation logs, raw results, traces and gradient tensors are retained at `/mnt/afs/L202500475/experiments/bplus-v06-perf-20261026`. Small portable evidence is in [measurements.json](measurements.json), [workload.json](workload.json) and [gradient-checks.json](gradient-checks.json). The old `baseline` aggregate includes gradient-save overhead; use `final-baseline` and `final-baseline-bracket` instead.

## Fixed certified workload

All identities are `zero2cad100k-train / sample / 000 / v000`. These cover short, Sketch, multi-pointer/Owner and more complex execution-local states; they do not represent the population's longest Sketch or 61.4 GB historical memory tail.

| Sample / action | Qwen positions | Conditioning positions | Pointer slots | Native faces / edges / loose edges |
|---|---:|---:|---:|---:|
| sample-20329 / 1 | 763 | 705 | 1 | 0 / 0 / 0 |
| sample-20329 / 2 | 1099 | 705 | 1 | 6 / 12 / 0 |
| sample-07256 / 2 | 748 | 705 | 4 | 6 / 12 / 0 |
| sample-09461 / 28 | 791 | 705 | 12 | 232 / 546 / 24 |

Baseline action elapsed means were 0.879 / 0.646 / 1.030 / 2.776 s respectively, including changed-record preparation; the second action reuses the first action's visual features. Comparisons use whole synchronized updates because phase/action host timings can overlap GPU work.

## Current bottleneck breakdown

Baseline mean update: **5.391 s**. Times below are inclusive host elapsed and active process CPU seconds per four-action update. CUDA event spans track these wall spans closely because they also include stream starvation/CPU launch gaps; they are **not pure GPU execution times**. Nested rows overlap and must not be added.

| Component | Measured time/share | Evidence | Optimization opportunity |
|---|---|---|---|
| CPU preparation | collate 0.469 s (8.7%), state 0.192 s (3.6%); active CPU 0.278 / 0.074 s | Real images and certified snapshots; warm caches | Preparation is measurable but waiting is confounded by CPU contention; no asynchronous loader introduced |
| Visual encoding | 0.266 s (4.9%); CPU 0.172 s | Three encodes/update, existing adjacent-record cache | Cache already present; no reimplementation |
| Native B-Rep | 0.210 s (3.9%); CPU 0.130 s | `_native_maps`, inclusive of checkpoint recomputation in backward | Preserve action-local BN; not the main measured expense |
| Qwen forward | 1.008 s (18.7%); CPU 0.618 s | Four `_backbone_forward` calls | Two Qwen calls after batching: 0.342 s, CPU 0.257 s |
| Loss/Pointer heads | bank construction 0.527 s (9.8%), loss 0.013 s; CPU 0.347 / 0.006 s | 18 repeated `candidate_view` calls; grammar/numeric module calls about 0.002 s combined | Reuse attached per-type banks within one certified action: four bank constructions, 0.048 s in batch2 run |
| Backward | 2.468 s (45.8%); CPU 1.547 s | Inclusive of Native/checkpoint recomputation | Batched backward: 1.034 s, CPU 0.764 s; fewer launches/autograd traversals |
| Optimizer/sync | clip 0.018 s, optimizer 0.008 s; final device wait generally <0.1 ms | Synchronized update boundaries; production-style per-action finite/loss reads retained in baseline | Diagnostic reads can be consolidated; optimizer itself is small |

`_prepare_embeddings` adds 0.119 s (nested in action loss), including state/Owner context preparation. Pointer ranking is nested in the model path and was not independently isolated by the ModuleDict timing hooks. The table does not assign all unaccounted time to GPU or I/O.

A single targeted `torch.profiler` capture (`reuse-banks`) found **77,356 kernels**, summed/union kernel execution about **0.727 s over a 3.414 s device timeline (21.3% kernel busy)**, roughly 64K runtime kernel launches plus 8.6K driver launches, and many tiny matrix operations. This supports a host-launch/autograd bottleneck and stream starvation. It is not SM utilization, and profiler overhead is excluded from throughput. Annotated CUDA ranges inflate the table's apparent CUDA total; actual kernel events were used. Its 1,739 `cudaStreamSynchronize` calls totaled 40.8 ms, so scalar reads alone do not explain seconds of runtime.

CPU preparation's active work is material, but warm collate/state measurements and CPU throttling do not establish an AFS bottleneck. No asynchronous loader or offloading was added. The candidate loss contains `valid.any()`, `positive.any()`, positive counts and other host reads; the entire measured loss CPU cost is only about 6 ms/update. A broader loss rewrite is not justified.

## Implemented comparisons

All memory is GiB, allocated / reserved, after warmup; all rows retain four actions/update. Speedups compare with the before/after baseline bracket, not a multi-GPU run.

| Variant | Actions/s | Mean update s | Speedup over baseline bracket | Peak GiB | Decision |
|---|---:|---:|---:|---:|---|
| Baseline, legacy banks | 0.742 | 5.391 | 1.00× | 8.253 / 8.926 | Reference |
| Baseline repeated after experiments | 0.802 | 4.987 | 1.00× | 8.253 / 8.926 | Measures environment variability |
| Action-local bank reuse | 0.825 | 4.849 | 1.03–1.11× | 8.253 / 8.926 | Suitable for future production integration |
| Bank reuse + deferred host reads | 0.993 | 4.030 | 1.24–1.34× | 8.253 / 8.926 | Harness experiment only; DDP failure handling not changed |
| Bank reuse + Qwen batch2 | **1.552** | **2.577** | **1.94–2.09×** | **8.282 / 9.273** | Working experimental helper; DDP integration still required |
| Bank reuse + Qwen batch4 | 1.390 | 2.878 | 1.73–1.87× | 8.877 / 9.602 | Stop here: slower than batch2; not recommended |

An earlier light-contention bank-only pair measured 1.173 → 1.657 actions/s (1.41×), with exact initial losses. The final bracket gives a more conservative production claim. Deferred reads' apparent benefit is also confounded by CPU contention; it is not credited as an independently established speedup. Batching2 above retains immediate loss reads, so it does not depend on that experiment.

**Bank reuse:** `forward_ragged()` reuses a candidate bank only within one action, for the same PointerType, with a certified snapshot and no decoder substate. It retains the attached trainable graph; all feedback and scoring gradients accumulate into it. No cross-action cache, candidate reordering or target remapping occurs. The original implementation can be selected with `model.reuse_action_banks=False`.

**Qwen batching:** `training_action_losses_v06()` prepares independent action inputs and right-padding, calls `forward_ragged(batch_backbone=True)`, then applies the existing per-action loss. Native UV-Net, BN batches, state, Owner embeddings and banks remain per action; only Qwen is combined. MRoPE remains per row, and pointer feedback retains the original post-span boundaries. Caller normalization remains total actions/update, rather than number of forwards. Batch2 executes 3,780 padded positions versus 3,401 actual positions (11% padding); batch4 executes 4,396 (29%). No OOM occurred on these cases, but this does not establish worst-case 80 GB safety.

**Diagnostics:** the harness can retain detached scalar losses on GPU and read them together before clipping/stepping. Nonfinite loss detection and `clip_grad_norm_(error_if_nonfinite=True)` remain before the optimizer update. This has not been transplanted into the production DDP loop: rank-coordinated failure handling must be preserved there.

## Correctness checks

- Two focused FP32 tests use actual small certified states, different sequence lengths, root and multi-EDGE/Owner actions, and Native BN in training mode. Both bank reuse and batching pass loss tolerances `atol=rtol=1e-5`, gradient `atol=2e-5, rtol=2e-4`, equal active gradient keys and **exact BN buffers**. Stochastic layers are disabled for equivalence checks.
- Full Qwen/BF16 bank reuse: initial four losses exactly equal (10.4031, 15.7835, 21.2058, 27.1075); clipped gradient relative L2 difference **0.154%**; equal active gradient keys and exact non-base buffers. Small parameter groups reach 2.18% relative L2; report does not claim bitwise gradient equality.
- Full Qwen/BF16 batch2, dropout disabled only for comparison: three losses equal; second 15.78354 → 15.82080 (0.236%). Overall clipped gradient relative L2 **0.275%**, LoRA 1.10%, Native 0.99%, heads ≤0.19%; small context/registry groups reach **6.73%**. Active gradient keys and Native buffers match exactly. FP32 checks support unchanged objective semantics, but the BF16 differences warrant retaining experimental status rather than claiming exact trajectory equivalence.
- Deferred reads versus immediate reads, with bank reuse in both: initial losses exactly equal, active gradient keys and buffers equal, overall clipped gradient relative L2 difference **0.157%**. This bounded check supports the local diagnostic change; it does not establish distributed failure behavior.
- Batch4 was rejected on throughput; no separate gradient-equivalence claim is made for it. Changing batch shape also changes dropout RNG consumption during ordinary training.
- Thirteen focused CPU tests passed: two new performance tests, four ragged/teacher-forced tests, and seven consumer/numeric serialization tests. No full evaluation or distributed trial was run.

## Repeated conditioning and DDP inspection

Conditioning accounts for 2,820/3,401 (83%) token IDs here. State/Owner embeddings differ across actions, and the language backbone has trainable LoRA. Equal prefix IDs do not permit detached trainable-prefix reuse. Qwen batching already addresses the measured launch overhead without introducing shared-prefix gradient machinery.

The existing trainer uses `find_unused_parameters=True`, `broadcast_buffers=False`, `no_sync()` except the last microstep, idle/partial-rank anchors, and normalization `world_size / len(global_block)`. Heads are dynamic, so unused-parameter handling remains necessary unless demonstrated otherwise. Train8K already uses loss-only metrics; no improvement is attributed to newly disabling those metrics. The per-action finite and loss reads, per-update Owner `count_nonzero`, collective metrics and rank timing were inspected; none was blindly removed.

No observed DDP issue requires a GPU allocation now. Bank reuse can use the current wrapper unchanged. **Batched training must enter through the DDP wrapper's forward** before future production use, preserve anchors/no_sync/global-action normalization, and receive a short finite-gradient/partial-block test. Calling the unwrapped batched helper directly under DDP is not an integration recipe. A two-GPU command is deliberately not supplied for the unchanged full trainer, which can evaluate/save artifacts beyond this task; a bounded smoke command should accompany that future wrapper change. No multi-GPU job was launched.

## Inference: bounded diagnostic, existing cache paths

Checkpoint: Train2K `step-00010966.pt`, recorded in evidence. Sample-20329 starts from an existing two-action prefix. A prescribed 12-atom parity check uses real model pointer choices; two separate greedy requests are capped at one action / 64 atoms / 120 s. No future GT supervision is used.

| Measurement | Uncached / reference grammar | Action KV / cached grammar |
|---|---:|---:|
| Request elapsed, including worker startup | 5.833 s | 5.669 s |
| Warm visual encoding | 0.057 s | 0.061 s |
| Qwen calls / submitted positions | 29 / 31,899 | 29 / 1,352 |
| Qwen aggregate stream span | 1.647 s | 1.783 s |
| Mean stream span per model call | 56.8 ms | 61.5 ms |
| Grammar advance, worker internal | 0.547 s | 0.101 s |
| Grammar advance, parent | 0.556 s | 0.110 s |
| Worker startup / prefix initialization | 1.853 / 0.305 s | 1.936 / 0.315 s |
| Live snapshot load / Native encoding | 0.004 / 0.018 s | 0.004 / 0.020 s |
| Numeric prediction + feedback, inclusive host | 0.961 s | 0.948 s |
| Atom serialization host | 0.024 s | 0.025 s |

These are call/stream spans, not pure kernel time or amortized per-Qwen-subtoken latency. Initial prefill is included in aggregate Qwen timing and was not separately isolated. Numeric feedback appends multiple subtokens; requests generated 665 versus 650 subtokens, so they are not output-controlled latency or quality comparisons. Both hit the atom cap and committed **zero** new actions. New-action CAD execution/state-refresh latency is therefore **unmeasured**, not zero; prefix initialization executed existing CAD actions. Worker advance IPC/parent residual was about 9 ms across 64 advances. Cold checkpoint/model/processor loading was 30.69 s, outside these request times.

The prescribed prefix isolates cache parity: all input IDs, consumed embeddings, masks, MRoPE positions and cache offsets match; grammar top1 and pointer score/top1 checks agree. Hidden, grammar, record and text outputs nevertheless fail `atol=rtol=0.02`, first at `after_<ss>` before pointer feedback. The earlier capture recorded hidden max abs difference 0.5, relative L2 3.93%. This is a material numerical limitation. The final prescribed capture used 16 uncached calls / 11,486 positions / 0.842 s versus 14 cached calls / 1,456 positions / 0.678 s, including prefill/rebuild; it does not justify enabling the cache.

Prescribed-prefix candidate-bank construction totaled 0.514 ms host / 0.468 ms stream span; pointer scoring 6.175 / 5.775 ms across its checks. Free requests selected SELF_FRAME and contained no typed-pointer decisions, so no free-generation pointer-ranking latency is claimed.

The optional action KV and incremental grammar paths already exist; no duplicate implementation was added. Static inspection found action-commit/state-refresh invalidation, separately tracked physical cache positions/MRoPE, and feedback-boundary handling. Those checks do not resolve the measured output mismatch. Keep `--qwen-cache off` by default, preserve non-INTEGER `repr(float)` serialization, and investigate numerics separately. The existing grammar cache reduced worker parsing substantially in this case, but total request latency was dominated by other work and startup. No quality improvement is claimed.

## Conditional scaling projections

Assume two epochs, 21.75 actions/record: total actions = samples × 43.5. Using measured batch2 rate `r=1.55216373 actions/s/device`, conditional days are `samples × 43.5 / (r × GPUs × efficiency × 86400)`.

**The table assumes each full H100 achieves the measured MIG rate. It is a planning scenario, not a measured full-H100 forecast or a guaranteed lower/upper bound.** Dataset lengths, CPU availability and memory tails may change that rate. Assumed aggregate efficiency is 90% at two GPUs and 70% at sixteen, relative to replicated single-device throughput; neither has been measured.

| Samples, two epochs | 2× H100 scenario (90%) | 16× H100 scenario (70%) | Ideal replication, 2 / 16 GPUs |
|---|---:|---:|---:|
| 100K | 18.02 days | 2.90 days | 16.22 / 2.03 days |
| 500K | 90.10 days | 14.48 days | 81.09 / 10.14 days |

These exclude evaluation, checkpointing, startup and failures. A reliable full-H100 forecast needs a short representative benchmark on that device and a future DDP integration check; the observed 1.94–2.09× MIG gain must not simply be asserted on the historical 150–165-day run.

With four actions/rank, global batch is 8 / 32 / 64 at 2 / 8 / 16 GPUs. Batch2 means two forward/backward microsteps per rank, with the first unsynchronized under DDP. Holding global batch eight at sixteen GPUs creates idle ranks and poor amortization; increasing it changes update count and LR schedule in action/epoch terms. Dynamic unused heads and communication, CPU/image/snapshot throughput, unequal action lengths and rank stragglers all limit scaling. Preserve record locality for the frozen vision cache. These selected actions peak near 8.3 GiB, but the historical 61.4 GB tail makes full-workload batching safety unknown; retain sequential fallback for future integration.

## Reproduction and handoff

Run from the isolated worktree, on CCI with the same device access. Use a **new** AFS output path each time; scripts retain complete stdout/stderr there and refuse an existing output directory.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PERF_PY=/root/miniconda/envs/PointerCAD/bin/python
PERF_SELECTION=/mnt/afs/L202500475/experiments/pointer-v06-b4-train8k-20261025/data/selection.json
PERF_WORKLOAD=docs/audits/2026-10-26-bplus-v06-performance/workload.json

# Reference; repeat after the comparison to bracket host contention.
$PERF_PY scripts/profile_pointer_v06.py --selection "$PERF_SELECTION" \
  --workload "$PERF_WORKLOAD" --output /mnt/afs/L202500475/experiments/UNIQUE-perf-baseline \
  --warmup 2 --iterations 4 --legacy-banks

# Reuse only: omit --legacy-banks. Batch2: use the following.
$PERF_PY scripts/profile_pointer_v06.py --selection "$PERF_SELECTION" \
  --workload "$PERF_WORKLOAD" --output /mnt/afs/L202500475/experiments/UNIQUE-perf-batch2 \
  --warmup 2 --iterations 4 --batch-actions 2

# Optional targeted capture: --profile excludes the final update from throughput.
# Deferred-read experiment: --defer-reads. Batch4: --batch-actions 4.
# Initial loss/gradient snapshots: --warmup 0 --iterations 2 --check UNIQUE.pt.
# For batch equivalence add --disable-dropout to BOTH sequential and batched runs.

$PERF_PY scripts/profile_pointer_v06_inference.py \
  --output /mnt/afs/L202500475/experiments/UNIQUE-perf-inference

CUDA_VISIBLE_DEVICES='' $PERF_PY -m pytest -q tests/test_pointer_v06_performance.py
CUDA_VISIBLE_DEVICES='' $PERF_PY -m pytest -q tests/test_stage2a.py -k 'ragged or teacher_forced'
CUDA_VISIBLE_DEVICES='' $PERF_PY -m pytest -q \
  tests/test_pointer_v06_consumer.py tests/test_pointer_v06_numeric_serialization.py
```

To compare two `--check` snapshots (use a matching dropout setting), run:

```bash
$PERF_PY - /path/to/reference.pt /path/to/variant.pt <<'PY'
import sys, torch
a, b = [torch.load(p, map_location='cpu', weights_only=True) for p in sys.argv[1:]]
assert a['grads'].keys() == b['grads'].keys()
den = sum(float(v.double().square().sum()) for v in a['grads'].values())
num = sum(float((v.double()-b['grads'][k].double()).square().sum()) for k,v in a['grads'].items())
print('losses', a['losses'], b['losses'], 'gradient relative L2', (num/den)**.5)
print('buffers equal', a['buffers'].keys() == b['buffers'].keys() and
      all(torch.equal(v, b['buffers'][k]) for k,v in a['buffers'].items()))
PY
```

Changed code: `models/crs_pointercad/model.py` (bank reuse and optional Qwen batching), `models/crs_pointercad/training_v05.py` (experimental batched loss adapter), the two bounded profiling scripts and focused performance tests. This report and three small JSON files hold the portable evidence. Large traces/tensor snapshots remain outside git.

Integrate bank reuse into a **future** worktree/run first. Keep the batching helper opt-in until DDP wrapper integration and long-action memory checks are complete. Keep current inference defaults. Do not cherry-pick into or resume the frozen Train8K experiment. The final handoff message records the resulting commit and worktree status.
