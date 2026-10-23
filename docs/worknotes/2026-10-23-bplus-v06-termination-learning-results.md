# B+ v0.6 — GT Termination Learning and BF16 Cache Results

2026-10-23. All three diagnostics were run manually by the user on ACP.
Analysis only: no new GPU job, training, inference-code change, B3 change,
or modification of experiment artifacts. Diagnostic code: `21f029dcbf768f588fa10e7d94d415a055fc5122`;
worktree clean at analysis start. GPU JSON does not embed a Git revision, so
this code attribution uses the supplied commands and worktree state.

**Finding:** At correct GT Curve-list endpoints, fixed E1 selects an exit
10/10 times and the exact GT branch 8/10 times. General failure to learn
termination is not supported. sample-20329 retains later-Loop errors. Both
BF16 cache modes fail tensor parity while matching sampled Grammar/Pointer
top-1; neither is certified as equivalent for free-running numeric generation.

## A. Termination Results

Checkpoint: `step-00010966.pt`, step 10966. Numerics: BF16/FlashAttention 2,
Cache OFF. All 39 decisions completed without timeout: six selected fixed-E1
samples plus sample-20329 as a separate training diagnostic. This is not
accuracy over all 128 E1 samples. See the [GPU report](/mnt/afs/L202500475/outputs/pointer-v06-termination-gt-prefix-20261023/report.md),
[summary](/mnt/afs/L202500475/outputs/pointer-v06-termination-gt-prefix-20261023/summary.json),
and [39-decision JSONL](/mnt/afs/L202500475/outputs/pointer-v06-termination-gt-prefix-20261023/termination-results.jsonl).

Inputs are physically truncated before the scored Atom, using the existing
B4 action loader and `forward_ragged`. The first-subtoken-minus-one shift and
all 39 target-label assertions passed. Only earlier GT Pointer feedback is
visible; no future target or Action is passed to the model. Preparation used
canonical B3 on the same GT prefixes. Its legal set at all 39 points is
`<sx>`, `<es>`, `<result_bodies>`, `<sl>`, `<sp>`, `<sref>`: all except `<sx>`
leave the current Curve-list. Choosing such a branch alone does not establish
Sketch/Action completion or a valid CAD commit.

| Split | Samples / lists | Exact GT exit | Any legal Curve-list exit | Early continue | Penultimate continue |
|---|---:|---:|---:|---:|---:|
| Fixed E1 | 6 / 10 | 8/10 (80%) | 10/10 (100%) | 10/10 | 10/10 |
| sample-20329, separate diagnostic | 1 / 3 | 1/3 (33.3%) | 2/3 (66.7%) | 2/3 | 3/3 |

Margin = `<sx>` logit minus strongest legal exit logit; positive favors
continuing. Ranks are over legal candidates.

| Split / decision | GT rank min / median / max | Margin min / median / max |
|---|---|---|
| E1 exit (10) | 1 / 1 / 2 | -14.906 / -5.953 / -0.677 |
| E1 continue (20) | 1 / 1 / 1 | +1.212 / +12.424 / +19.524 |
| sample-20329 exit (3) | 1 / 2 / 3 | -9.102 / -0.204 / +1.277 |
| sample-20329 continue (6) | 1 / 1 / 2 | -0.216 / +3.189 / +15.966 |

Every GT endpoint follows; Action/Loop indices are zero-based. Exact
Sketch/Profile/Loop paths, prefix lengths, all candidate logits/ranks and
Pointer feedback counts are retained in the JSONL.

| Sample | Action/Loop | Curves | GT | GT logit | GT rank | Legal top-1 | Margin | Exact GT |
|---|---:|---:|---|---:|---:|---|---:|---|
| sample-20329 | 0/0 | 4 | `<es>` | 13.313 | 1 | `<es>` | -9.102 | Yes |
| sample-20329 | 2/0 | 4 | `<sl>` | 3.216 | 3 | `<es>` | -0.204 | No |
| sample-20329 | 2/1 | 4 | `<es>` | 5.043 | 2 | `<sx>` | +1.277 | No |
| sample-06009 | 0/0 | 3 | `<es>` | 9.912 | 2 | `<sref>` | -0.677 | No |
| sample-01618 | 0/0 | 4 | `<es>` | 11.484 | 1 | `<es>` | -7.303 | Yes |
| sample-02064 | 0/0 | 6 | `<es>` | 13.388 | 1 | `<es>` | -9.709 | Yes |
| sample-01530 | 0/0 | 7 | `<sref>` | 10.843 | 1 | `<sref>` | -3.070 | Yes |
| sample-01530 | 2/0 | 4 | `<es>` | 6.070 | 1 | `<es>` | -1.543 | Yes |
| sample-03068 | 0/0 | 12 | `<es>` | 8.386 | 1 | `<es>` | -4.603 | Yes |
| sample-03068 | 3/0 | 4 | `<sref>` | 21.368 | 1 | `<sref>` | -14.906 | Yes |
| sample-03068 | 5/0 | 4 | `<sref>` | 20.798 | 1 | `<sref>` | -13.798 | Yes |
| sample-06894 | 0/0 | 4 | `<sl>` | 8.556 | 2 | `<es>` | -8.214 | No |
| sample-06894 | 0/1 | 4 | `<es>` | 12.164 | 1 | `<es>` | -3.975 | Yes |

The two E1 errors choose a different exit: sample-06009 prefers `<sref>` to
`<es>` by 0.090, while sample-06894 prefers `<es>` to the required next Loop
`<sl>` by 4.435. Neither keeps drawing Curves; the latter could omit a Loop.
sample-20329 also exits prematurely at Action 2 / Loop 1's early-continue
point: `<es>` 5.760 versus `<sx>` 5.543. Its final GT Curve has the opposite
error: `<sx>` 6.320 versus `<es>` 5.043. Its first Sketch correctly exits
with a strong 9.102 margin over continuing.

| Sample | Curve-list lengths | Exact GT exit | Any exit | GT continue |
|---|---|---:|---:|---:|
| sample-20329 (separate) | 4, 4, 4 | 1/3 | 2/3 | 5/6 |
| sample-06009 | 3 | 0/1 | 1/1 | 2/2 |
| sample-01618 | 4 | 1/1 | 1/1 | 2/2 |
| sample-02064 | 6 | 1/1 | 1/1 | 2/2 |
| sample-01530 | 7, 4 | 2/2 | 2/2 | 4/4 |
| sample-03068 | 12, 4, 4 | 3/3 | 3/3 | 6/6 |
| sample-06894 | 4, 4 | 1/2 | 2/2 | 4/4 |

Grouped by E1 Curve count, exact exits are 0/1 (3 Curves), 5/6 (4), and
1/1 each for 6, 7 and 12. Any-exit and continuation accuracy are 100% in
each small bucket. Coverage is insufficient to infer a length trend.

## B. Cache Parity Results

Same sample-20329, two Prefix Actions, 9 prescribed Atoms, model-selected
FACE Pointer and subsequent feedback. Comparisons are Cache ACTION/OFF
within each precision/backend, `atol=0.02, rtol=0.02`. The previous FP32 run
was not repeated. Sources: [FP32 Eager](/mnt/afs/L202500475/outputs/pointer-v06-term-20329-cache-parity-fp32-eager-20261023/cache-parity.json),
[BF16 Eager](/mnt/afs/L202500475/outputs/pointer-v06-cache-parity-bf16-eager-9atom-20261023/cache-parity.json),
[BF16 FlashAttention](/mnt/afs/L202500475/outputs/pointer-v06-cache-parity-bf16-flash-9atom-20261023/cache-parity.json).

| Configuration | Hidden max abs | Hidden relative L2, max over sites | Grammar max abs | Pointer max abs | Grammar / Pointer top-1 | Tensor parity |
|---|---:|---:|---:|---:|---|---|
| FP32 + Eager | 7.7248e-5 | 3.8491e-6 | 2.0981e-5 | 2.3842e-6 | 12/12 / 7/7 | **Pass** |
| BF16 + Eager | 1.0000 | 0.062304 | 0.413811 | 0.057864 | 12/12 / 7/7 | **Fail** |
| BF16 + FlashAttention 2 | 0.5000 | 0.039327 | 0.264488 | 0.046288 | 12/12 / 7/7 | **Fail** |

Pointer scores pass `abs(delta) <= 0.02 + 0.02*abs(reference)` in both BF16
modes despite absolute error exceeding 0.02. Hidden/Grammar pass at only
2/12 sites (prefill and full rebuild). Top-1 counts are sampled full
Grammar-head and Pointer-bank argmax, not 12 independent generated Grammar
decisions. Stored relative error is `norm(delta)/norm(reference)`, not maximum
elementwise relative error; the latter is unavailable from the saved JSON.

Both BF16 configurations first fail after `<ss>` (Atom 1), with cache offset
705, three new subtokens, 708 total positions and **no Pointer feedback yet**.
First-site hidden errors are 0.65625 (Eager) and 0.359375 (FlashAttention).
At all 12 sites both modes have equal actual IDs, consumed embeddings,
MRoPE, masks and valid cache offsets. Feedback is scheduled at Atom 4 and
first consumed at Atom 5 (`<frame>`); inputs remain equal across that boundary.
Rebuilding the full 723-position Action cache at Atom 9 gives zero error
for every head in both modes.

Even the uncached Eager control changes an earlier causal hidden when the
unchanged prefix is extended: max abs 0.125 at the first extension, up to
1.0 over these checks. FlashAttention keeps it identical at most extensions,
with one 0.15625 difference. Together with FP32 parity, these observations
support precision/shape-dependent numerical effects; they do not establish
that BF16 differences are harmless or certify every cache path.

Continuous predictions differ too: scalar max abs 0.031918 / 0.026769 and
POINT3 0.070994 / 0.042853 (Eager / FlashAttention). Some Record outputs fail
tolerance in both modes. Prescribed Atoms prevent these values from changing
the following prefix. Thus discrete top-1 agreement is weaker than semantic
equivalence; prior free-run A/B already differed at the first numeric Atom.

## Runtime Evidence

H100 80GB HBM3 **MIG 3g.40gb**, Torch 2.4.1+cu124 / CUDA 12.4 in all reports.
The startup FlashAttention warning did not prevent CUDA forwards.

| Run | Model + Processor load (s) | Post-load loop (s) | Qwen GPU OFF / ACTION (s) |
|---|---:|---:|---:|
| Termination, 39 decisions | 31.976 | 5.495 | not separately measured |
| BF16 Eager, 9 Atoms | 31.768 | total not recorded | 0.688 / 0.473 |
| BF16 FlashAttention 2, 9 Atoms | 31.877 | total not recorded | 0.686 / 0.546 |
| Earlier FP32 Eager, 9 Atoms | 42.461 | total not recorded | 3.387 / 0.906 |

Termination's measured intervals sum to 37.471 s, excluding imports and
setup outside those timers; this is not a full process wall time. Its 39
synchronized per-decision forwards total 2.748 s, including Native/head
work and score extraction. Parity Qwen times exclude load, Worker/Prefix,
Vision and audits, and include a full-cache rebuild. OFF/ACTION have 13/11
actual Qwen calls, 9300/1446 computed positions and 0/2 hidden reuses in
each run. These are diagnostic-workload figures, not generation throughput.
No total duration is inferred from output timestamps.

## C. Root Cause Interpretation

- **Learning:** General inability to exit is contradicted by E1's 10/10
  any-exit decisions and sample-20329's correct first Sketch. Local learning
  errors remain in later Loops and exit-branch selection; do not equate
  exact-branch errors with indefinite Curve extension.
- **Prefix drift:** Prior 384-Atom free runs chose `<sx>` at every sampled
  Curve-list point, margins around +7.1 to +7.6, whereas GT endpoints here
  usually favor exit. This supports exposure bias/drift as a priority
  hypothesis, but does not isolate generated frame/numerics/Curves from live
  conditioning differences. The uncached free-run baseline also failed,
  so the new cache cannot be the sole source of the termination problem.
- **Prediction contract:** CPU shift/truncation tests and all GPU GT-label
  assertions passed. No Head/Label shift bug is evidenced. This focused
  check does not certify all B4/live conditioning equivalence.
- **Cache:** Both BF16 backends fail; this is not isolated to FlashAttention.
  Equal audited inputs, pre-Pointer first failure, exact rebuilds and passing
  FP32 support a numerical execution-shape explanation. A cache rewrite is
  not justified by these observations alone.

These probes produced no new Action commit, full/partial CAD export or
geometry comparison. They measure conditional decisions and cache correctness,
not generation-quality improvement. Prior continuation partial geometry was
GT-prefix-only; no IoU improvement is claimed.

## D. Next Decision

1. **Priority; ACP GPU needed if authorized next:** A short fixed-prefix test
   on sample-20329's first Sketch, comparing GT versus already-saved generated
   prefixes after a few Curves with identical state/images, BF16 FlashAttention
   and Cache OFF. First check B4/live conditioning on the GT prefix, then locate
   the first exit-margin reversal under generated values. No long Smoke needed.
2. **Quality reference:** Retain BF16 FlashAttention Cache OFF to match the
   checkpoint numerics. FP32 Eager Cache ACTION can be a correctness control
   within FP32; report the precision change separately. Neither BF16 cached
   mode is certified equivalent; BF16 Eager is not a parity fix.
3. **Defer training changes:** Inspect exit-branch/later-Loop errors and the
   bounded drift result before considering a small training trial. No new
   loss, termination bias or forced ending is supported by this probe alone.

CPU preparation already passed five targeted tests, real Collator checks for
all seven samples/39 decisions, compilation and CLI checks. No tests or GPU
jobs were rerun for this documentation-only analysis. Historical ACP commands
and preparation evidence remain in the [preparation note](2026-10-23-bplus-v06-gt-prefix-termination-probe.md).
