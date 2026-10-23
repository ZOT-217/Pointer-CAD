# B+ v0.6 GT-Prefix Termination and BF16 Cache Parity

Status: **CPU preparation and user-started GPU diagnostics complete.**
Measured results and interpretation: [termination learning results](2026-10-23-bplus-v06-termination-learning-results.md).
No training, B3 changes, checkpoint edits, or long free-generation Smoke occurred in this preparation.

## Scope and Causal Contract

The P0 probe reuses the B4 v0.6 selection/overlay loader, `Stage2QwenCollator`,
`action_inputs_v05`, certified Native `state_for`, and `forward_ragged`. At each
point it slices the actual model input to the subtoken immediately before the
GT Grammar Atom. The B4 shift assertion is `model_position == span.start - 1`.
Only GT Pointer feedback whose post-marker boundary has already reached that
truncated prefix is passed. The current Native state is the correct GT state
before the Action. Future GT Atoms, future Actions and target labels are host
metadata only and are not passed into a forward. The probe uses checkpoint
BF16/FlashAttention and Cache OFF, matching the B4 teacher-forced numerics.

Canonical B3 `CausalGrammarV03` supplies legal candidates on each exact GT
prefix. It uses only preceding GT Pointer bindings. The expected Curve-list
exit is read from the B3 v0.6 overlay rather than assumed to be `<es>`.

## Selected Cases

Manifest: `benchmarks/pointer_v06_termination_learning_20261023/manifest.json`.
The selection reads only the existing 128 fixed E1 overlays and the single
training overlay for `sample-20329`. There are 39 decision points: three per
eligible Curve-list, including early continuation, penultimate continuation,
and the GT exit after the last Curve. All selected Curve-lists have >=3 Curves.

| Split | Sample | Curve-list counts | GT exits represented |
|---|---|---|---|
| Training diagnostic | sample-20329 | 4, 4, 4 | `<es>`, `<sl>` |
| Fixed E1 | sample-06009 | 3 | `<es>` |
| Fixed E1 | sample-01618 | 4 | `<es>` |
| Fixed E1 | sample-02064 | 6 | `<es>` |
| Fixed E1 | sample-01530 | 7, 4 | `<es>`, `<sref>` |
| Fixed E1 | sample-03068 | 12, 4, 4 | `<es>`, `<sref>` |
| Fixed E1 | sample-06894 | 4, 4 | `<es>`, `<sl>` |

Each probe stores sample/action/loop, Curve count and position, GT prefix
length, target, full legal candidates, continue/exit logits and legal ranks,
margin, top-1, numerics, Cache mode and elapsed forward time. The GPU script
emits `termination-results.jsonl`, `summary.json`, and `report.md`. It reports
fixed E1 and sample-20329 separately, including grouping by Curve count.

## CPU Validation

- B3 manifest preparation succeeded: 7 samples, 13 Curve-lists, 39 decisions.
- B3 legal sets contain each GT target and `<sx>` at all 39 points. GT exits
  include `<es>`, `<sl>`, and `<sref>`; several alternatives are legal at each
  exit. No target position was inferred from a hard-coded `<es>` assumption.
- Real Qwen Processor/8-view Collator CPU pass succeeded for all 7 selected
  samples. All 39 B4 Grammar labels matched the B3 manifest; every input was
  physically shorter than the full sample command.
- `tests/test_pointer_v06_termination_probe.py`: 5 passed. This checks
  target-subtoken exclusion, Head/Label shift, Pointer feedback boundary,
  legal-set ranking, manifest structure, and BF16 attention-mode setup.
- Both scripts compile and their CLI help succeeds. No GPU Forward was run in
  this phase.

## Cache Parity Status

| Configuration | Prefix | Hidden max abs | Pointer score max abs | Grammar/Pointer top-1 | Parity |
|---|---:|---:|---:|---|---|
| FP32 + Eager | 9 Atoms | 7.8e-5 | 2.4e-6 | Yes / Yes | **Pass**, previously measured |
| BF16 + Eager | 9 Atoms | 1.0000 | 0.057864 | Yes / Yes | **Fail**, measured |
| BF16 + FlashAttention 2 | 9 Atoms | 0.5000 | 0.046288 | Yes / Yes | **Fail**, measured |

FP32 source: `/mnt/afs/L202500475/outputs/pointer-v06-term-20329-cache-parity-fp32-eager-20261023/cache-parity.json`.
The older default BF16/FlashAttention **35-Atom** comparison did not meet
`atol=0.02, rtol=0.02`, although Grammar/Pointer top-1 agreed. It does not
replace the requested same-9-Atom variable-isolation runs. Both new modes
compare Cache OFF against Cache ACTION within the same precision/backend.
The script now records the first failing site, actual cache start/new/total
positions, MRoPE/input-contract equality, and Pointer feedback boundary.

## User-Started ACP Commands

Run from the inference worktree inside a **manually allocated** single-GPU ACP
job. These historical commands have completed and their output directories
exist. Scripts require a new output directory for a future invocation. The
termination probe used a 300-second per-sample alarm and a 30-minute outer
wall limit. Parity jobs used 8-minute outer limits.

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout --kill-after=15s 30m /root/miniconda/envs/PointerCAD/bin/python -u scripts/probe_pointer_v06_termination.py \
  --manifest benchmarks/pointer_v06_termination_learning_20261023/manifest.json \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --device cuda:0 --sample-timeout-seconds 300 \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-termination-gt-prefix-20261023
```

```bash
timeout --kill-after=15s 8m /root/miniconda/envs/PointerCAD/bin/python -u scripts/check_pointer_v06_cache.py \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --device cuda:0 --decoder-numerics bf16-eager --max-suffix-atoms 9 \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-cache-parity-bf16-eager-9atom-20261023
```

```bash
timeout --kill-after=15s 8m /root/miniconda/envs/PointerCAD/bin/python -u scripts/check_pointer_v06_cache.py \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt \
  --device cuda:0 --decoder-numerics bf16-flash_attention_2 --max-suffix-atoms 9 \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-cache-parity-bf16-flash-9atom-20261023
```

## Interpretation After GPU Results

E1 exact GT exits are 8/10, any legal Curve-list exit 10/10, and continuation
20/20. sample-20329 has 1/3 exact exits, 2/3 any exits, and 5/6 correct
continues. Both BF16 cache configurations fail tensor tolerance while matching
sampled Grammar/Pointer top-1; neither is certified equivalent. The linked
results note separates exit-branch errors, local learning errors, generated
prefix drift and cache numerics, with actual evidence and next decisions.
