# B+ v0.6 Numeric Feedback Contract Fix (2026-10-24)

## Decision

**GO for the 8K engineering gate:** the confirmed default numeric serialization mismatch is fixed. This decision concerns the training/inference text contract; it does not assert successful model free-running. The sample-06424 checkpoint Forward remains pending an ACP GPU allocation.

## Change

- `ModelPredictorV06.numeric_atom` now serializes every non-INTEGER value with `repr(float(value))`, matching B3 `_number`. The same branch handles ordinary Scalar values and every queued Structured Record component.
- `raw` remains the default inference mode and now means training-compatible `repr(float)`. Explicit `sig6`/`fixed3` Sketch diagnostics and numeric overrides remain available. The CLI help names the revised default.
- The INTEGER branch still rounds, applies the existing minimum, and emits an integer string. No model, head, loss, or Grammar changes were made.

## CPU evidence

The official local Qwen Processor and the actual `ModelPredictorV06.numeric_atom` / Collator encoding path produced these same-float comparisons. Spans are half-open Qwen token positions in the small predictor fixture after its two-token prefix.

| Float | B3/training text = default inference text | Qwen token IDs | Feedback span |
|---:|---|---|---|
| 0.0 | `0.0` | `[15,13,15]` | `[2,5)` |
| 1.0 | `1.0` | `[16,13,15]` | `[2,5)` |
| 0.03 | `0.03` | `[15,13,15,18]` | `[2,6)` |
| -0.04 | `-0.04` | `[12,15,13,15,19]` | `[2,7)` |
| 0.002 | `0.002` | `[15,13,15,15,17]` | `[2,7)` |
| 0.011999999999999999 | `0.011999999999999999` | 20 IDs, `[15,13,15,16,16,24,...,24]` | `[2,22)` |

The long value is an actual sample-06424 FRAME3 origin component. A full 12-component FRAME3 regression checks queued Record feedback; the separate real-Qwen check verifies span growth for six representative queued values. A Scalar Head output represented in float32 as `0.029999999329447746` is written as that exact `repr` text and its 20 Qwen IDs. That predicted value differs from a GT value of `0.03`, as expected; the serialization rule is now the same. Result Body Ordinal still emits `1` (Qwen ID `[16]`) for a negative predicted value when the minimum is one.

Targeted CPU tests: **18 passed**, including default Scalar/Record, real Qwen IDs, span boundaries, diagnostic modes, saved sample-20329 predicted values, and override writeback. Separate diagnostic-format tests: **4 passed**. `git diff --check` passed.

The existing sample-20329 fixed-prefix `--cpu-check` was rerun on the actual saved prefix. A/B/C/D action-subtoken lengths are 218/282/280/283; the new default serialization of the four saved predicted Scalars matches condition C's `repr` strings. The previous final-checkpoint GPU scores remain the historical comparison: GT `repr` selected `<es>` at margin -9.101707; same GT floats with `.17g` selected `<sx>` at +1.614498. This run did **not** rescore model logits on GPU. It performed B3 parsing and tokenizer checks, with no OCC replay.

## ACP completion command

Current CCI reports `torch.cuda.is_available() == False`; no new sample-06424 Grammar/EDGE/Scalar predictions or Loss were produced. After manually starting an ACP job with one CUDA device, run:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/root/miniconda/envs/PointerCAD/bin/python \
/mnt/afs/L202500475/outputs/bplus-v06-independent-audit-20261024/run_case_forward.py \
--action 5 \
> /mnt/afs/L202500475/outputs/bplus-v06-independent-audit-20261024/case-forward.log 2>&1
```

This loads final checkpoint `step-00010966.pt` and writes `case-forward.json` with the real single-action Teacher-forced Grammar Top-5, both EDGE Pointer Top-5 lists, Scalar predictions, and Loss components. It performs no training, CAD execution, or free-running generation. The file does not exist at this handoff.

Background audit: [independent report](/mnt/afs/L202500475/bplus_v06_independent_audit.md) and [sample-06424 case](/mnt/afs/L202500475/bplus_v06_case_study.md).
