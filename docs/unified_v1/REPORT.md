# Final vocabulary cleanup report

Current contract: **unified-cad-10bit-v1-numeric-r2-vocab-r3**, **1172 classes** (148 non-BIN +1024 BIN). See [pruning report](VOCABULARY_PRUNING.md), [full-corpus audit](FINAL_SUPERVISION_CONTRACT_AUDIT.md) and [current RUNBOOK](RUNBOOK.md).

All43589 records/540879 actions were remapped without semantic recompilation.68 unique CPU tests pass;23 real records/404 actions decode and parse identically to the prior codec; real Qwen CPU Value/Pointer/GNN/LoRA gradients and causal entity feedback pass. No learned-quality claim. GPU training not started by this task. Remote code/data are staged independently; existing Image-to-CQ paths are immutable dependencies.

The following integration report is historical evidence for Numeric r2 and Pointer repairs, not the current vocabulary/launch contract.

---

# Unified CAD Token v1 — final integration

Contract: **unified-cad-10bit-v1-numeric-r2**, 1,190 Label/Value classes.
Selection contract: **unified-pointer-list-v1**.

## Status

- **INTEGRATED** — Numeric r2 then Pointer repair, manually combined specification
  and current-session-aware project saver; independent integration worktree.
- **CPU VALIDATED** — 97 unique tests pass; 201 frozen records, 174/65/9 Pointer
  cohorts, 18 real pairs, real Qwen CPU gradients/feedback, all 12 operation families.
- **FULL SUPERVISION PRODUCED** — all 43,589 records / 540,879 actions, zero
  failures or omissions, original membership preserved, no truncation.
- **AOSS PUBLISHED** — dataset publication and readback completed; all split indexes and
  record sizes checked, representative content SHA256 and all topology receipts
  verified. Compact source/evidence handoff uses full-archive SHA256 readback.
- **DDP READY** — final production/Validation/smoke configurations and exact manual
  launch/resume commands prepared; measured Train guard 20,992 input positions.
- **GPU TRAINING NOT STARTED** — no GPU training, smoke, ACP job or optimizer
  experiment was launched. Exactly one four-GPU smoke is planned.
- **LEARNING BENEFIT UNVERIFIED** — no compatible learned final-format weights;
  random/fresh-step-0 and scripted scores are not learning evidence.

## Exact integration

Common base and unchanged original branch HEAD:
`274d22c2359741b179dbf8210605e107facaf4a5`.

Numeric source: `08be9d15f7aca6a062f94c35af525194a7f2d69e`, applied first.
Pointer source: `470b51a06bb3b91ae20663b06e4aa78e791fd079`, applied second.
The integration cherry-picks are `e2385de` and `4a40187`. Subsequent integration
commits add validation, audits, production checks/configs and reports. Exact final
HEAD, every commit, and the exact changed-file list are in the handoff's
`HEAD.txt`, `commits.txt`, `BASE.json` and `changed-files.txt`.

Branch: `integration/unified-token-final-20261104`.
Worktree: `/mnt/afs/L202500475/Pointer-CAD-unified-token-final-20261104`.
The original worktree and repair branches were not modified.

`REPRESENTATION.md` is the single authoritative merged specification. It retains
all Numeric-r2 ranges, exact integers, causal Sketch deltas, implicit endpoints,
normalized knots and deterministic decoding, plus the complete operation/field
Pointer contract. Obsolete numeric descriptions were removed. The saver derives
the current session ID and worktree and saves this integration's report.

## Runtime contract

Qwen3.5-2B, eight-view conditioning, Native B-Rep/CandidateBanks, execution state,
CAD executor and four-GPU DDP remain. There is one shared Value Head and a
same-step conditional Pointer Head. No-repeat uses canonical CandidateKeys in
local semantic lists; teacher forcing observes previous GT keys, inference
previous predictions. Label/Value generation and termination stay unmasked.
TwoDistances selects EDGE then an exactly adjacent FACE; shared FACE reuse is
legal. Other Chamfer variants retain their own contract. GNN and owner context
participate in candidate scoring and next-causal-position feedback. CE remains;
A+ and random ordering remain OFF.

Every production compilation validates active PTR coverage, references, target
indices/keys, compressed action boundaries, unmodified CandidateBanks, snapshot
step and execution binding. Old token streams/checkpoints fail version checks;
missing or different Pointer selection contracts are rejected at checkpoint load.
Training starts from the verified Qwen3.5-2B fresh step-0 source, with fresh Value
Head and Value Embedding. No Numeric/Grammar diagnostic continuation is used.

## Measured delivery

| Split | Records | Actions | Value tokens | Max action tokens |
|---|---:|---:|---:|---:|
| Train | 41,285 | 500,018 | 14,700,000 | 20,175 |
| Val | 768 | 13,811 | 372,343 | 1,995 |
| Test | 1,536 | 27,050 | 723,565 | 5,416 |

Longest Train action: `sample-54578`, action 8, with 20,175 action positions plus
573 conditioning positions. The measured total is 20,748; configuration rounds
to 20,992. Original source/action/split distributions and ordered membership match
exactly. Test metadata is not used to set limits or select model hyperparameters.
Only one final full supervision directory exists; no separate Numeric/Pointer
full datasets were produced.

The real CPU Qwen probe verifies Value, Pointer, GNN and LoRA gradients and four
actual-key masks/next-position feedback tensors. The incremental/full CPU BF16
cache probe has equal Value argmax (hidden mean absolute difference .031878,
maximum .25). Bounded execution succeeds for one quantized action from each of
the twelve operation families, using original committed prefixes. This is not
complete execution of all 114 historical failure trajectories.

The 20,445-candidate audit preserves the full bank. Scripted duplicate counts
fall from 557/276/1,728 to zero on train/held-out/stress cohorts; these are mechanics
results only. All 18 real fixture pairs remain legal. Canonical topology scanning
finds 23 TwoDistances actions / 166 pairs; one missing selected incidence is
covered by the reused, source-bound exact receipt. No new OCC prefix replay was
needed for topology, and no global geometry replay was performed.

The Val evaluator reports Value CE/accuracy, Pointer CE/Hit@1/5/10, size/source/
operation strata, correct-body rankings, sets/cardinality/duplicates and topology
coverage. GT-prefix retrieval, fixed-label predicted-Pointer-prefix selection and
free Label/Value generation are separate protocols. Its frozen 36-action Val
subset covers all three sources, all twelve operations, paired/multi-EDGE fields
and banks up to 7,884. A two-action real CPU probe validates all evaluator paths;
both free generations fail under fresh step-0 weights and remain in reports.
Full learned Val and free CAD execution metrics are not claimed.

## Remaining risks

1. **Material Numeric-r2 distortion:** four requested long/narrow features retain
   actual 32–38 mm shape error, about 1.5–2.2% of long record dimensions. This is
   not an established acceptable extreme. Two additional real spline errors are
   .663 mm and .294 mm (3.81% and 1.53% of curve control-polygon span). No new
   codec or quantization search was introduced during integration.
2. **Real periodic/rational coverage is absent:** the canonical metadata scan has
   13,629 NURBS occurrences, zero periodic and zero non-unit weights at tolerance
   1e-12. The maximum distinct-knot count is 2,000. Synthetic tests do not replace
   the missing real cases.
3. **GPU capacity and learned quality remain unverified:** the single four-GPU
   smoke, full training, learned Val retrieval/set quality and generated CAD
   execution must still run on the manually allocated machine. A 20,748-position
   example may have material memory cost. Optimizer/DDP settings were preserved.
4. **Offline predicted topology coverage:** Validation uses Native plus published
   receipts and exposes missing incidence for other predicted loose EDGE keys.
   Live CAD inference additionally has the exact committed-prefix resolver.
5. **Validation is standalone:** checkpoint evaluation is provided with explicit
   commands/configuration, not automatically scheduled inside the DDP loop.
   The allocated machine must resolve the documented model/runtime/AFS/AOSS paths;
   no collaborator-account staging or extra GPU allocation is claimed.

## Locations and review materials

AFS supervision:
`/mnt/afs/L202500475/supervision/mixed500k-v3-unified-token-final-20261104`.
AOSS supervision:
`/mnt/aoss/cad-mllm-stageone/supervision/mixed500k-v3-unified-token-final-20261104`.
Experiment/evidence:
`/mnt/afs/L202500475/experiments/unified-token-final-integration-20261104`.
Compact AOSS handoff:
`/mnt/aoss/cad-mllm-stageone/handoffs/unified-token-final-integration-20261104/`.

See [CPU_VALIDATION.md](CPU_VALIDATION.md), [NUMERIC_PRECISION.md](NUMERIC_PRECISION.md),
[TOPOLOGY_COVERAGE.md](TOPOLOGY_COVERAGE.md), [LARGE_BANK.md](LARGE_BANK.md),
[PRODUCTION.md](PRODUCTION.md), [VALIDATION.md](VALIDATION.md) and
[TRAINING.md](TRAINING.md). The handoff contains source patches, changed files,
tests, scripts, configs, metrics/logs, receipts and reproduction instructions;
no raw CRS, Native/RGB assets or model checkpoints are packaged. Final source is
committed and clean. Current-session state is persisted on AFS and AOSS.
