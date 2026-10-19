# B4: Owner Context ranking evidence and Train512 scaling

**GO for a user-launched Train512 run. Preparation only; no GPU training was launched.**
Base: Owner Context implementation `78e60e99a9c82139e776d5ec789acc45159fd29e`.
Worktree: `/mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-train512-owner-scale`.
Branch: `feature/pointer-v05-b4-train512-owner-scale-20261019`.

## Bounded offline findings

Sources under `/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/`:
original `pilot128/metrics.jsonl` fixed_eval at step 622, and
`pilot128-owner-state-context/fixed-eval-step-00000622.json`.
Both use the same fixed E1 targets: 251 train actions and 254 validation actions.
Only aggregates and the first 64 non-strict errors per split were saved;
`candidate_logits` is null. There is no complete saved per-target prediction/rank table.
No checkpoint inference, B-Rep encoding, or diagnostic dataset construction was performed.

| Validation metric | Original128 step 622 | Owner128 step 622 |
| --- | ---: | ---: |
| Ordinary unique EDGE strict | 76/588 | 87/588 |
| Raw-duplicate EDGE strict / inclusive | 0/531 / 53/531 | 59/531 / 59/531 |
| Full EDGE strict | 78/1192 | 148/1192 |
| Full EDGE tie-aware MRR | 0.174487 | 0.238257 |
| Full EDGE mean margin | -1.465220 | -1.323421 |
| Ordinary unique EDGE mean margin | -1.324053 | -1.181100 |
| FACE / BODY / PROFILE strict | 33/69, 90/185, 15/20 | 31/69, 92/185, 17/20 |
| Mean action loss (includes non-pointer terms) | 3.654531 | 3.445424 |

**A1 — correctness exchange:** the exact Wrong→Correct, Correct→Wrong,
Correct→Correct and Wrong→Wrong counts over all 588 ordinary targets are
unavailable. Their net is +11; it cannot be described as exactly 11 new successes.
The capped error lists have 53 shared errors (47 EDGE), with different traversal
cutoffs, so their set differences are not a full correctness transition matrix.

**A2 — ranks:** ordinary Top-1 is 76→87. The other 512→501 targets cannot be
partitioned into ranks 2–5, 6–20 and >20 from the saved aggregates. Ordinary MRR
does improve, 0.242677→0.275572, alongside its margin. This does not locate every failure.

**A3 — CandidateBank size:** the existing full-EDGE bins show gains in medium
and large banks, rather than concentration in short banks. An ordinary-only
bank cross-tab was not saved.

| EDGE bank size | Original128 strict | Owner128 strict | Gain |
| --- | ---: | ---: | ---: |
| 1–8 | 5/23 | 5/23 | 0 |
| 9–32 | 59/275 | 80/275 | +21 |
| 33–128 | 13/519 | 40/519 | +27 |
| >128 | 1/375 | 23/375 | +22 |

**A4 — duplicate ties:** strict gains are +59, while inclusive gains are only +6.
The overlap is unavailable: between 0 and 53 of the 59 Owner strict successes
could have been baseline inclusive ties. At least 6 were previously
inclusive-incorrect; lost baseline inclusive successes cannot be counted.
This does not establish that most gains are tie resolution, nor that tie
resolution grounds the intended entity. Complete success/current-owner metadata
was not retained, so an active-body success bias cannot be quantified.

**A5 — three representative targets:** all are `sample-00088`, action 23,
`ChamferFeature`, bank size 96, twelve EDGE targets. Only this saved B3 overlay's
selection metadata was read; no geometry was reconstructed. Current Body
`body_000012` and cross-body peers were already inspected in the E2 worknote.

| Slot | Original128 → Owner128 | Observation |
| --- | --- | --- |
| 2, ordinary unique | rank 6→2; margin -0.2493→-0.2979 | Wrong owner `body_000005`→correct owner `body_000012`, but wrong EDGE. Nearer rank need not improve margin. |
| 5, ordinary unique | rank 75→57; margin -3.2668→-3.0032 | Historical owner `body_000010`→current `body_000012`, but still a deep ranking failure. |
| 1, raw duplicate | inclusive rank 1–4→strict success | Baseline already predicted the GT index on current Body; the top score was tied. Owner strict success is inferred from absence before its saved-error cutoff, which extends past this record. This is one demonstrated tie resolution, not a global semantic-grounding claim. |

Owner128 training ordinary accuracy remains 108/578 (original 104/578), versus
87/588 validation; training full EDGE is 175/1100, MRR 0.279397, and ordinary
margin -0.866749. Low training fit leaves optimization and representation
limitations plausible; it does not establish classical overfitting. The original
311-update positive-LR continuation returned validation ordinary accuracy to
76/588. It is context, not a new equal-budget baseline or a run to repeat.
The helpful owner change and incomplete ranking improvement justify testing
more independent training records before changing the architecture again.

## One fresh Train512 experiment

Configuration: `config/pointer_v05_scaleup/train512_owner_scale.json`.
Exact selection is the **unchanged** `config/pointer_v05_scaleup/index.json`
rows with `split == "train"`: all 128 `phase=pilot128` plus 384 `phase=train512`
records, 512 distinct original CAD identities. The 128 `phase=heldout` records
are disjoint. All 20 published B3 shard manifests/anchors and their overlays
already exist; no missing data-production layer was found.

Source clarification: the saved corpus namespace is `zero2cad100k-train`, but
the certified image metadata says upstream Zero2CAD `test`. This provenance was
already disclosed in `2026-10-16-pointer-v05-b4-scaleup-readiness.md` and applies
to the existing Pilot128 as well. This is the same B4 **internal controlled**
train/validation pool, not an official upstream test score. The selection is
reused verbatim; no historical Test operation-set is imported or relabeled.

| Setting | Train512 |
| --- | --- |
| Architecture | Existing `native_edge_key + W_owner(owner_body_embedding)`; bias-free, zero-initialized 128×128 projection, 16,384 parameters |
| Initialization | Fresh original Qwen/LoRA/UV-Net policy, seed 20261016; no trained Owner128 checkpoint |
| Training population per epoch | 512 records; 10,506 actions; 19,966 Pointer targets, including 5,967 EDGE |
| Budget | 2 epochs; 21,012 action and 39,932 Pointer-target exposures |
| Accumulation / optimizer | 8 actions; same AdamW; initial LR 1e-4 |
| Actual updates | `2 * ceil(10506 / 8) = 2628`; 1,314 per epoch, final block 2 actions per epoch |
| Scheduler | Same cosine convention, `CosineAnnealingLR(T_max=2628)` |
| Fixed E1 | Original Pilot128 train subset (251 actions), original heldout subset (254 actions), unchanged selector/metrics and UV-Net BN batch-stat policy |
| E1 boundaries | 0; every 200 updates through 2600; additional 622; epoch end 1314; final 2628 (17 evaluations); also orderly-stop boundaries |
| Checkpoints | Step 0, every 50 updates, E1/epoch/stop boundaries; existing atomic exact-state writer |
| Output | `/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/train512-owner-state-context/` |

CandidateBank order/masks/history, B3/Native supervision, Qwen conditioning,
UV-Net, single-positive Pointer CE and other losses are unchanged. Owner lookup
and context features are unchanged from E2. No model file changed.
Only Train512 enablement, its budget/schedule, BN policy preservation and
scheduled-E1 recovery were added to the trainer. Atomic reports now label their
actual stage. Existing checkpoint/RNG/cursor restoration is reused.

Main comparison: **Owner128 step 622 versus Train512 step 2628**. The additional
Train512 step-622 report is an equal-update reference, not equal data exposure:
4,976 action exposures across 240 records (the last partially seen), compared
with 4,974 across two Pilot128 epochs. Cosine schedule position also differs
(`T_max=2628` versus 622). Equal epochs use more compute. Neither comparison
perfectly isolates data quantity, and no extra run is required to force that.

Use ordinary validation strict 87/588, duplicate strict/inclusive 59/531, full
EDGE strict 148/1192, MRR 0.238257 and the margins above as Owner128 references.
Compare the fixed train/validation EDGE fit gap, bank bins and other modalities.
The fixed train report covers the retained Pilot128 subset, not all 512 records.
Pointer-only loss is not separately saved by the existing evaluator; mean action
loss must not be presented as pointer CE or used alone to judge improvement.

## Launch, recovery and cost

Run in an allocated single-GPU environment. **The same command starts fresh or
resumes**, selecting only this output directory's latest nonempty complete
checkpoint. Empty/symlinked/temporary files are ignored. Metrics without a
checkpoint cause an explicit refusal to restart. Model, Adam moments/counters,
scheduler, Python/CPU/CUDA RNG, buffers and consumed cursor use the existing
exact-resume mechanism. A resumed scheduled boundary completes missing E1 before
advancing. Final-step restoration completes/reuses final E1 and exits without
another update. Each invocation keeps its own complete stdout/stderr log.

```bash
bash /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-train512-owner-scale/config/pointer_v05_train512_owner_scale_acp.sh
```

Read final E1 without inference (substitute `00000622` for the equal-update report):

```bash
jq '{step:.global_step,train:{action_loss:.train.mean_action_loss,ordinary:.train.groups.ordinary_unique_EDGE,edge:.train.groups["type:EDGE"]},validation:{action_loss:.validation.mean_action_loss,ordinary:.validation.groups.ordinary_unique_EDGE,duplicate:.validation.groups["EDGE/identity:duplicate"],edge:.validation.groups["type:EDGE"],edge_bank_bins:[.validation.groups["EDGE/bank:1-8"],.validation.groups["EDGE/bank:9-32"],.validation.groups["EDGE/bank:33-128"],.validation.groups["EDGE/bank:>128"]],face:.validation.groups["type:FACE"],body:.validation.groups["type:BODY"],profile:.validation.groups["type:PROFILE"]}}' /mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/train512-owner-state-context/fixed-eval-step-00002628.json
```

Owner128 took about 71m44s on H100 MIG 3g.40GB including initialization and nine
fixed evaluations; logged training blocks account for about 49.2 minutes. Peak
allocated GPU memory was 11.86 GiB. Train512 has 4.224× as many action exposures
and 17 scheduled E1 reports: estimate **4–5 active GPU hours; reserve 6 hours**.
One H100 or the previously supported 3g.40GB slice is suitable. Memory depends
on per-action geometry/candidate size; 11.9 GiB is a reference, not a promise for
the additional 384 records. Full H100 and MIG speeds need not match. There is no
multi-GPU change or automatic ACP submission.

## Focused verification and decision

CPU command (CUDA hidden):

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python -m pytest -q tests/test_pointer_v05_train512_owner_scale.py tests/test_pointer_v05_scaleup.py tests/test_pointer_v05_checkpoint.py tests/test_pointer_v05_continuation.py
```

Result: **16 passed in 7.14s**; launcher `bash -n` passed. Checks cover the real
512-record selection/uniqueness/source mapping/split/Pilot retention, published
artifact availability and actual budget; a CPU toy executes the real trainer
with fixed original E1 subsets, fresh zero owner initialization, AdamW/cosine,
mid-E1 interruption, epoch-boundary resume, final-E1 interruption and completed
reruns. Interrupted and uninterrupted toy runs produce identical model,
optimizer, scheduler, buffers, RNG and cursor state. Wrong budgets and Pilot128
checkpoint metadata are rejected. A launcher test checks fresh/latest/final
selection, retained logs, metrics-only refusal and exit-code preservation.
Existing CE/ranking/BN and exact-checkpoint tests passed; Owner feature tests
were not repeated because model/feature code did not change.

- Substantial ordinary improvement (a practical signal is around +18/588 or
  better), supported by MRR/margins and stable regression checks: training scale
  contributes materially; prefer more data before another representation change.
- Duplicate improves while ordinary remains weak: differentiation improves,
  general ranking remains unresolved; use existing ranks to choose one small next change.
- Ordinary improves while duplicate stays flat: scale helps ranking; some
  identity ambiguity remains. Do not automatically add context features.
- Little improvement: weakens simple data scarcity over 128→512, without
  proving all larger datasets useless. Revisit Query/Key or local topology with
  one justified experiment; do not repeat Pilot128 continuation.

No critical alignment defect or missing B4 data layer was demonstrated. **GO**
for this prepared run; stop here pending the user's launch.
