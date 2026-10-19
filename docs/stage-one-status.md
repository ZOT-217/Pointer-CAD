# CAD-MLLM Stage One: B-line status

Research snapshot: **2026-10-19**. Publication branch: `research/stage-one-20261019`.
Code base: `78e60e99a9c82139e776d5ec789acc45159fd29e` plus documentation.
All results below were read from existing saved reports; synchronization did
not launch training, evaluation, CAD production or data certification.

## Task, architecture and data

History-based CAD generation needs both construction state and geometry-grounded
entity selection: a plausible operation sequence still fails when a fillet or
chamfer points to the wrong edge. A-line makes those dependencies explicit through
CRS v0.7-draft, action/vector supervision v0.4, certified Native V2 L1 state
geometry and Pointer B3 v0.5 bindings, packaged with canonical eight-view RGB in
self-contained samples. See the independent
[A-line status and source checkout instructions](https://github.com/ZOT-217/cadquery2crs/blob/research/stage-one-20261019/docs/stage-one-status.md).

B4 studies **image-to-CAD**, extending the upstream text-conditioned Pointer-CAD.
A Qwen2.5-VL-based multimodal backbone consumes the image and action prefix;
UV-Net encodes the pre-action B-Rep. Typed pointer queries score the ordered,
execution-local CandidateBank with Pointer CE against one certified target
index. Grammar/numeric heads predict the other action fields, and selected
entities provide feedback for later predictions. Published B3 proofs bind
candidate order, identity, ownership and Native rows to that exact state.

The controlled B4 index contains 512 training and 128 held-out records;
Pilot128 uses 128 of the training records. These are **internal splits of the
historical Test operation-set source**, physically distinct from the actual
Arrow Train split now used by A-line production. Old `zero2cad100k-train`
labels do not change that provenance. Results here are diagnostic internal
validation, not official Train/test benchmark scores. Historical certified
Native artifacts remain reusable.

## Completed code and experimental evidence

| Work | Implementation / evidence state |
| --- | --- |
| B4 baseline | Image conditioning, UV-Net B-Rep pathway, Pointer v0.5 CE and fixed E1 implemented. The initial Micro-fit passed strict fixed evaluation on its small target set. |
| Pilot128 | Completed 128-record, two-epoch run: 2,487 actions per epoch, accumulation 8, **622 optimizer updates**, exact ACP resume at step 346. |
| Bounded EDGE error analysis | Completed using saved metrics and a few saved states; no concrete candidate-indexing bug demonstrated. |
| Positive-LR continuation | Completed **622 → 933**, 311 more updates at constant **2.5e-5**, with exact optimizer recovery. |
| B4-E2 owner context | Implemented at `78e60e9` and passed focused CPU tests. A newer existing run also completed at **622**; its final saved report is summarized below. |
| Train512, replicated treatment comparison, broader generation evaluation | Future research milestones; no result is established by the evidence summarized here. |

### Fixed E1 protocol and validation results

E1 is **teacher-forced pointer ranking** on 251 fixed train actions and 254 fixed
validation actions (at most two per record), not free-running CAD generation.
The model is in `eval_uvnet_bn_batch_stats`: whole-model eval, with only UV-Net
BN using the current input's statistics. Complete CandidateBanks, historical
candidates, single-positive CE and fixed denominators are retained.

Strict top-1 requires the GT to be the sole maximum; inclusive top-1 allows
exact logit ties. Tie-aware MRR averages reciprocal ranks across the tied score
block. Inclusive accuracy does not certify geometric equivalence. An ordinary
unique EDGE is a raw-feature-unique Fillet/Chamfer target, in a list of at most
31 with a bank larger than one; this is not a general semantic uniqueness proof.

| Validation metric | Pilot128 step 622 | Continuation step 933 | B4-E2 step 622 |
| --- | ---: | ---: | ---: |
| ALL strict | **219/1469 (14.9%)** | 228/1469 (15.5%) | **291/1469 (19.8%)** |
| EDGE strict | **78/1192 (6.5%)** | **79/1192 (6.6%)** | **148/1192 (12.4%)** |
| Ordinary unique EDGE strict | **76/588 (12.9%)** | **76/588 (12.9%)** | **87/588 (14.8%)** |
| Raw-feature duplicate EDGE strict | 0/531 | 0/531 | 59/531 |
| Raw-feature duplicate EDGE inclusive | 53/531 | 52/531 | 59/531 |
| EDGE tie-aware MRR | 0.174487 | 0.174705 | 0.238257 |
| Ordinary unique EDGE mean margin | -1.324053 | -1.301347 | -1.181100 |
| FACE strict | 33/69 | 31/69 | 31/69 |
| BODY strict | 90/185 | 97/185 | 92/185 |
| PROFILE strict | 15/20 | 18/20 | 17/20 |

ALL also includes three SKETCH_REFERENCE validation targets. The
[compact evidence extract](research/stage-one-20261019-results.json) preserves
selected train/validation aggregates, source report paths and SHA256s, final
completion markers and the saved continuation trajectory. It excludes per-slot
dumps, model weights and data. B4-E2's final report was last written at
**2026-10-19 14:48:05 UTC** and its metrics contain `phase: complete`, step 622.
The final report's checkpoint metadata digest is
`3238c01d3bd1810f528e9814f13cbfa09c713f5baceee461f80490df03edbd31`.

### What the runs establish

Pilot128 fits some pointer signal, but ordinary unique EDGE remains poor even
on the fixed train subset (104/578). The [bounded error analysis](worknotes/2026-10-19-b4-pilot128-edge-error-analysis.md)
found **531 raw-feature duplicate EDGE targets**, plus **73** raw-unique targets
with selection lists of at least 32 outside the ordinary group. Some inspected
cross-body candidates share identical raw curve inputs; candidate aliasing is
a plausible contributor. Ordinary unique errors and large-bank failures show
that aliasing does not explain the entire result. No concrete indexing defect
was demonstrated.

The [continuation](worknotes/2026-10-19-b4-pilot128-nonzero-lr-continuation.md)
raises fixed train ordinary strict from 104/578 to 115/578. Validation ordinary
strict follows 76 → 83 → 84 → 76 at steps 622/722/822/933; EDGE strict follows
78 → 86 → 87 → 79. This supplies limited additional fitting without sustained
ordinary EDGE validation improvement. Its extra training budget makes it a
diagnostic continuation, not the equal-budget control for E2.

B4-E2 adds a **zero-initialized, bias-free 128×128 projection** of each EDGE's
pre-action owner BODY embedding: **16,384 extra parameters**, fused residually
into EDGE scoring Keys. Candidate ordering, single-positive CE, E1 and other
candidate encoders are unchanged. Selected-edge feedback also retains the
original Native EDGE vector. See the [treatment design and focused checks](worknotes/2026-10-19-b4-e2-owner-state-context.md).

Compared with the equal-budget original step 622, E2 improves saved EDGE
ranking, especially strict duplicate targets (0 → 59/531). Ordinary validation
gains **11/588**, about **1.87 percentage points**; fixed train ordinary is
108/578. This is below the preparation note's heuristic 94/588 validation
target for considering a later Train512 run. FACE falls by two strict targets,
BODY gains two and PROFILE gains two. These results come from **one bounded
run**, not replicated statistical evidence. Owner context can break cross-body
ties without proving semantic grounding; same-owner aliases and weak ordinary
EDGE ranking remain unresolved. No state-of-the-art or solved CAD generation
claim follows from this evaluation.

## Reproduction references

Obtain the complete source history using SSH:

```bash
git clone ssh://git@ssh.github.com:443/ZOT-217/Pointer-CAD.git Pointer-CAD
git -C Pointer-CAD switch --track origin/research/stage-one-20261019
```

The README describes upstream dependency setup; the VLM pathway additionally
requires Qwen2.5-VL/Transformers, PEFT, the UV-Net/DGL stack and compatible CAD
libraries. Models, images, Native packs, B3 overlays, checkpoint files and the
experiment output directories are external inputs, not bundled with Git.
The [committed selection](../config/pointer_v05_scaleup/selection.json),
[index](../config/pointer_v05_scaleup/index.json) and
[preparation/check entry points](../scripts/prepare_pointer_v05_scaleup_data.py)
record data dependencies. The [readiness note](worknotes/2026-10-16-pointer-v05-b4-scaleup-readiness.md)
describes the fixed split and [VLM handoff](worknotes/2026-10-12-stageone-vlm-native-v2-session-handoff.md)
provides environment history.

| Purpose | Source / launch reference |
| --- | --- |
| Baseline, E1 and strict recovery | `41a08558a5a6f6bbf30dc9f72ce265f7771e6d02`; [trainer](../scripts/train_pointer_v05_scaleup.py), [E1 metrics](../models/crs_pointercad/fixed_eval_v05.py). |
| Micro-fit / Pilot128 | [scale-up launcher](../config/pointer_v05_scaleup_acp.sh), modes `microfit` / `pilot128`. |
| Step-933 continuation | Same launcher, mode `pilot128-continue`; [pinned configuration](../config/pointer_v05_scaleup/pilot128_continuation.json). |
| E2 owner context | `78e60e99a9c82139e776d5ec789acc45159fd29e`; [projection](../models/crs_pointercad/edge_owner_context.py), [launcher](../config/pointer_v05_owner_state_context_acp.sh), [focused CPU tests](../tests/test_pointer_v05_owner_state_context.py). |

Launchers retain lab-specific environment and output paths. Read them and the
linked preparation notes before any independent reproduction; an adapted new
run needs its own output directory and recorded configuration. Existing
checkpoints require their **exact original source/metadata identities** and
optimizer/RNG/cursor state; use the pinned source commit for restoration rather
than assuming a documentation publication commit is interchangeable. The
baseline's original metadata remains authoritative; `41a0855` also commits
the E1/recovery dependencies used by that run and adds the continuation.
Saved final reports can be inspected with ordinary JSON tools without loading
a checkpoint or running inference.

## Next concrete research milestones

1. Review the completed E2 run against the predeclared criteria, separating
   cross-body tie resolution from within-body and ordinary unique ranking.
2. Specify a bounded, matched replication or next context diagnostic with
   unchanged E1 and explicit budget before deciding whether Train512 is justified.
3. Prepare a separately attributed Arrow Train consumer path as A-line deliveries
   become available; preserve the historical fixed diagnostic split.
4. Establish free-running geometry and construction-history evaluation before
   making claims about CAD generation quality beyond teacher-forced ranking.
