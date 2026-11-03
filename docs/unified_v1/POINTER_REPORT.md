# Unified Token v1 — Pointer repair, 20261104 task

Implemented on `repair/unified-token-pointer-20261104` in
`/mnt/afs/L202500475/Pointer-CAD-unified-token-pointer-20261104`, based on exact HEAD
`274d22c2359741b179dbf8210605e107facaf4a5`. The canonical worktree/shared branch were
not edited. Work and measurements were performed on 2026-11-03 UTC.

## IMPLEMENTED

One causal token observer now supplies the legal Pointer set in teacher forcing
and generation. It enforces list-local CandidateKey no-repeat for Fillet EDGE,
EqualDistance Chamfer EDGE, TwoDistances Chamfer EDGE components, and separate
Boolean target/tool BODY lists. FACE reuse across different pairs is legal.
Single pointers and other ordered fields retain their behavior. The Label/Value
head still chooses all labels and list termination. CE remains the only Pointer
objective; A+ and random ordering remain OFF.

TwoDistances FACE scores are restricted to exact adjacent source FACE keys of
the already selected EDGE. Known adjacency never broadens. Missing adjacency
requires an exact committed-prefix resolver or fails explicitly. Native's graph
deduplicates parallel edges sharing a FACE pair, so some valid manifold edges
have loose rows. A small receipt builder and live-worker request recover their
exact incidence through OCC identity, without new Native tensors or candidate
reordering. Training and inference use the same resolver interface.

GNN remains ON, using the existing architecture and scale 0.1. Feedback now
projects the scoring candidate's Native + owner + GNN embedding; the previous
compatibility path discarded the EDGE owner contribution. This is v1-specific;
the older consumer path is preserved. Exact rules and integration commands are
in [POINTER_SELECTION.md](POINTER_SELECTION.md).

## VERIFIED

Final focused CPU suite: **35 passed**. It covers teacher-history causality,
predicted-history masking, CandidateKey permutation, field/action resets,
single/ordered behavior, distinct Chamfer variants, shared FACE reuse, exact
incidence, missing/partial adjacency rejection, stale receipt rejection,
termination after bank exhaustion, explicit failure if the model asks for another
Pointer, matching training/inference FACE feedback, and real Native GNN scoring
and feedback gradients. Syntax and Git whitespace checks also pass.

The existing small cohorts were reused without raw-data regeneration. All GT
targets remained legal across 174 training actions, 65 held-out actions and 9
stress records. One stress record overlaps held-out, as in the original cohort;
these are not 248 independent records.

The following is a **mechanics stress test with fixed, target-independent
adversarial scores**, not a neural retrieval benchmark. At each Pointer position,
unmasked logits prefer row zero. The repaired trajectory uses previous predicted
keys. Both protocols retain the GT label stream/count; neither measures learned
list cardinality.

| Cohort | Actions | Pointer slots | Unique-list slots | Scripted duplicates before → after |
|---|---:|---:|---:|---:|
| Train | 174 | 772 | 653 | 557 → 0 |
| Held-out | 65 | 353 | 319 | 276 → 0 |
| Stress | 9 | 1,737 | 1,737 | 1,728 → 0 |

All nine stress banks are complete. The 20,445-candidate case
sample-67380/action104 contains 280 selections and 98 body versions. All 280 GT
keys remain legal under GT-prefix masking. The scripted predicted-prefix test
reduces duplicates 279 → 0 while retaining the complete 20,445-row bank. The other
large banks are 7,884, 10,476, 14,667, 13,539, 11,094 and 10,731; the two smaller
historical failures at 96 and 428 are also included. No owner mask was added.

All **18 real EDGE–FACE GT pairs across four records** retain their legitimate
targets. Native graph incidence covers 17. The source edge
`EDGE/body_000009/14` at sample-08257/action15 is graph-loose; exact prefix topology
recovers its incident `FACE/body_000009/0` and `FACE/body_000009/9`. The receipt
builder verifies full source EDGE/FACE key-to-geometry equality. It queries all
13 loose edges in that prefix, resolves two manifold edges and explicitly rejects
11 nonmanifold edges. It does not read current-action target pairs. With this
receipt, all four real paired records pass teacher/predicted scripted masking;
the 18 scripted FACE choices are incident by construction. This is selection
validity, not learned pair accuracy or CAD execution success.

A real Qwen3.5-2B CPU forward/backward on sample-13130/action2 completes with
585 input positions, four Pointer positions and zero optimizer updates. Loss is
finite (Value CE 9.012678, Pointer CE 3.489991). GNN gradient-square sum is
155.629812; Pointer and LoRA sums are 3037.484040 and 377.390424. The checkpoint
tensor readback passes. These are plumbing/gradient checks, not learning evidence.

## LEARNING BENEFIT UNVERIFIED

Checkpoint metadata was inspected directly. The available v1 checkpoint is
`outputs/unified_v1/real-cpu-01/new-step0.pt`, format `unified-cad-10bit-v1`, step 0.
The historical trained P1 checkpoint is format `pointer-bplus-qwen35-v1`, step100,
with Grammar/Numeric rather than Value heads. It is not a compatible v1
continuation. No compatible trained v1 weights were identified in the scoped
artifacts; no random-initialized scores are presented as learned improvement.

Consequently before/after single-pointer Hit@1/5/10, set precision/recall/exact,
learned duplicate rate, free predicted versus GT cardinality, learned pair
validity, GT-prefix versus predicted-prefix quality, size-stratified retrieval
and correct-body retrieval are **not available**. Each is explicitly null with
its reason in `metrics/audit.json`, rather than zero or an inferred success.

## Large-bank diagnosis — reused historical evidence

No expensive old forward or training run was repeated. The previous trained P1
full-bank audit used 20,445 candidates and 280 GT edges, all in body_000098's 840
edges. Its first owner prediction was correct, but median strict GT rank was
460.5 globally and 295.5 within the correct owner. Thus owner filtering cannot
repair the within-body ordering.

GT nearest same-owner embedding cosine had median 0.9930245; graph context's
corresponding median was 0.9239830. Graph context contains differing information,
but this does not prove a learning benefit. Successive-query negative-score
correlation was approximately 0.9999982. Only 10 different GT-prefix argmax keys
occurred across 280 slots; these are independent GT-conditioned predictions,
not one autoregressive no-repeat trajectory. Historical P1 predicted-prefix
recall was 75/280 (26.7857%), exact set false. Earlier legacy-Qwen evidence had
99.64% remaining-target GT-prefix Hit@1 but 11.79% predicted-prefix recall and
100% owner accuracy; those different checkpoints/protocols are not pooled.

The repair proves legal set construction and valid conditional topology, not
better within-body discrimination or reduced exposure error. Broad owner
filtering, hierarchical decoding, new embeddings/heads and A+ were not introduced.

## REMAINING

1. Run a bounded learned before/after evaluation when a trained compatible v1
   checkpoint exists, including free Label/Value termination and cardinality.
   Neither this scripted audit nor the historical fixed-count tests establish
   those quantities.
2. Before training additional paired records with missing Native incidence,
   provide their exact prefix receipts via `pointer_topology_root`; the one
   repaired fixture is not corpus-wide topology coverage. Live inference resolves
   missing incidence from committed CAD state. Nonmanifold selections still fail.
3. A complete live Qwen-generated paired CAD trajectory is unverified; tests cover
   the selection/feedback path and exact source topology. No trained quality or
   full-program STEP claim is made.

No training, GPU computation, ACP job or production compilation was launched.
The only source-prefix replay was the bounded missing-topology diagnosis above.
The final compact handoff contains patches, changed source, tests, cohort
references, reports, exact incidence receipt, measured metrics/logs and project
session state. It excludes model tensors, Native packs, RGB and the raw dataset.

AFS root: `/mnt/afs/L202500475/experiments/unified-token-pointer-20261104`.
Requested AOSS destination:
`/mnt/aoss/cad-mllm-stageone/handoffs/unified-token-pointer-20261104/`.
Actual delivery, final commit and exact changed-file list are recorded in
`DELIVERY.json`, `commits.txt` and `CHANGED_FILES.txt` in the handoff.

An initial audit invocation missed `development_records` in the selection file;
its failed lookup log is retained. The retry reused all 174 completed training
checks, then completed 65 held-out and 9 stress checks. Native-only paired evidence
is retained separately from the exact-topology completion. The Knowledge Vault
path is unavailable in this CCI; local A/A+, integration and large-bank reports
provided the historical context.
