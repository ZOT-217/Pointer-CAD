**Pointer Pre-500K Session 3 — decision and evidence, 2026-11-02**

The evidence-backed provisional training configuration remains **P1: A ON, single-target CE, random order OFF, GNN OFF**. Preserve full CandidateBanks and historical CandidateKeys. Do not promote A+, random ordering, GNN, or owner routing on the evidence presently available. **This is not a completed Qwen3.5 model-selection result.** Per the user's explicit instruction, controlled Qwen3.5 learning waits for Backbone Session 1's verified runtime, loader, shared initialization, eight-view forward/backward smoke and integration commit. No Pointer environment upgrade or independent Qwen3.5 loader was created.

CPU objective comparisons, cohort preparation, Native/GNN update checks and existing-checkpoint diagnostics were completed separately. The real decoding results below use **Qwen2.5-VL-3B checkpoint 62502**, not Qwen3.5. No GPU optimizer updates were spent on that legacy checkpoint. The planned Qwen3.5 allocation is 350 effective updates across all seven arms, including G0 reused from P1; it must be charged against the shared Sketch/Pointer budget.

**Controlled ablations and random ordering**

| Arm | A | Set objective | Random teacher order | GNN | Qwen3.5 updates/results |
|---|---|---|---|---|---|
| P1 / G0 | ON | Single-target CE | OFF | OFF | Pending Session 1 |
| P1-R | ON | Single-target CE | ON | OFF | Pending Session 1 |
| P3-BCE | ON | Balanced remaining-set BCE | OFF | OFF | Pending Session 1 |
| P3-BCE-R | ON | Balanced remaining-set BCE | ON | OFF | Pending Session 1 |
| P3-Softmax-R | ON | Remaining-positive probability mass | ON | OFF | Pending Session 1 |
| G1 | ON | Same CE as G0 | OFF | Residual 0.1 | Pending Session 1 |
| G2 | ON | Same CE as G0 | OFF | Residual 0.01 | Pending Session 1 |

All arms reset the same initial trainable tensors and buffers, including Native BatchNorm and the graph parameters. They use new AdamW state, lr 1e-4, default betas/epsilon/weight decay, clipping at 1, seed 173, four actions/update and 50 updates/arm. Each arm uses the same 200 action exposures from the fixed 174-action micro-cohort, including its two long lists; no production epoch is launched. A separate CPU random generator supplies teacher permutations so random ordering does not change dropout RNG. The factory interface is specified in `SESSION1-HANDOFF.md`; the controlled runner has not been exercised on Qwen3.5 and is not presented as a verified launch.

Random ordering only changes target payloads and their CandidateKeys within certified unordered singleton units. Paired EDGE/FACE units, ordered references, Boolean target/tool lists, unknown roles, slot positions and post-span feedback boundaries retain their semantics. Existing contract tests cover these cases. **Its independent accuracy contribution remains unknown.** The old 50-update run combined BCE and random ordering and cannot answer P1 versus P1-R or P3-BCE versus P3-BCE-R.

**Why the previous A+ result did not establish generalization**

The previous probe trained on 24 actions, combined two mechanisms, and optimized pointer loss without grammar/numeric loss. Training loss fell from 0.667 to 0.260 while held-out remaining-hit fell from 83.50% to 81.64%, single-pointer correctness fell from 14/18 to 13/18, and bank-96 predicted-prefix recall fell from 33.33% to zero. These are **no demonstrated improvement**, not a successful learning configuration.

The new legacy diagnostics reveal a strong pre-existing gap between correct-prefix ranking and self-fed selection trajectories. They support exposure/feedback accumulation as a problem that a teacher-forced remaining-set score does not measure. They do **not** prove that BCE, rather than data scarcity, random ordering, optimizer scale or another shared component, caused the old regression. The controlled comparisons are still needed for that attribution. No claim of query collapse or CandidateKey corruption is supported.

**BCE versus multi-positive softmax: measured numerical behavior**

BCE retains separately averaged positive and negative `softplus` terms, equally weighted when both classes exist, then averages pointer slots within the action. Thus thousands of negatives do not dominate the *total* class weight. However, each hard negative receives only its share of a uniform negative mean. An action with a long list also averages its slots; list length does not multiply its action weight.

The added softmax objective is exactly:

`logsumexp(valid logits) - logsumexp(remaining-positive logits)`.

It is a marginal probability-mass objective, **not** uniform cross-entropy over positive labels. Both terms use FP32; already selected `-inf` entries are sliced out first. Empty positives/nonfinite legal logits fail explicitly. Single/ordered roles still use CE. If every legal candidate is positive, the softmax loss and gradient are correctly zero. Tests include 10,476/20,445 candidates and large common logit shifts.

At bank 20,445 with 350 positives and zero logits, BCE's positive/negative gradient L1 totals are 0.25/0.25; softmax's are 0.9863/0.9863. When one wrong candidate has logit 10 and the others 0, that hard negative receives **0.0099%** of BCE's negative gradient mass versus **52.21%** for softmax. Conversely, when one positive alone has logit 10, it receives **98.75%** of softmax's positive gradient mass; BCE largely stops pushing that already easy positive and continues pushing the others. Softmax offers a stronger competitive ranking signal but can concentrate on an easy positive. These synthetic-logit measurements establish a mechanism trade-off, **not an accuracy advantage**. Full numerical rows are in `measured-results.json`.

**Cohort and independence**

| Split | Actions | Independent records | Zero2CAD / CadQuarry / CADEvolve | Long EDGE lists | Maximum bank |
|---|---:|---:|---:|---:|---:|
| Micro-training | 174 | 77 | 71 / 36 / 67 | 2 | 904 |
| Common held-out | 65 | 51 | 22 / 16 / 27 | 1 | 7,884 |
| Stress diagnostics | 9 | 9 | 9 / 0 / 0 | 6 | 20,445 |

One stress action is also in held-out; these rows must not be counted twice. All held-out and stress record identities and physical groups are excluded from micro-training. The training/held-out cohorts contain 17/15 independent records with bank >128, respectively, including single-pointer controls. The stress set includes the four historical failures and five additional canonical records, seven of them with banks >5,000. Entire banks and complete lists are retained; no action is internally truncated to fit a budget.

Only 163 bounded, metadata-selected canonical record overlays were examined, plus the six known historical/long-list records. The sample is enriched for EDGE operations and bank size, not population representative. Long-list learning coverage is still small and large-bank stress coverage is still Zero2CAD-only. Those are **insufficient sample size** limitations. Native admission/bank-order loading passed on one selected record per source. Existing certified Native packs, B+ evidence, eight-view images and source CRS were reused; no L0–L3 regeneration or full L4/L5 compilation occurred.

**Full-bank GT-prefix versus predicted-prefix**

The measured table below is also saved in `legacy-table.md`; `measured-results.json` contains Hit@1/5, Recall@10, set metrics, owner accuracy and first-slot parity.

| Sample/action | Bank / GT count | GT-prefix Hit@1 / Hit@5 | Predicted-prefix set recall | + same-owner filter | Owner accuracy (full bank) |
|---|---:|---:|---:|---:|---:|
| sample-11628/5 | 96 / 12 | 66.67% / 91.67% | 33.33% | 33.33% | 100.00% |
| sample-22031/101 | 14,667 / 193 | 99.48% / 100.00% | 24.35% | 27.98% | 99.48% |
| sample-37960/33 | 428 / 16 | 93.75% / 100.00% | 0.00% | 0.00% | 100.00% |
| sample-52520/88 | 10,476 / 483 | 100.00% / 100.00% | 99.59% | 100.00% | 99.59% |
| sample-67380/104 | 20,445 / 280 | 99.64% / 100.00% | 11.79% | 11.79% | 100.00% |
| sample-80462/96 | 13,539 / 552 | 100.00% / 100.00% | 100.00% | 100.00% | 100.00% |

 Each run uses the same state and complete bank. GT-prefix reads GT *previous* selections; predicted-prefix uses actual predicted feedback and masks actual previous predictions. These tests deliberately retain GT grammar/slot count and therefore make no termination claim.

GT-prefix Hit@1 accepts any remaining positive. Predicted-prefix set recall is the final intersection with the target set divided by GT set size. Recall@10 is the fraction of the remaining positive set retrieved in the top ten of the **full** ranking, not a ten-row decoding bank. A GT-prefix union of argmax choices is not a generated set trajectory and is not used as an Exact Set success measure.

Native precision was aligned between teacher and pointer-only decoding after the first diagnostic invocation exposed a mismatch. The final runs retain first-slot score-difference and argmax-parity records; small full-forward versus incremental-KV differences remain. All four historical cases had equal first-choice argmax before the prefixes diverged. The superseded invocation is retained separately and excluded from conclusions.

On bank 96, even the first remaining positive ranks 11th and predicted-prefix recall is 33.33%: initial discrimination and feedback both need attention. On bank 428, first rank is 3, GT-prefix Hit@1 is 93.75%, but predicted-prefix recall is zero. On bank 20,445, first rank is 2, GT-prefix Hit@1 is 99.64%, but predicted-prefix recall is only 11.79% despite 100% owner accuracy. Owner filtering does not fix either subset-selection failure. On bank 10,476, whose target is all 483 edges of one body, A reaches 481/483; constraining subsequent picks to the first predicted owner reaches 483/483. This is a bounded positive result for that case, not general large-bank retrieval validation. Two new independent cases reinforce the distinction: sample-22031/action101 (14,667 candidates, 193 targets) improves from 24.35% to 27.98% with owner masking, whereas sample-80462/action96 (13,539 candidates, all 552 owner edges) is already exact with A alone. Only two of the five newly prepared stress records were GPU-decoded; the others have metadata/coverage evidence only.

**Eligibility and Body routing**

The actual CRS implementation requires Fillet/Chamfer selections to share one body version, but `validate_source` admits any earlier body node. It does not enforce the “active” wording in some error messages. Consequently active-only filtering is **not a semantics-preserving production rule**. It is explicitly named `active_counterfactual`, kept out of defaults, and cannot justify dropping historical entities even when it happens to preserve all GT in this sample.

The safe diagnostic `owner` mask starts with the full bank and, after the first selected EDGE, retains candidates of that decoded owner. GT-prefix uses its already observed GT prefix; predicted-prefix uses its actual first prediction. No future GT owner or target cardinality enters inference. Exact indices and keys remain in the immutable full bank and excluded scores become `-inf`. Other roles retain their original banks. A wrong first owner can still trap the trajectory, so this is not automatically promoted.

The stress banks and owner-sized subsets are recorded individually: 10,476→483 and 20,445→840 are the historical extremes; 96→36 and 428→88 are the smaller failures. Those smaller owner banks do not imply better within-owner ordering. At the first decision, a semantics-preserving eligible bank is still the full bank unless an owner has already been decoded. GT-owner counts in the audit are ceilings/diagnostics, never an inference input.

Owner routing cannot reorder candidates within an owner if it merely adds an owner-level score or masks other owners. The observed 100% owner accuracy and unchanged subset-selection results argue against investing this sprint in another Body head or complete hierarchical decoder. The next useful tests are learning-based within-body discrimination and feedback robustness. Existing graph context is a reasonable candidate for those tests; its usefulness is unproven.

**GNN readiness versus learning evidence**

A CPU Native audit used real bank-96 topology, checkpoint Native/owner weights, and a fixed synthetic query. It checked 96 EDGE keys, 38 FACE keys, 96 adjacency pairs, unique key alignment and matching owners at both incident faces. G0 had zero graph gradients and zero graph updates. Both G1 and G2 had **56/56 nonzero graph gradients, 56/56 actual parameter changes, and Adam state step 1 for all intended tensors**. This is stronger than connectivity alone but is still **not a Qwen learning/accuracy experiment**.

The maximum initial score perturbation was 0.27229 at scale 0.1 and 0.02743 at 0.01. G2 is justified as a smaller nonzero perturbation from previously untrained graph outputs; unlike a zero gate, it does not block their initial gradients. No new GNN parameters, geometry features or adjacency producer were added. The graph remains an owner-aware scoring residual with the existing raw pointer feedback preserved. EDGE Hit@1/5, Recall@10, large-bank ranking, set recall/exact and single-pointer regression after GNN learning remain pending Session 1. **Keep GNN OFF until that comparison.**

**High-cardinality shortcut evidence**

Within the selected primary cohort's EDGE lists (excluding the separate stress rows), exact `ALL_EDGES_OF_BODY` patterns occurred as follows:

| Source | Exact all-edges lists / examined EDGE lists | Operation family |
|---|---:|---|
| Zero2CAD | 4 / 40 | Chamfer |
| CadQuarry | 0 / 22 | None in this sample |
| CADEvolve | 22 / 45 | Fillet |

These 26 lists contain 363 pointer decisions. A hypothetical one-owner selector would replace those with 26 owner decisions, eliminating 337 pointer decisions (92.8% within matching lists). This is **not** a measured Qwen token reduction or a whole-dataset frequency estimate. The 163-record EDGE-enriched audit is not sufficient to approve new grammar. CADEvolve's sample is promising enough to request a cheap metadata tally during the coordinated L4/L5 pass.

Execution must expand the chosen owner version to its exact snapshot EDGE CandidateKeys, including legal historical owners, and pass the same edge set to the existing executor. Tangent-chain propagation, edge ordering independence, degenerate edges and paired Chamfer semantics still require explicit treatment. Production changes would include grammar, emitter/parser, selector expansion, teacher labels, logical source maps and position-bound proofs. None was implemented in this sprint.

**Bounded full free-running termination**

Two real-checkpoint continuations started from committed CAD prefixes. The model predicted its own new operation, list length, numeric values, remaining grammar and pointers. Each had a 512-atom action bound, one-action continuation bound and 180-second timeout; neither used future GT list cardinality.

| Prefix / expected next action | Generated continuation | Unique selections / duplicates | Executor outcome |
|---|---|---:|---|
| sample-23003, 3 actions / Chamfer with 36 edges | Fillet with 8 edges; model chose `<lv>` to end selection and later `<es>` | 8 / 0 | OCC `StdFail_NotDone`; predicted radius was negative |
| sample-11628, 5 actions / Chamfer with 12 edges | Boolean UNION, then `<es>` | 2 BODY selections / 0 role-local repeats | Action committed; generated operation differs from target |

Live grammar/binding accepted the emitted role transitions. The first case establishes autonomous termination of one EDGE list; it does not establish correct list cardinality, correct numeric output or executable target geometry. The second demonstrates a valid commit of the wrong operation. Correct target-operation/output success is **0/2**; the EDGE-list termination sample is **n=1**. The one-action bound after the Boolean commit is not a test of whole-program `<em>` prediction. **Pointer A remains incompletely validated end to end.** Saved live traces and exported partial outputs are retained in the experiment directory.

**Final mechanism decision and production handoff**

- **Confirmed improvement:** retain A's role-local no-repeat mechanism, supported by the prior controlled 113→0 duplicates and 28.70%→68.95% macro set recall. New full-bank trajectories also retain unique selections, but their fixed counts do not validate stopping.
- **Positive early trend:** same-owner masking makes the all-483 case exact; the all-edges selector pattern has meaningful CADEvolve coverage in this enriched sample. Neither is a generalization or grammar-production approval.
- **No improvement:** same-owner and active-only counterfactual filtering do not improve the bank-96, bank-428 or bank-20,445 subset failures. The previous combined A+ probe did not improve held-out accuracy.
- **Insufficient evidence/sample size:** independent random ordering, BCE versus softmax accuracy, GNN learning, Qwen3.5 transfer, long-list generalization and fully correct free-running execution.

Use P1 as the provisional next-run baseline. Keep remaining-set loss, random ordering and GNN off until the unified controlled comparison supports a promotion without single-pointer regression. Do not globally remove history, truncate banks, add a full Set Decoder, create a new hierarchy or introduce all-edges grammar now. The final Qwen3.5 Mixed500K decision remains open, with the exact missing dependency and proposed launch contract in `SESSION1-HANDOFF.md` and the budget in `config/pointer_pre500k/experiment.json`.

**Code, validation and artifact provenance**

Implementation: configurable stable remaining-set softmax in `selection.py`; training/public-loss/CLI/checkpoint plumbing; independent teacher RNG; optional diagnostic eligibility masks; consistent Native precision and per-action bank reuse during pointer decoding; bounded three-source cohort preparation and stress supplementation; objective/GNN/Native audits; controlled runner requiring the unified Session 1 factory; full live free-running probe; portable report generation. Defaults remain the existing choices; the research runner explicitly enables A.

Focused regression: **65 passed**, covering selection, objective numerics, v0.6 consumer/inference, Batch2/DDP, owner context and categorical parity. After adding explicit historical-owner and masked-softmax tests, the focused objective suite passed 8/8 (six overlap the earlier suite; 67 distinct tests passed in total). Three-source saved-Native smoke: 3/3 passed. All 1,088 selected image locators passed the corrected root-confinement check. The new controlled Qwen3.5 runner is syntax-checked and prepared, not GPU-trained or integration-validated. The CPU GNN audit performed two structural optimizer steps; these are not Qwen effective learning updates. The first CPU audit hit a BatchNorm buffer-restore/backward version error; the second kept buffers stable through backward and passed. Logs from both invocations remain.

Experiment root: `/mnt/afs/L202500475/experiments/pointer-pre500k-20261102/`. The cohort contains exact record/action manifests and local staged assets; direct certified data remain unchanged. `legacy-diagnosis-02` supersedes the Native-precision-confounded first run. The first new-bank invocation stopped on local image symlinks rejected by the existing manifest confinement check; exact image bytes were subsequently copied inside the isolated cohort and the corrected invocation retained separately. No failures are counted as accuracy results. `legacy-freegen-01` contains live CAD traces. `objective-numerics.json`, `gnn-cpu-audit.json`, `bank-audit.json` and `measured-results.json` distinguish numerical, structural and accuracy evidence.

Development is on `research/pointer-pre500k-session3-20261102`, based on `a06c122`, in `/mnt/afs/L202500475/Pointer-CAD-pointer-pre500k-20261102`. The original Pointer branch/worktree, frozen Train8K/Train500K artifacts and three-source certified outputs are preserved. No collaborator storage was accessed and no ACP job was submitted. The final response supplies the commit containing this report and code.

The repository Knowledge Vault path `/Users/wyyyy/Documents/Obsidian Vault` and its consult-vault workflow were unavailable in this CCI; the full implementation report and local CRS/source evidence were used instead.
