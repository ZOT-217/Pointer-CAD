# B4 Pilot128 EDGE error analysis

**Publication update, 2026-10-19:** the recommended continuation and the later
B4-E2 owner-context experiment both have completed saved results. See the
[current research status](../stage-one-status.md). The baseline analysis below
is historical; its hypotheses are not claims that either later experiment
was still pending at publication.

## Executive diagnosis

Pilot128 learned an EDGE signal, but ordinary unique EDGE reached only 104/578 on the fixed train subset and 76/588 on validation under E1. The 604 validation slots outside `ordinary_unique_EDGE` comprise 531 with an exact raw-feature peer and 73 raw-unique targets in selection lists of at least 32. Three inspected duplicate targets have identical regular-edge input arrays across current and historical body versions; the native pointer path contains no owner/history signal to separate those inputs, although final learned Key tensors were not saved. Ambiguity still does not explain the whole result: 478/531 raw-peer targets are below inclusive top-1, and raw-unique targets also fail within and across bodies. No CandidateBank/indexing defect is demonstrated by the saved metadata and focused source inspection. Validation EDGE strict accuracy falls from 59/275 for banks 9–32 to 1/375 above 128, while train accuracy remains low and both accuracy curves flatten late. The original cosine schedule reaches zero learning rate at step 622, so this plateau does not establish convergence under a continued nonzero learning rate. Recommend A: one bounded additional epoch at an explicitly nonzero learning rate, unchanged CE/architecture/E1, judging fit on the ordinary subset separately from the demonstrated historical-alias limitation.

## 1. Definition and composition of the EDGE split

The implementation is in `scripts/train_pointer_v05_scaleup.py:112-135,191-216`.
For an EDGE slot, `feature_peers` maps each CandidateKey through `brep.alignment()` and compares the aligned raw `face_features`, `edge_features` or `loose_edge_features` with `np.array_equal`. This is an exact raw-array peer test. It does not test learned Key equality, topology-semantic equivalence, owner uniqueness or history uniqueness.

`ordinary_unique_EDGE` is added only when all of the following hold:

1. The pointer kind is `EDGE`.
2. The operation is `FilletFeature` or `ChamferFeature`.
3. The normalized source field list (digits replaced by `[]`) has at most 31 targets in that action.
4. The CandidateBank has more than one candidate.
5. `feature_peers` finds no other candidate with an exactly equal aligned raw feature array.

On the fixed validation examples, all 1,192 evaluated EDGE slots are finishing-operation targets with banks larger than one. Consequently, the complement is caused by raw peers and/or the list-length cutoff rather than by a non-finishing operation or a singleton bank.

### Validation composition

| Existing evaluator category | Slots | Strict top-1 | Interpretation |
|---|---:|---:|---|
| All EDGE | 1,192 | 78 (6.5%) | E1 fixed evaluation |
| Raw-feature duplicate (`EDGE/identity:duplicate`) | 531 | 0 (0.0%) | At least one exact raw-array peer |
| Raw-feature unique (`EDGE/identity:unique`) | 661 | 78 (11.8%) | No detected raw-array peer |
| `ordinary_unique_EDGE` | 588 | 76 (12.9%) | Raw unique, list ≤31, bank >1 |
| Complement of ordinary unique | 604 | 2 (0.33%) | 531 raw-peer slots plus 73 unique long-list slots |

The 73 additional complement slots are `raw-feature unique` with list count `32+` (`661 - 588`). Of the complement, 87.9% are raw peers and 12.1% are unique long-list slots. The list `32+` bucket contains 180 slots in total: 107 are also raw-feature duplicates and 73 are raw-feature unique. Thus the categories overlap; the 604 complement is not 531 + 180. The cutoff does not certify an invalid/ambiguous label: the 73 unique long-list slots include valid supervised tasks. No stored category partitions the 531 peer slots by current/historical ownership, topology equivalence, or final Key equality; the small inspection below establishes historical aliases in specific cases only. Also, `feature_peers` returns an empty list if alignment is absent, so “unique” means no detected peer, not a general uniqueness certificate (the accepted certified path separately checks alignment).

Strict and inclusive use the **same complete scored bank and single GT index**, with no owner-only mask, historical exclusion, or alternative-positive expansion. In `models/crs_pointercad/fixed_eval_v05.py:7-22`, strict requires the GT to be the sole maximum; inclusive permits an exact equal-logit tie (`==`, no tolerance). Tie-aware MRR averages reciprocal ranks across the GT's equal-score block. Certified banks explicitly include historical rows and reject legacy decoder filtering (`models/crs_pointercad/candidates.py:76-89,169-175`). Thus inclusive is a tie metric, not a geometric-equivalence metric.

The final validation fields are in `pilot128/metrics.jsonl`, final `phase: "fixed_eval"`, `global_step: 622`, with `model_mode: "eval_uvnet_bn_batch_stats"`. The ordinary group has `inclusive_top1 == strict_top1 == 76`, mean GT-versus-best-wrong margin `-1.324053`, tie-aware MRR `0.242677`, and wrong-owner top-1 `112/588`. Raw duplicates have 53 inclusive top-1 ties but no strict successes, MRR `0.112451`, and 184 wrong-owner predictions. The full EDGE group has 131 inclusive top-1, MRR `0.174487`, and 308 wrong-owner predictions. The ordinary group’s `matched_uniform_random_top1_expectation` is `0.040893`; its 12.9% strict result is above that variable-bank random expectation but remains poor.

### Candidate-set stratification

These are the existing validation groups, not a new evaluation:

| EDGE bank size | Slots | Strict | Stored uniform-random expectation |
|---|---:|---:|---:|
| 1–8 | 23 | 5 (21.7%) | 19.6% |
| 9–32 | 275 | 59 (21.5%) | 5.7% |
| 33–128 | 519 | 13 (2.5%) | 1.8% |
| >128 | 375 | 1 (0.3%) | 0.4% |

| EDGE list count | Slots | Strict | Stored uniform-random expectation |
|---|---:|---:|---:|
| 1 | 8 | 3 (37.5%) | 8.8% |
| 2–7 | 206 | 42 (20.4%) | 5.5% |
| 8–31 | 798 | 31 (3.9%) | 2.2% |
| 32+ | 180 | 2 (1.1%) | 0.8% |

The large-bank falloff is the clearest difficulty signal. Operation family groups are available (`family:ChamferFeature` 51/900 and `family:FilletFeature` 27/293), but those groups include all pointer kinds in the selected actions and are therefore not used as an EDGE-only operation cross-tab.

## 2. Training dynamics

The fixed metrics use `mean_action_loss` and the `groups` fields in `metrics.jsonl`; these are E1 model-evaluation values, not the per-optimizer-block training loss. Fixed evaluation selects at most two actions per record: 251 train actions and 254 validation actions, versus 2,487 actions per training epoch (`fixed_examples`, `scripts/train_pointer_v05_scaleup.py:81-109`; `phase:startup`). These train denominators describe the fixed train subset, not every training target.

| Fixed step | Train loss | Val loss | Train EDGE | Val EDGE | Train ordinary | Val ordinary |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 13.2810 | 13.2505 | 16/1100 | 16/1192 | 15/578 | 14/588 |
| 100 | 4.7274 | 4.6603 | 72/1100 | 59/1192 | 72/578 | 57/588 |
| 200 | 4.1081 | 4.1424 | 87/1100 | 67/1192 | 86/578 | 66/588 |
| 300 | 4.1225 | 4.2673 | 92/1100 | 75/1192 | 91/578 | 72/588 |
| 311 | 4.2800 | 4.3884 | 96/1100 | 73/1192 | 94/578 | 71/588 |
| 400 | 3.6084 | 3.8883 | 105/1100 | 79/1192 | 103/578 | 77/588 |
| 500 | 3.4620 | 3.6985 | 104/1100 | 77/1192 | 102/578 | 75/588 |
| 600 | 3.4173 | 3.6536 | 105/1100 | 78/1192 | 103/578 | 76/588 |
| 622 | 3.4175 | 3.6545 | 106/1100 | 78/1192 | 104/578 | 76/588 |

Additional trajectory, written as **train / validation**; all entries are correct counts with fixed denominators shown in the headers:

| Step | ALL strict (1371 / 1469) | ALL inclusive (1371 / 1469) | EDGE inclusive (1100 / 1192) | Complement strict (522 / 604) | FACE strict (72 / 69) | BODY strict (178 / 185) | PROFILE strict (20 / 20) | Ordinary mean margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 74 / 78 | 84 / 93 | 26 / 29 | 1 / 2 | 2 / 5 | 40 / 40 | 15 / 14 | −1.985 / −1.936 |
| 100 | 193 / 191 | 232 / 222 | 102 / 86 | 0 / 2 | 25 / 29 | 82 / 87 | 13 / 13 | −1.329 / −1.481 |
| 200 | 219 / 202 | 279 / 262 | 139 / 124 | 1 / 1 | 26 / 30 | 90 / 86 | 15 / 16 | −1.251 / −1.558 |
| 300 | 213 / 203 | 281 / 259 | 147 / 124 | 1 / 3 | 27 / 29 | 80 / 83 | 13 / 13 | −1.185 / −1.394 |
| 311 | 212 / 201 | 279 / 256 | 150 / 122 | 2 / 2 | 23 / 29 | 79 / 81 | 13 / 15 | −1.204 / −1.420 |
| 400 | 240 / 221 | 315 / 274 | 167 / 130 | 2 / 2 | 28 / 34 | 91 / 88 | 15 / 17 | −1.098 / −1.456 |
| 500 | 238 / 219 | 313 / 274 | 166 / 127 | 2 / 2 | 29 / 34 | 89 / 89 | 15 / 16 | −0.999 / −1.335 |
| 600 | 238 / 220 | 315 / 276 | 170 / 131 | 2 / 2 | 26 / 33 | 91 / 90 | 15 / 16 | −0.980 / −1.325 |
| 622 | 243 / 219 | 321 / 277 | 172 / 131 | 2 / 2 | 30 / 33 | 91 / 90 | 15 / 15 | −0.981 / −1.324 |

Ordinary inclusive equals strict at every recorded point. Final complement inclusive is 68/522 train and 55/604 validation. ALL also includes SKETCH_REFERENCE (1/1 train, 3/3 validation at the final point).

Loss drops sharply early, rises around the epoch boundary, then declines; from step 400 to 622 train/validation loss falls 3.6084→3.4175 / 3.8883→3.6545 while ordinary accuracy changes only 103→104 / 77→76. The final 22 steps are flat. Aggregate action loss includes grammar/numeric terms, so its decrease is not an EDGE CE convergence measurement. The 18.0% train ordinary score supports incomplete fit; the train/validation gap also supports generalization difficulty. Neither proves a unique cause. `CosineAnnealingLR(T_max=622)` with default zero `eta_min` (`scripts/train_pointer_v05_scaleup.py:302-303`; stage limits in `config/pointer_v05_scaleup_acp.sh:22-23`) gives approximately 28.3% of initial LR at step 400 and zero at 622; late flattening is confounded by annealing.

Final type comparison against the stored mean of **per-slot** `1 / bank_size`:

| Type | Train strict / matched random | Validation strict / matched random |
|---|---:|---:|
| EDGE | 9.6% / 2.55% | 6.5% / 2.60% |
| BODY | 51.1% / 17.94% | 48.6% / 18.70% |
| FACE | 41.7% / 7.81% | 47.8% / 8.48% |
| PROFILE | 75.0% / 64.84% | 75.0% / 77.50% |

BODY/FACE exceed their own random baselines substantially; PROFILE's high raw accuracy is largely consistent with easy/small banks and is already 15/20 train at initialization. EDGE difficulty is partly bank-size related, but these marginal strata do not isolate size from duplicate/history/list effects. None uses `1 / mean(bank_size)` as the random baseline.

The run began from fresh initialization, recorded an exact resume at step 346 (`phase: "resume_state", status: "EXACT"`), and ended at 622 optimizer steps. The final fixed checkpoint is `pilot128/step-00000622.pt`.

## 3. Representation, learning path and target alignment

### Candidate representation

`models/crs_pointercad/candidates.py:17-63` rejects duplicate external CandidateKeys and preserves explicit bank order. For certified B-Rep rows, `:169-203` enumerates the saved execution-local order. `models/crs_pointercad/encoders.py:65-79` shows that FACE/EDGE candidates use `NativePointerEncoder`: the candidate embedding is the saved/native 128-D UV-Net tensor, and the encoder ignores metadata such as owner, history and local index. `models/crs_pointercad/heads.py:37-45` L2-normalizes the query and candidate embeddings and scores them with a learned typed temperature.

The native path in `models/brep_embed.py:499-525` obtains curve features, applies reverse-edge `edge_fuse`, and returns the pointer tensor **taken before graph message passing**. `models/crs_pointercad/model.py:202-239,314-327` maps rows back to CandidateKeys and checks counts. `PreparedBRep.to_dgl` (`models/crs_pointercad/brep_bridge.py:109-121`) creates reverse edges with `copy_edata=True`; `Fuse.forward` (`models/brep_embed.py:122-127`) adds the encoded edge to its reverse and applies a shared FC/BN. Reverse-edge fusion therefore does not supply different incident-face or owner information on this prepared path. Therefore:

- Distinct supervised indices cannot have identical external Keys; the bank rejects that case.
- Distinct Keys can have exactly equal raw source arrays, and strict single-positive CE still treats one target index as positive and the other index as a negative.
- For two equal regular-edge arrays in the same prepared state, the curve encoder receives equal rows, copied reverse rows are equal too, and the shared fusion has no candidate-specific identity input. This is a structural inability to distinguish those inputs under deterministic E1; changing the query cannot add information missing from both candidates. Equal loose-edge rows in the same loose-encoder call have the analogous issue. A regular/loose peer pair need not follow the same transform/BN population, so raw equality alone is insufficient across those paths.
- Post-fusion learned Key tensors were not saved or recomputed here: **their numerical equality is not a measured result**. Saved equal-score counts directly establish logit ties, without identifying every tied candidate. The structural argument and observed raw arrays should not be reported as a new measurement of learned-vector equality.
- Owner/local-index identity survives the bank mapping, but no explicit owner/history feature is injected into `NativePointerEncoder`. Location differences can survive through the raw geometry arrays; query and image/state context supply conditioning shared by the scored candidates.

Location differences represented in the 32×12 source arrays can in principle be distinguished by the curve encoder; small geometric differences can still be difficult to learn. Raw-unique does not prove final embedding uniqueness. Candidate order stacks vectors but supplies no index feature to dot-product scoring, so unique external identities alone cannot separate equal model inputs. The three inspected raw-peer targets below all have same-path historical peers, establishing a concrete identity omission for those cases; the artifacts do not establish the affected fraction of all 531 slots.

### Pointer gradients and alignment

The optimizer records at steps 346 and 622 show nonzero **total action-loss** gradients for `brep.curv_encoder`, `brep.edge_fuse`, `brep.surf_encoder`, `query_heads.queries`, `query_heads.log_tau`, `feedback.projections`, and `language_lora`. Source inspection connects differentiable pointer CE to these components; the logged gradients do not isolate each loss term. `brep.graph_encoder`, `brep.crv_decoder` and `brep.output_fuse` have zero gradients, consistent with pointer vectors bypassing graph/output decoding; `models/crs_pointercad/model.py:499-546` uses teacher-selected feedback before scoring. These observations argue against a disconnected learning path, without proving sufficient optimization or correct geometric discrimination.

The certified alignment contract in `models/crs_pointercad/native_v05.py:166-209` covers execution/state/view identity, index, CandidateKey and Native payload association. Published B3 mode trusts that accepted proof rather than rerunning its full verification (`native_v05.py:399-400`); runtime still checks saved bank order (`:402-410`), and `models/crs_pointercad/training_v05.py:135-159` checks action-state identity, ordered keys, target index and the scored bank before CE. The few inspected overlays agree with their target CandidateKey, source selection and saved state. No concrete indexing defect is demonstrated; this is bounded evidence, not an independent recertification of every label. CE retains one positive index and treats other equivalent indices as negatives; that is the accepted objective, not a new target-remapping bug.

## 4. Representative stored validation cases

Pilot evaluation stores `candidate_logits: null` and appends only non-strict examples up to 64 (`scripts/train_pointer_v05_scaleup.py:231-237`). The following are observed errors from final validation `error_examples`, except the last structural example; no stored successful ordinary EDGE example is available. All are `ChamferFeature` and all inspected action indices equal the Native snapshot step (offset zero). Key notation `body_suffix:local_EDGE_index` abbreviates `{"owner":"body_000010","kind":"EDGE","local_index":14}` as `10:14`; full external identity also retains the record/execution context.

| Record/action/slot | Bank | GT → predicted index | GT → predicted EDGE key | Raw peer | GT rank / margin | What it shows |
|---|---:|---|---|---|---|---|
| `sample-00014` / 17 / 0 | 90 | 14 → 0 | `10:14` → `10:0` | yes, 3 historical peers | 24–27 / −2.560 | Wrong edge within the current body, plus identical historical inputs. |
| `sample-00014` / 17 / 1 | 90 | 5 → 58 | `10:5` → `4:1` | yes, 3 historical peers | 68–71 / −2.540 | Wrong historical body; prediction is not one of the raw peers. |
| `sample-00088` / 23 / 1 | 96 | 32 → 32 | `12:32` → `12:32` | yes, 3 historical peers | 1–4 / 0.000 | GT chosen by argmax but four equal top scores; inclusive only. |
| `sample-00088` / 23 / 5 | 96 | 26 → 91 | `12:26` → `10:1` | no | 75 / −3.267 | Raw-unique loose EDGE, wrong historical body. |
| `sample-00226` / 2 / 2 | 18 | 2 → 13 | `1:2` → `1:13` | no | 13 / −1.900 | Ordinary, nonduplicate within-body ranking failure. |
| `sample-00358` / 3 / 2 | 24 | 11 → 23 | `2:11` → `1:11` | no | 2 / −0.011 | Ordinary near miss, current → historical body. |
| `sample-02434` / 3 / 0 | 57 | GT 2; prediction unavailable | GT `2:2` | unavailable | unavailable | 39 EDGE slots; long-list structure, not a measured failure. |

Only three saved Native packs were opened for bounded, CPU-only array/state inspection: `sample-00014` snapshot 17, `sample-00088` snapshot 23, and `sample-00358` snapshot 3. No graph encoding, replay, hashing or model inference was performed. In the first case, regular-edge GT `10:14` exactly equals bank indices 32/53/80 (`1:14`, `3:14`, `7:14`); GT `10:5` equals indices 23/44/71 (`1:5`, `3:5`, `7:5`). In the second, regular-edge GT `12:32` equals indices 44/56/68 (`1:8`, `2:8`, `3:8`). All these peers are historical owners in the saved state; their arrays have shape 32×12 and pass `np.array_equal`. These are candidate identity distinctions with identical raw geometry inputs, not duplicate external CandidateKeys. The precise top-tie members cannot be recovered from the saved summary alone.

For `sample-00088` slot 5, the proof maps GT to `loose_edge_features[2]` in block `00000014`; this is a distinct native path, not an indexing mismatch. In `sample-00358`, the raw-unique current-body GT and historical-body prediction have the same local index 11 but different owners, illustrating why local index alone is not candidate identity. Saved source selection IDs (`selection_000010`, `selection_000021`, `selection_000004` respectively for the first, third and sixth rows), target CandidateKeys, proof bank indices and payload row keys agree in the inspected metadata.

The stored errors are capped and ordered by record; they cannot estimate failure rates within a record or substitute for a full prediction dump. No raw-feature uniqueness guarantee is silently promoted to a semantic-equivalence judgment.

## 5. Ranked causes

| Rank / status | Hypothesis and supporting evidence | Limits / contradictory evidence | Actionability |
|---|---|---|---|
| 1 — supported | Incomplete optimization of distinguishable EDGE: fixed train ordinary only 104/578; margin improves −1.985→−0.981; annealing reaches LR zero. | Accuracy is flat after 400; two epochs cannot distinguish insufficient optimization from a representation bottleneck; action loss mixes objectives. | One bounded nonzero-LR continuation tests this directly. |
| 2 — confirmed locally | Missing candidate identity for historical raw aliases: three inspected GTs have identical same-path inputs across versions; owner/history is not injected into EDGE keys; strict duplicate 0/531. | No learned-vector equality measurement or complete same-path/historical breakdown of 531; 478/531 are below inclusive top-1 too. | A later identity correction has concrete motivation, but cannot alone explain ordinary errors. |
| 3 — supported association | Large banks/long lists and genuine ranking difficulty: 1/375 above bank 128; raw-unique errors occur within and across bodies. | Size, duplicates, history and list length are confounded; no saved within-body candidate-count stratum. | Keep these existing strata when judging continuation; raw accuracy alone is misleading. |
| 4 — supported, incomplete | Generalization gap: ordinary train 18.0% versus validation 12.9%. | Train itself is poorly fit; generalization cannot be the only cause. | Train512 is premature as the next diagnostic. |
| 5 — unsupported | CandidateBank/index corruption. | Sample metadata agrees; runtime verifies ordered scored keys and target index. Existing proof checks are not a new recertification. | No bug fix proposed. |

No evidence supports changing target semantics, removing historical candidates, or replacing single-positive CE in this task. A topology/context limitation for raw-unique edges remains plausible but is not demonstrated by accuracy alone.

## 6. Answers and next experiment

**Q1. Actual composition of the 604 complement:** 531 slots have an exact raw aligned-feature peer; the remaining 73 are raw-feature unique but have list count `32+`. Of the 180 long-list slots, 107 overlap the raw-peer group and 73 are unique. A complete historical/topology/path partition is unavailable; the three inspected duplicate GTs specifically have regular-edge historical aliases.

**Q2. Ambiguity versus incorrect grounding:** exactly 53/1,114 strict EDGE failures (4.8%) become inclusive successes; the other 1,061 are below top-1 even under the tie rule. A larger unavoidable identity-ambiguity fraction is plausible and locally supported by identical historical inputs, but cannot be quantified from these aggregates. There are 512/588 ordinary unique failures plus 71/73 unique long-list failures without detected exact raw peers; these demonstrate failures beyond the duplicate category, although raw uniqueness alone does not prove perfect representational distinguishability.

**Q3. Alignment defect:** no concrete defect is supported. The exact target index and CandidateKey are checked against the certified state and scored bank before CE; a new bug claim would require evidence not present in these artifacts.

**Q4. Continue Pilot128, Train512, or change representation:** first continue Pilot128 for a bounded fit test on ordinary EDGE. The local alias limitation already motivates a future representation/identity correction, but such a correction does not address the 512 ordinary failures by itself. Train512 would confound fitting capacity with more data before resolving the current poor fit. Option D is unnecessary: existing rankings and a few raw-input examples establish both structural aliasing and genuine ranking difficulty without another evaluation run.

**Q5. One next GPU experiment:** choose **A — continue from `step-00000622.pt` for exactly one additional epoch (311 optimizer steps, final step 933; 2,487 actions, accumulation 8), retaining optimizer moments, unchanged architecture/CE/data and E1 evaluation**. Use an explicit constant LR `2.5e-5` for that continuation (close to the original LR near step 400), rather than carrying forward zero LR. Evaluate the same fixed train/validation actions at continuation start, +100, +200 and +311. At the accepted active rate this is approximately 30 minutes on H100, plus startup/evaluation overhead; external ACP restart delays are excluded.

Predeclare a practical positive signal as at least +5 percentage points in fixed train ordinary strict accuracy (≥133/578, versus 104/578) together with improved mean margin. A matching validation gain (e.g. ≥94/588, +3 points from 76/588) supports optimization headroom benefiting validation; train improvement without validation improvement supports a generalization limit. If both counts stay within about 2 points of baseline and margins remain flat despite nonzero LR, prefer a minimal candidate identity/context experiment next. These are experiment decision thresholds, not statistical generalization guarantees. Duplicate strict accuracy may remain near zero despite useful ordinary gains and must not veto that diagnosis.

This is a proposed continuation experiment, **not a command supported by the current launcher**: it exits as complete at 622, and `legacy.resume` requires exact metadata, including epochs/max_steps/source (`scripts/train_provisional_v2_vlm.py:286-289`). An explicit continuation configuration must preserve the original checkpoint and declare the changed budget/LR; do not bypass identity checks or overwrite the original run. No continuation support, model change, GPU execution or new evaluation was implemented here.

## Sources

- Metrics and checkpoints: `/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/pilot128/metrics.jsonl` and `step-00000622.pt`.
- Fixed evaluator and ordinary/duplicate definitions: `scripts/train_pointer_v05_scaleup.py:112-250`.
- Candidate bank and native EDGE encoding: `models/crs_pointercad/candidates.py:17-63,169-208`, `models/crs_pointercad/encoders.py:65-79`, `models/brep_embed.py:499-525`, `models/crs_pointercad/heads.py:37-45`.
- Reverse copying/fusion and native inputs: `models/crs_pointercad/brep_bridge.py:109-121,278-344`, `models/brep_embed.py:117-127,159-170`; fixed ranking semantics: `models/crs_pointercad/fixed_eval_v05.py:7-22`.
- Certified target/bank alignment: `models/crs_pointercad/native_v05.py:166-209,402-410` and `models/crs_pointercad/training_v05.py:135-159`.
- Overlay examples under `outputs/pointer-v05-scaleup-data-20261016/releases/`: `shard-18/overlays/{abc11a2dad0dd8775384,a30eabde9f1dae8c36bf,eec852dbd759d2adde68}.json`, `shard-17/overlays/{34150be38e674758f16f,6c38d8f34936dbb7901d}.json`; fields `supervision.pointer_targets`, `candidate_banks`, `pointer_associations[].proof.native`, and `canonical_uses`.
- Inspected Native inputs: `/mnt/afs/L202500475/cadquery2crs-native-v2-certified-9k/outputs/native-v2-certified-9k-v3/records/{abc11a2dad0dd8775384,a30eabde9f1dae8c36bf,eec852dbd759d2adde68}/record.pack`; only the cited `step-000017`, `step-000023`, `step-000003` state/view JSON and their existing owner payload arrays were read. Index/anchors: `config/pointer_v05_scaleup/index.json`, `anchors/shard-{17,18}.json`.

Scope: read-only metrics/source/selected-metadata analysis; no checkpoint loading or GPU execution, no data certification or generated receipts, no new diagnostic code/tests. The repository's optional historical vault index was unavailable at its configured local path; conclusions rely on the cited experiment artifacts.
