**Pointer A/A+ implementation and bounded checkpoint validation — 2026-11-02**

Implemented on `feature/pointer-aa-selection-20261102`, based on frozen training revision `43c55ab`, in `/mnt/afs/L202500475/Pointer-CAD-pointer-aa-20261102`. No full 500K training, dataset writes, Native regeneration, OCC replay, corpus authentication, or full checkpoint evaluation was performed. The old temporary audit was absent; its supplied findings were used as historical evidence, not remeasured results.

A passed the identity/masking checks and real checkpoint predicted-feedback smoke. A+ passed gradient and micro-learning checks. **A+ generalization is not established, and a small held-out single-pointer regression remains.** Free grammar termination with the real checkpoint was not evaluated in this probe. The implementation keeps existing grammar termination and fails explicitly if a decoder insists on selecting after exhausting a unique bank; it never uses a GT count to mask or terminate.

**Implementation and entry points**

| File | Change / entry point |
|---|---|
| `models/crs_pointercad/selection.py` | `SelectionRole`, `SelectionState`, `selection_role`, `teacher_order`, `teacher_masks`, `remaining_set_loss`, `configure_pointer` |
| `models/crs_pointercad/model.py` | Training masks in `forward_ragged`; actual predicted-history masks in `inference_pointer_decode`; generic `training_loss` honors A/A+; optional GNN scoring; feedback preserved |
| `models/crs_pointercad/training_v05.py` | Verified source targets → online logical specs/labels; consumes actual randomized forward specs; batched output slicing preserves each example's specs |
| `models/crs_pointercad/inference_v06.py` | `ModelPredictorV06.pointer` masks using generated operation/grammar role; resets SelectionState in `start_action` |
| `models/brep_embed.py` | Optional `return_pointer_context=True` exposes existing 128-D GNN outputs with identical Native row alignment |
| `scripts/train_pointer_v06_ddp.py` | `--pointer-mode`, `--pointer-random-order`, `--gnn-candidate-context`; checkpoint metadata records changes |
| `scripts/infer_pointer_v06.py` | Restores selection/GNN configuration; `--pointer-mode P1` enables A on the old checkpoint |
| `scripts/prepare_pointer_selection_probe.py` | Bounded selection from existing overlays, without asset mutation |
| `scripts/probe_pointer_selection.py` | Old checkpoint gradient smoke, real pointer decoding, 50-update micro-overfit, held-out diagnostics |
| `tests/test_pointer_selection.py` | Selection semantics, causal masking, real Native GNN gradient/alignment, cross-source source-map fixtures |
| `tests/fixtures/pointer_selection_cross_source.json` | Small extracts from 3 CadQuarry and 2 CADEvolve records; 12 real actions: 11 Boolean + 1 Chamfer |
| `docs/audits/2026-11-02-pointer-aa/measured-results.json` | Portable measured metrics, gradients, size strata, and per-action decode results |

**State and objective**

`SelectionState` is an action/request-owned object. Scope is `(action_id, list_id, role, kind)`. It stores exact `selected_keys: dict[scope, set[CandidateKey]]` and `selected_rows: dict[scope, list[int]]`. Rows are diagnostic; key membership determines masks even after bank storage reordering. No target set or GT list length is stored in decoder state.

The training forward constructs each slot's mask from its GT prefix before observing that slot's teacher target. The decoder observes its actual prediction after masking and selecting. Unrelated lists and action boundaries cannot share a selected set. All old bank entries and CandidateKeys remain intact: logits are masked with `-inf`, without filtering/reindexing the bank. The selected-row masks are sliced out before BCE to avoid `inf*0`/NaN. Full GT sets are read only by the supervision helper after the forward, never by scoring or inference.

The original mechanisms were read directly in `dataset/dataset.py` (Fillet/Chamfer shuffle) and `metrics/criterion.py` (remaining-source multi-label BCE). This implementation retains their remaining-target semantics. For A+, each unordered set slot uses:

```
R_t = full_GT_keys - observed_GT_prefix
loss = mean( mean(softplus(-positive_logits)),
             mean(softplus( negative_logits)) )
```

Only nonempty classes contribute. Then average across pointer slots, keeping existing action loss weights. Positive and negative means receive equal weight, rather than letting thousands of negatives dominate the original unweighted candidate mean. Single/ordered/paired roles retain single-target categorical CE. A set of cardinality one still has set semantics and uses BCE under A+; semantic single references use CE.

P2 excludes the observed GT prefix from its BCE loss, but leaves decoder scores unmasked. Thus P2 can still produce repeats. P1 uses single-target CE with A's legal mask. P3 uses the same mask and remaining-set BCE. An unchanged old checkpoint does not acquire A+ learning merely by setting a switch.

| Mode | Decoder/train no-repeat (A) | Remaining-set objective (A+) |
|---|---:|---:|
| P0 | Off | Off |
| P1 | On | Off |
| P2 | Off | On |
| P3 | On | On |

`pointer_random_order` is independent. It shuffles only target payloads of complete singleton units within a confirmed unordered list; it carries CandidateKey with the teacher target. Use-site position, feedback boundary, logical slot, and role stay fixed. Pair components, ordered lists, and Boolean target/tool roles are never shuffled. If several flat markers share one unit ID, randomization conservatively leaves that group unchanged until the compiler supplies explicit unit boundaries. Evaluation never randomizes. Checkpoint tensor shapes are unchanged by A/A+.

| Selection role | Identity scope / uniqueness | Loss under A+ | Random ordering |
|---|---|---|---|
| Fillet `edges[i]` | One EDGE set, unique keys | Remaining-set BCE | Yes, singleton logical units |
| EqualDistance Chamfer `input_entities.edges[i]` | One EDGE set, unique keys | Remaining-set BCE | Yes |
| Boolean `target_bodies[i]` | Target list only; unique BODY keys | CE, retain schema order | No |
| Boolean `tool_bodies[i]` | Tool list only; independent of targets | CE, retain schema order | No |
| Single EDGE/FACE/BODY (or PROFILE/reference) | No uniqueness mask | CE | No |
| Ordered references, paths, profiles, sections | Retain order/repeat semantics | CE | No |
| TwoDistances `edge_sides[i].edge` / `.distance_one_face` | Preserve pair unit ID and component; inferred uniqueness disabled | CE | No |

For TwoDistances, the inspected codec/parser did not establish an EDGE-only uniqueness rule. The conservative first version does not independently mask either component. `(E1,F1),(E2,F1),(E3,F2)` remains valid. A future schema-confirmed explicit role may mark the EDGE scope unique without marking FACE unique. This is deliberately not a global FACE or action-wide deduplication policy.

Existing cumulative `feedback_for` is retained. The optional owner-aware-feedback extension was not added. GNN scoring also preserves the original feedback embedding.

**Validation and measured results**

Focused regression suite: 57 passed (`selection`, v06 consumer/inference/Batch2, owner context, categorical objective). After the final public-loss compatibility addition, the selection + Stage2A suite passed 50 tests. The final selection-only suite passed 17 tests, including exact P0 loss/gradient parity with the existing CE objective. These suites overlap; do not sum their counts. All 10 requested selection invariants have direct tests. Additional checks cover bank storage permutation, Qwen position shifts, masked BCE gradients at 20,445 candidates, randomized CandidateKey payloads, repeated-unit safety, real Native GNN alignment, and live decoder exhaustion without a GT count. The real cross-source extracts cover Boolean role separation and Chamfer; paired repeated-FACE coverage is a synthetic schema fixture, not an empirical corpus prevalence claim.

The CCI CUDA device is H100; PyTorch exposed 42,412,802,048 total bytes and 42,098,360,320 initially free bytes. `nvidia-smi` exposed the device name but restricted memory/process fields. There was only one Pointer GPU process. Qwen3.5-2B downloading on the Sketch line was not used or modified.

The 260,285,977-byte step-62502 checkpoint was successfully copied read-only from the explicitly supplied collaborator workspace to `/mnt/afs/L202500475/experiments/pointer-aa-20261102/step-00062502.pt`. Original checkpoint and frozen experiments remain intact. Model: existing Qwen2.5-VL-3B B+ with compatible LoRA/Native/Owner weights.

Only 21 training and 16 development record overlays were examined to select 24 training actions and 64 held-out actions. They include short/medium/long sets, bank sizes up to 904, and single/ordered pointers. The manifest selects bounded actions (at most 96 slots and bank size at most 2,500); **no targets or bank rows were truncated inside an included action**. No full Dev512 was run. The held-out subset is disjoint from micro-training, but this small diagnostic selection is not a generalization benchmark.

Four gradient minibatches used the same representative action and restored Native buffers/RNG; there were no optimizer updates during smoke:

| Mode | GNN context | Pointer loss | Pointer grad norm | Curve encoder grad norm | LoRA grad norm | GNN grad tensors |
|---|---:|---:|---:|---:|---:|---:|
| P0 | Off | 3.279270 | 8.78999 | 7.17108 | 21.13061 | 0 |
| P2 | Off | 1.143577 | 4.17289 | 3.25297 | 10.56068 | 0 |
| P3 | Off | 1.143577 | 4.17289 | 3.25337 | 10.55736 | 0 |
| P3 | On | 1.166108 | 4.37626 | 3.35409 | 10.60839 | 56 |

All gradients and losses were finite; 504 LoRA tensors and the Owner projection received gradients. The four-smoke peak allocation was 8,143,152,128 bytes. P0/P2/P3 times were 0.880/0.505/0.448 seconds; GNN-on was 0.593 seconds on this action. These single minibatch timings are feasibility evidence, not throughput benchmarks. The first invocation failed before any update because cuDNN GRU backward was attempted in eval mode; `run-01/console.log` is preserved. `run-02` used normal training mode and completed.

Real old-checkpoint decoding used fresh scores, KV-prefilled pointer decisions, and **predicted cumulative feedback**. It reused GT grammar/slot positions and full GT list counts only to define this bounded test, not to form masks. It is not frozen-logit top-10 simulation and is not real free grammar termination. There were 8 action/list cases, including 6 EDGE sets (157 pointer slots), one single FACE, and one single PROFILE.

| Mode | EDGE duplicates / 157 | Macro set precision | Macro set recall | Exact sets / 6 | Invalid bank selections |
|---|---:|---:|---:|---:|---:|
| Old P0 | 113 (71.97%) | 72.73% | 28.70% | 1 | 0 |
| Old weights + A (P1) | 0 | 68.95% | 68.95% | 3 | 0 |
| P3 after 50 updates | 0 | 66.67% | 66.67% | 4 | 0 |

The two single-pointer predictions were exactly unchanged by A on old weights. Invalid here means a choice outside the preserved bank or an exhausted masked bank; no OCC execution/geometric validity claim is made.

Selected per-action set recall (P0 → P1 → trained P3):

| Action | Bank / GT list | Set recall |
|---|---|---|
| sample-70647/action97, train Chamfer | 904 / 56 | 12.50% → 80.36% → 100% |
| sample-23003/action3, train Chamfer | 54 / 36 | 13.89% → 100% → 100% |
| sample-11628/action5, train Chamfer | 96 / 12 | 33.33% → 33.33% → **0%** |
| sample-79064/action5, train Chamfer | 30 / 5 | 100% → 100% → 100% |
| sample-04509/action19, held-out Chamfer | 125 / 32 | 12.50% → 100% → 100% |
| sample-37960/action33, held-out Fillet | 428 / 16 | **0% → 0% → 0%** |

Micro-overfit used P3 + randomized unordered teacher targets, the same 24 actions, AdamW lr=1e-4, gradient clipping 1, and exactly 50 optimizer updates. It optimized the pointer loss through the existing trainable model, including LoRA/Native; grammar/numeric loss was not optimized in this diagnostic. GNN context was off. No full epoch of production data was attempted.

| Teacher-forced metric (macro across actions) | Before | After 50 updates |
|---|---:|---:|
| Train mean remaining-set/CE loss | 0.667227 | 0.259994 |
| Train remaining-target Hit@1 | 80.56% | 99.65% |
| Held-out mean remaining-set/CE loss | 0.386928 | 0.385063 |
| Held-out remaining-target Hit@1 | 83.50% | 81.64% |

The trained 56-edge large-bank list reached exact set, and train loss/remaining-hit show learning. The 12-edge regression above proves that good teacher-forced remaining-set scores do not guarantee good predicted-feedback trajectories. This experiment does not justify enabling A+ for production without the following checks.

**Large-bank residuals and GNN feasibility**

Held-out size strata use slot-weighted metrics under A's GT-prefix mask, comparing the same actions before/after micro-updates. Remaining-set Hit@1 accepts any legal remaining target; strict Hit@1 compares the serialized teacher target and is order-sensitive.

| Held-out stratum | Actions / slots | Strict Hit@1 before → after | Remaining Hit@1 before → after |
|---|---:|---:|---:|
| Multi-entity set, bank ≤32 | 9 / 60 | 85.00% → 68.33% | 98.33% → 98.33% |
| Multi-entity set, bank 33–128 | 9 / 119 | 46.22% → 31.93% | 97.48% → 94.12% |
| Multi-entity set, bank >128 | 3 / 22 | 36.36% → 18.18% | **81.82% → 54.55%** |
| Single pointer, bank ≤32 | 18 / 18 | **77.78% → 72.22%** | Same |
| Ordered references, bank ≤32 | 25 / 50 | 82.00% → 86.00% | Same |

There was no held-out single-pointer bank >128 in this bounded sample; the train single FACE at bank 302 stayed wrong under A, then fitted after updates. Do not infer large-bank single-edge retrieval gains from no-repeat. The historical 10,476/20,445-bank failures in the supplied audit were not rerun and remain unresolved. The 20,445-candidate unit test checks BCE scale/gradient balance only, not retrieval accuracy.

The GNN output already exists at `UVNetEmbedder.graph_encoder`: `(crv_emb, srf_emb)`, both 128-D. The old consumer discards graph outputs and scores raw pointer features. The new switch returns graph context using the same reverse-edge deduplication mask and face ordering; `_native_maps` joins it to exact `PreparedBRep.edge_keys/face_keys`. Scoring uses `old_embedding + 0.1 * graph_context`. Loose curves without graph adjacency keep their original embedding. Owner scoring stays in place; `feedback_for` keeps original raw feedback. No new model parameters, architecture, CandidateBank construction, or geometry producer were introduced.

All **56 independent GNN parameters had no Adam state/update at checkpoint62502**, and the old loss produced no gradients for them. The shared `edge_fuse` is already used by the raw encoder and must not be confused with those untrained independent graph parameters. The switch produced 56 finite GNN gradients (combined norm 0.265987), with Native row/feedback alignment tested on a real fixture. It was not trained or evaluated for accuracy. **Keep it off by default.** Evidence supports a small GNN-context learning comparison before main training, because enabling previously untrained weights without updates is not a retrieval fix. Also check the observed GT-prefix vs predicted-prefix discrepancy on the failing bank-96 and bank-428 cases; neither result supports claims of query collapse or CandidateKey corruption.

**Unified L4/L5 and Sketch v2 interface**

Current v0.6 source maps already provide action index, operation at action boundary, `field`, source `slot`, `subposition`, CandidateKey, bank association/index, prediction position and post-span feedback boundary. The online helper recovers the current supported roles without regenerating an overlay. Explicit future metadata is accepted as `source["selection_role"]` and survives into each logical pointer spec.

Recommended optional per-use-site metadata (not a new L0–L3 product):

```json
{
  "logical_slot": ["input_entities.edges[2]", 2],
  "selection_role": {
    "action_id": 16,
    "list_id": "input_entities.edges",
    "role": "edges",
    "kind": "EDGE",
    "semantics": "set",
    "unique": true,
    "unit_id": 2,
    "subposition": null
  }
}
```

Keep the existing `target_candidate` as identity. The runtime spec carries its immutable `teacher_candidate_key`; randomized targets carry this key together with the row, and the model remaps the row from the key. For pairs, preserve one unit ID for the EDGE/FACE pair and distinct component subpositions. For ordered or unknown roles, default to no randomization/no new uniqueness restriction. If the unified compiler cannot certify the semantic unit, leave its order intact.

Sketch v2 may change all absolute positions. The unified compiler must rebind each `(action identity, logical field/slot, subposition, CandidateKey)` to its new prediction position and post-span feedback boundary, then regenerate existing position-bound use-site proofs/source maps once. `SelectionRole` and `SelectionState` contain no Qwen offsets. Do not carry the old `verified_pointer_targets` position map across a Sketch token rewrite. No modification to the Sketch compiler or NumericEncoder was made here.

Merge `selection.py` first; integrate the localized changes in `model.py` (effective specs, masks, output field), `training_v05.py` (metadata and mixed loss), and `inference_v06.py` (live role/state). These three modules, plus the trainer entry point, are potential conflicts with Line 2 and should be merged by logical hunk. `brep_embed.py` is an independent optional GNN change. Do not replace whole files from this worktree over the Sketch worktree. No Line 1 package file was written: its existing CADEvolve tar-offset index was used read-only to seek two archived overlay payloads for fixtures.

**Artifacts, reproduction, and remaining gates**

Local experiment root: `/mnt/afs/L202500475/experiments/pointer-aa-20261102/`.

- `probe/manifest.json`: exact train/held-out actions, bank/list sizes and selection bounds.
- `probe/selection.json`: small manifest referencing existing certified assets.
- `run-01/console.log`: preserved failed gradient-smoke invocation; no optimizer update.
- `run-02/console.log`, `metrics.jsonl`, `results.json`, `summary.json`: complete successful invocation, targeted intermediate checks at updates 24/48, final measurements.
- `run-02/micro.pt`: separate diagnostic model weights after 50 updates. This is a probe artifact, not a production-format resumable training checkpoint. It does not overwrite step62502.

Reproduction from this worktree (use a fresh output directory; logs must be retained):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
/root/miniconda/envs/PointerCAD/bin/python -u scripts/probe_pointer_selection.py \
  --checkpoint /mnt/afs/L202500475/experiments/pointer-aa-20261102/step-00062502.pt \
  --probe /mnt/afs/L202500475/experiments/pointer-aa-20261102/probe \
  --output /mnt/afs/L202500475/experiments/pointer-aa-20261102/NEW-RUN \
  --updates 50 > /mnt/afs/L202500475/experiments/pointer-aa-20261102/NEW-RUN/console.log 2>&1
```

Create `NEW-RUN` first. The probe checks free CUDA memory and never launches ACP. Actual freegen uses the existing `scripts/infer_pointer_v06.py` CLI with `--pointer-mode P1`; no new cardinality head or stop criterion is required.

Before a formal Mixed500K-v2 run:

1. Merge source-map remapping with Sketch v2; verify a handful of new-position paired, Boolean and EDGE-set fixtures. Do one unified L4/L5 compile only after interfaces agree.
2. Decide on A+ using independent held-out evidence: this micro-run has one fewer correct single pointer (14/18 → 13/18), degraded large-bank remaining-hit, and a train predicted-feedback regression. A's zero-repeat mechanism is verified; A+ learned but is not a demonstrated generalization improvement.
3. Run a few true free-grammar list/action termination cases in the integrated decoder. The current real-checkpoint smoke fixes grammar/slot count, though its pointer scores/history are freshly generated.
4. Keep GNN context disabled unless a bounded learning comparison supports it. Forward/backward feasibility alone is not evidence of accuracy gain.
5. Preserve unknown/paired unit order until schema uniqueness and new compiler metadata are explicit. No claim of full-corpus pair coverage or all-edges compression frequency is made.
6. Validate Qwen3.5-2B backbone compatibility in the main integration session. This delivery intentionally validates the existing checkpoint/backbone only.
