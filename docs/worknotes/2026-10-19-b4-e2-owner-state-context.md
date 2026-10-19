# B4-E2: Pilot128 owner / construction-state context

**Results update, 2026-10-19:** an existing run completed 622 updates. Saved
validation reports give ALL strict 291/1469, EDGE strict 148/1192, ordinary
unique EDGE 87/588 and duplicate EDGE strict 59/531. See the
[current research status](../stage-one-status.md) and its compact evidence
extract for attribution and limits. No training or evaluation was run during
publication. The preparation record and decision criteria below are preserved.

At preparation time this was an implemented experiment only; no GPU training,
Train512, data generation, A-line changes or checkpoint modification was
performed during that implementation task.

## Representation question

The baseline maps an EDGE CandidateKey through `PreparedBRep` row alignment to a 128-D UV-Net pointer tensor. Regular EDGE pointer tensors are taken after curve encoding and reverse-edge fusion, **before** graph message passing; loose EDGEs use the curve encoder. `NativePointerEncoder` passes that tensor into the typed Pointer Key without owner metadata. The Query receives image, prefix, feedback and pooled registry context, but that context does not bind a particular EDGE to its Body. The external CandidateKey and `historical` metadata preserve identity for alignment and legality, not scoring.

The saved pre-action states of `sample-00014` action 17 and `sample-00088` action 23 contain exact regular-edge raw-feature peers across current and historical bodies. In each state, every EDGE owner, including inactive owners, occurs in the pre-action BODY bank and has an earlier Body registry node. The runtime `CandidateRegistry` enumerates BODY and EDGE rows over the same active-plus-historical Body IDs, and emits either kind only when that Body exists. A missing Body registry record or certified BODY row is therefore a schema violation; a missing encoded row after those checks is a lookup-path failure. Both raise explicit errors. This treatment can separate **cross-body** peers; equal edges within one Body receive equal owner context and may remain aliased. Raw feature equality alone does not prove equality of all learned final Keys or explain ordinary unique EDGE errors.

## One treatment

For each EDGE row, use its CandidateKey owner to find the existing BODY candidate embedding from the same pre-action state. `BodyCandidateEncoder` pools that Body's Native face embeddings and encodes `active`, `predecessor_count`, `relative_age` and spatial metadata. The treatment scores

```text
EDGE Key = original 128-D Native EDGE Key
           + Linear(128, 128, bias=False)(owner BODY embedding)
```

The projection starts at zero and adds **16,384 trainable parameters**. The encoded BODY bank is reused across EDGE slots within an action. The owner identifier is only a lookup key; its string or absolute bank position is never embedded. Selected-edge feedback continues to use the original Native EDGE vector, isolating the scoring-Key change. FACE, BODY, PROFILE, Query dimensions, bank membership/order, historical candidates, single-positive Pointer CE and other action losses are unchanged.

`ExecutionState.from_runtime_snapshot` supplies Body ownership, active/history and creation indices before the next action; the Native face rows and complete candidate banks are from that same state. This is available in autoregressive inference before selecting an EDGE. A missing or future Body registry record, a missing certified BODY row, and a failed encoded BODY lookup produce distinct hard errors. There is no zero-context fallback, target-owner hint, source selection ID, next-state topology, or target index in the feature path.

## Controlled run

Fresh treatment initialization uses original seed `20261016` and the same Qwen/LoRA/UV-Net construction policy. The adapter is constructed after shared modules, so it cannot consume RNG before their initialization. A focused seeded CPU comparison checks equal shared parameter tensors and zero-init step-0 scoring parity; this is not a separate GPU baseline run.

| Setting | B4-E2 value |
| --- | --- |
| Train data | Original 128 Pilot128 records, same action ordering and B3/Native supervision |
| Budget | 2 epochs; 2,487 actions per epoch; accumulation 8; exactly 622 optimizer updates |
| Optimizer / schedule | AdamW, original `1e-4` initial LR and `CosineAnnealingLR(T_max=622)` |
| E1 | Original fixed train/validation actions, strict/inclusive/MRR/margin definitions, UV-Net BN batch-stat policy; step 0, 100, 200, 300, 311, 400, 500, 600, 622 |
| Checkpoints | Original exact model/optimizer/scheduler/RNG/cursor restoration; step 0, every 25 steps, E1 boundaries, orderly stop |
| Output | `/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/pilot128-owner-state-context` |

Primary equal-budget control is the **original Pilot128 step 622**, not the completed step-933 positive-LR continuation:

| Original E1 metric at step 622 | Train | Validation |
| --- | ---: | ---: |
| Ordinary unique EDGE strict | 104/578 | 76/588 |
| Raw-duplicate EDGE strict | 0/407 | 0/531 |
| Raw-duplicate EDGE inclusive | 66/407 | 53/531 |
| Full EDGE strict | 106/1100 | 78/1192 |
| Full EDGE MRR | 0.220819 | 0.174487 |
| Ordinary unique EDGE mean margin | -0.980733 | -1.324053 |
| Full EDGE mean margin | -1.175336 | -1.465220 |
| Mean **action** loss | 3.417529 | 3.654531 |

Validation FACE/BODY/PROFILE strict regression checks are 33/69, 90/185, and 15/20. These modalities receive no direct Key treatment. Compare the unchanged EDGE bank-size bins and fixed denominators as well as action loss; action loss includes non-pointer terms.

### Launch and recovery

Run inside an allocated GPU environment. Reuse **the same command** after preemption. It finds the latest complete checkpoint in its own directory, including step 0; `.tmp` and empty files are ignored. At step 622 the trainer restores exact state and completes a missing final E1 without another update. Each invocation has a separate full console log; structured metrics and atomic fixed E1 JSON remain in the experiment directory.

```bash
bash /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-owner-state-context/config/pointer_v05_owner_state_context_acp.sh
```

Inspect the authoritative final E1 report without model inference:

```bash
jq '{step:.global_step,train:{action_loss:.train.mean_action_loss,ordinary:.train.groups.ordinary_unique_EDGE},validation:{action_loss:.validation.mean_action_loss,ordinary:.validation.groups.ordinary_unique_EDGE,duplicate:.validation.groups["EDGE/identity:duplicate"],edge:.validation.groups["type:EDGE"],edge_bank_bins:[.validation.groups["EDGE/bank:1-8"],.validation.groups["EDGE/bank:9-32"],.validation.groups["EDGE/bank:33-128"],.validation.groups["EDGE/bank:>128"]],face:.validation.groups["type:FACE"],body:.validation.groups["type:BODY"],profile:.validation.groups["type:PROFILE"]}}' /mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/pilot128-owner-state-context/fixed-eval-step-00000622.json
```

The original H100 run took about 60 active minutes and allocated about 11.9 GiB peak GPU memory. These are references, not guarantees for this run or a MIG slice.

## Interpretation and next step

- Duplicate and ordinary unique EDGE improve, with stable/improved MRR and margins: context helps beyond tie-breaking. A practical ordinary validation gain near 94/588 would justify a later Train512 test of this same representation.
- Duplicate improves but ordinary remains near 76/588: owner context helps cross-body differentiation; return to the larger EDGE ranking problem before scaling.
- Ordinary improves but duplicate remains flat: context may help ranking, but aliasing remains; inspect only a few affected pairs before deciding on another change.
- Neither improves, or overall ranking deteriorates: reject this treatment and retain the original baseline.

Duplicate strict gains alone do not establish semantic grounding; active-body preference can break ties without selecting the intended EDGE. The step-933 continuation is diagnostic context only. No new loss, target equivalence, historical filtering, Body-to-Entity decoding, graph network or additional epochs belong to this experiment.

## Source and focused checks

Implementation: `models/crs_pointercad/edge_owner_context.py`, `models/crs_pointercad/model.py`, `scripts/train_pointer_v05_scaleup.py`, and `config/pointer_v05_owner_state_context_acp.sh`. Focused tests: `tests/test_pointer_v05_owner_state_context.py`. The launcher includes its own output path and accepts no extra arguments; the existing trainer checkpoint metadata hashes its model/trainer sources without new digest infrastructure.

The CPU tests check seeded shared parameters, zero-init scoring, optimizer inclusion and nonzero gradients, contextual row alignment after permutation and ragged batching, unchanged selected-row feedback, non-certified inference, distinct owner error classes, and the two saved cross-body duplicate states. They read only the two saved Native packs' state metadata and their identified EDGE rows; they do not run UV-Net over Pilot128. No GPU training was launched during preparation.
