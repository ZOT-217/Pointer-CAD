"""Build evidence-backed delivery summaries; does not run experiments."""

import json, pathlib, datetime, subprocess, os, shutil

R = pathlib.Path(
    "/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103"
)
W = pathlib.Path(__file__).resolve().parents[1]


def read(p):
    return json.loads((R / p).read_text())


def write(p, v):
    (R / p).write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n")


p = read("experiment/pointer-summary.json")
n = read("experiment/numeric-role-summary.json")
sem = read("experiment/numeric-semantics.json")
joint = {x["label"]: x for x in read("experiment/joint-numeric60/results.json")}
for x in read("experiment/joint-numeric60-retry/results.json"):
    joint[x["label"]] = x
matrix = []
for label, x in joint.items():
    actions = x.get("actions", [])
    committed = sum(a["committed"] for a in actions)
    export = x.get("export") or {}
    matrix.append(
        dict(
            label=label,
            identity=x["identity"],
            protocol="C: predicted continuation from GT history; first sketches have no GT history",
            checkpoint=x.get("checkpoint"),
            prefix_actions=x.get("prefix_actions"),
            termination=x.get("termination"),
            failure=x.get("failure", x.get("error")),
            grammar_termination_success=x.get("termination") == "predicted_em",
            numeric_validity=False
            if (x.get("failure") or {}).get("code") == "semantic_validation"
            else None,
            sketch_connectivity=None,
            predicted_pointer_count=sum(a["pointer_count"] for a in actions),
            committed_predicted_actions=committed,
            executor_success=bool(committed),
            new_predicted_STEP_success=bool(committed and export.get("step")),
            GT_prefix_partial_STEP=export.get("step") if not committed else None,
            trace=x.get("trace"),
        )
    )
write("experiment/joint-summary.json", matrix)
checkpoints = []
for f in sorted((R / "experiment").rglob("*.pt")):
    checkpoints.append(
        dict(
            path=str(f),
            bytes=f.stat().st_size,
            mtime_utc=datetime.datetime.fromtimestamp(
                f.stat().st_mtime, datetime.timezone.utc
            ).isoformat(),
            packaged=False,
        )
    )
write("experiment/checkpoint-references.json", checkpoints)
pair = read("experiment/paired-executor/results.json")
align = read("experiment/paired-graph-alignment.json")
pt = [
    "| Arm | updates | EDGE Hit@1 / Hit@5 | single pointer strict Hit@1 | heldout predicted P/R | exact set | stress predicted recall | bank20445 recall |",
    "|---|---:|---|---:|---:|---:|---:|---:|",
]
for arm, v in p["arms"].items():
    dec = v["decode"]["heldout/predicted"]
    big = [z for z in v["largest_bank"] if z["prefix"] == "predicted"][0]["sets"][0][
        "recall"
    ]
    stress = v["decode"]["stress/predicted"]
    pt.append(
        f"| {arm} | {v['updates']} | {v['EDGE_hit1']:.2%} / {v['EDGE_hit5']:.2%} | {v['single_pointer_hit1']:.2%} | {dec['recall']:.2%} | {dec['exact']:.2%} | {stress['recall']:.2%} ({stress['actions']}/9) | {big:.2%} |"
    )
nt = ["| Role | train MAE / exact | heldout MAE / exact |", "|---|---|---|"]
for role in [
    "degree",
    "control_points_count",
    "knots_count",
    "knot",
    "weight",
    "coordinates",
]:
    tr = n["train"]["roles"][role]
    he = n["heldout"]["roles"][role]
    nt.append(
        f"| {role} | {tr['MAE']:.6g} / {tr['exact']:.2%} | {he['MAE']:.6g} / {he['exact']:.2%} |"
    )
jt = [
    "| Case / sample | GT prefix actions | C outcome | New action / predicted STEP |",
    "|---|---:|---|---|",
]
for x in matrix:
    jt.append(
        f"| {x['label']} / {x['identity'][1]} | {x['prefix_actions']} | {x['failure']} | {x['committed_predicted_actions']} / {x['new_predicted_STEP_success']} |"
    )
report = (
    """# Pre-500K Final Validation Resume — 2026-11-03 label, executed 2026-11-02 UTC

**Decision: No-Go for Mixed500K-v3 L4/L5 supervision production and 500K training.** Bounded diagnostics have real GPU evidence, but the numeric production contract is incomplete and predicted topology/geometry fails. No full production, dataset rebuild, split change, ACP launch, model migration or full OCC replay was performed.

## Provenance and status

Worktree `/mnt/afs/L202500475/Pointer-CAD-pre500k-resume-20261103`, branch `validation/pre500k-resume-20261103`; baseline `863b3be96dedd16bb9fe66e152163466e55c0a73`. Exact final revision is in `commits.txt`. Original recovery worktree/branch preserved. Original eight recovered files were inspected and reused; see SOURCE_INVENTORY.md. Recovery source remains `../pre500k-session-recovery-20261102/RECOVERY_REPORT.md` (old transcript ends 09:26:48; original GPU metrics were not recovered).

| Task | Evidence status | Outcome |
|---|---|---|
| Recovered implementation and 7 CPU tests | CONFIRMED COMPLETE | 7 passed /10.31s; requested tests rerun once |
| Paired EDGE no-repeat /FACE reuse repair | CONFIRMED COMPLETE | 24 targeted tests /10.50s; 4 real GPU records |
| NURBS bounded learning | CONFIRMED COMPLETE | 60 updates, 12 records; failed production acceptance |
| Pointer controlled arms | CONFIRMED COMPLETE | P0/P1/P2 each100; full heldout and stress results below |
| Joint generation | PARTIALLY COMPLETE | bounded neural continuations; no successful free program; large-history time limit |
| Final production contract | PARTIALLY COMPLETE | research configuration preserved, not approved/frozen for production |
| Full500K/L4/L5 production | NOT STARTED | deliberately prohibited by current task |
| Periodic /real nonunit weights | UNVERIFIABLE | no matching real fixture in reused12-record cohort |

No CPU pass is treated as a GPU pass; gradient flow is not learning benefit; GT execution and partial STEP exports are not free generation success.

## Environment and initialization

Existing `/root/miniconda/envs/zero2cad-rp/bin/python`, Qwen3.5-2B `/mnt/afs/L202500475/outputs/model/base/Qwen3.5-2B`, H100 MIG3g.40gb. torch2.13.0+cu130, Transformers5.14.0.dev0, dgl1.1.3+cu121, peft0.19.1; no package installation/upgrade. CAD worker uses existing cadquery2crs environment. Environment receipt is environment.json.

Unified step0: `/mnt/afs/L202500475/outputs/model/legacy/worktree-artifacts/Pointer-CAD-unified-integration-20261102/outputs/integration/initialization/step0.pt`, initialization ID `pre500k-a8843bcf99455af68fb9d8cb`. All arms reset trainables and Native BN buffers to the same step0 state and use fresh AdamW(lr1e-4, default betas0.9/0.999, eps1e-8, weight_decay0.01), grad clip1. Four actions/update, identical ordered training cohort, deterministic seeds, random teacher ordering OFF. No Qwen2.5 weights/optimizer reused. Pointer optimization uses pointer loss only; numeric optimization includes grammar/scalar/record/pointer components. Those are separate diagnostic checkpoints, not a jointly trained final model.

## Sketch numeric semantics and learning

N1 fixed feedback retains one numeric slot and its calibrated anchor/residual; seven roles length/angle/direction/scalar/integer/knot/weight. Length feedback0.05m and target0.1m. Knot `asinh(x/10)` with inverse `10*sinh(z)` is a fixed global transform, **not** per-curve [0,1] domain normalization. It uses no future GT domain. Repeated knots remain repeated in GT round-trip; max absolute round-trip error across12 records is0.00018310546875. Monotonicity/clamping is not imposed by this scalar decoder. Periodic and nonunit real weights remain untested. Weight log/exp ensures positivity for finite predictions; it does not establish correct weight estimation.

Degree, control-point Count and knot Count share a seeded257-class integer head (0..256), CE training and argmax decoding. This avoids fractional integer output, but permits semantically invalid combinations and cannot admit surveyed control-point2051 / knot-count2058. Out-of-vocabulary training labels explicitly raise, never clamp. This is an actual production-coverage blocker even if more training improved this cohort.

Token slots/source maps/action offsets/Pointer remapping are unchanged by the numeric patch. Inherited sketch-v2.1 compilation retains its existing position-map remapping, and the12-record audit verifies CandidateKey identity and pointer position remapping. Optional new integer head loads after unified step0 with a fixed seed. This is compatible with integration863b3be as an opt-in research configuration, not an approved universal target contract.

12 records were reused,6 train/6 diagnostic heldout, one selected NURBS action per record. Exact identities/actions are `experiments/numeric-02/actions.json`, original locators in `cohort/nurbs-manifest.json` and `cohort/nurbs-selection.json`. Heldout here is withheld diagnostic Train-source data, not the official Val/Test split. All initial/final role losses and first-minibatch gradients are in `numeric-01/metrics.jsonl`, `numeric-02/metrics.jsonl`; initial run failed before any update due to eval-only BN use, then the runner was corrected and its completed initial evaluation reused. Numeric02 completed60 updates and saved step20/40/60 with optimizer state.

"""
    + "\n".join(nt)
    + """

Coordinate units are metres; knot units are original parameter units; exact is meaningful for discrete roles (continuous exact values are not acceptance metrics). These are occurrence-weighted statistics;72 heldout NURBS curves are within6 records and are not72 independent records. Heldout knot sequences were nondecreasing in only1/72 curves (train1/6). Heldout coordinates improved0.09936→0.02812m, while train knot MAE remains168.85. Heldout unit-weight MAE worsened relative to some train examples and remains1.0924; nonunit generalization cannot be claimed.

First minibatch total loss13.0183, unclipped grad norm357.08; role local head+encoder gradients: coordinates340.565, integer95.112, knot239.623, weight92.516 (role losses1.766,8.321,0.695,0.109). The extreme-domain real train record `cadevolve-100k-2e055e959667967a4b6b400e` has knot range0..731.76367; a zero-update GPU comparison reduces knot role loss1742.05→10.0018 and local gradient10612.66→912.19, versus coordinate483.64 and weight467.27. Knot still has the largest of those gradients but no longer overwhelms them by ~22x. This is a transform diagnostic, not a trained linear-vs-asinh ablation.

Ordinary controls sample-09933 and sample-09963 show coordinate MAE0.03459m at step60. Circle radius GT0.04m: step0=-0.145974m, step60=-0.0243834m; both illegal. Thus no evidence of a new sign regression, and no evidence of solved radius validity. GT NURBS first-action wire/face checks pass on5 applicable records with connectivity gap0 (`numeric-semantics.json`); other first-action cases are not NURBS and were not falsely counted. No predicted NURBS executor success.

## Pointer controlled comparison

P0=A ON/GNN OFF/CE/raw feedback. P1=A ON/GNN ON/CE/graph-enriched feedback. P2=A ON/GNN ON/remaining-set softmax/graph-enriched feedback. GNN context scale0.1.174 train actions,65 heldout actions (51 independent records);9 stress records. Identical reset/optimizer/cohort order. EDGE ranking uses remaining-set positives, not only strict next-target equality. Full banks are scored; Hit@5 is a metric and not a top-k candidate truncation.

"""
    + "\n".join(pt)
    + """

Heldout teacher ranking covers309 EDGE slots in31 independent records. Single-pointer strict accuracy uses25 slots (19 nontrivial slots); see pointer-summary.json for nontrivial accuracy and GT-prefix summaries. Predicted-prefix set metrics use the same8 selected medium/long heldout actions, fixed GT grammar/cardinality and real model-selected pointer feedback; they are not free-running termination. Set precision equals recall here because no-repeat supplies exactly the GT count. GT-prefix set precision/recall differs: independent predictions are conditioned on GT earlier pointers and can repeat each other; these are not autoregressive duplicate violations.

P1−P0 record-macro EDGE Hit@1 difference+1.4785pp, record bootstrap95% interval[-7.2581,+8.0645]pp,7 improved/2 regressed records. Single seed and small cohort do not establish stable GNN benefit. P2−P1 record-macro difference-5.1954pp, interval[-16.1002,+5.6452]pp; despite improved Hit@5, Hit@1, set recall and bank20445 recall regress. **Retain CE for the next candidate; A+ remains experimental and is not adopted. GNN remains a candidate with unproven heldout benefit.** Do not extend training merely to seek a favorable result.

Budget:300 controlled optimizer updates. Early paired smoke additionally completed1 update before a failed run and4 in its retry; corrected paired probes use0. Pointer-related total305≤350, separately from numeric60. `experiments/update-budget-audit.json` corrects the earlier live summary's undercount by1. P0/P1/P2-latest.pt carry optimizer snapshots; portable and final arm checkpoints persist on AFS. Checkpoint paths/sizes in checkpoint-references.json; model weights excluded from delivery archive.

## Real EDGE-FACE validation

Fixtures are Zero2CAD Train sample-08257/action15, sample-36382/action11, sample-47597/action3, sample-29468/action2;18 pairs total. Source records, small fixture evidence and image/native locators are in cohort/paired-real. Native admission PASS receipts and source OCC success are reused evidence; bounded current executor runs are separately in paired-executor/results.json.

Fixed paired semantics: selection scope includes action/list/component/kind; EDGE no-repeat, FACE reusable across EDGE units; lists are not merged. GPU fwd/bwd on all4 from step0 without optimizer updates. Loss/grad norm respectively11.3784/88.6928,15.1357/203.7308,10.9669/110.9590,9.29170/137.3257. Candidate bank ordering and scoring/feedback mapping checks passed. Graph rows map through CandidateKey, not raw full-bank indices.17/18 GT edges have graph incidence and one is a loose EDGE fallback (sample-08257, edge14); hard masking solely on graph adjacency would incorrectly exclude that valid GT case. Loose row has zero graph contribution, documented explicitly.

GT paired actions commit4/4 and export STEP; only sample-36382 reaches the supplied GT <em>, while other GT trials stop after the one-action bound. Corrected model predicted pointers have18 unique EDGE selections per proper scope and allow FACE reuse, but exact pair accuracy0/18, graph-incidence6/18; **predicted actions commit1/4**, with sample-29468 producing a changed partial STEP. Other3 fail nonincident_selection. The earlier progress prose/compaction summary claiming0/4 is superseded by the actual executor JSON. A committed action is not a completed free program. These fixtures are absent from controlled Pointer train/heldout/stress cohorts, so their repair/smoke does not contaminate the arm comparison.

## Joint generation and protocol boundaries

Protocol A uses GT-prefix teacher-forced metrics and GT controls (numeric/Pointer logs and paired executor); protocol B uses predicted pointers with fixed GT grammar/cardinality (all arms' set metrics and paired executor). These are not evidence of a fully generated CAD model. Protocol C below uses the numeric60 research checkpoint, full-prefix numeric feedback, all new grammar/numeric/pointer predictions, and a maximum1 action/256 atoms/120 seconds per case. GT history is explicit. No selected final joint checkpoint can be frozen because the acceptance gates failed.

"""
    + "\n".join(jt)
    + """

The fillet/large-bank jobs initially had missing CRS paths, before any generation. Only those two jobs were retried after reading their existing certified CRS and matching recorded SHA256. The large-bank job times out during long GT-history setup (zero generated actions); this is an uncompleted live continuation, not an invalid model selection result. Its20445-bank predicted-pointer experiment completed separately. All5 completed numeric60 continuations predict invalid knot sequences, including cases whose intended feature is Fillet/Chamfer; none commits a new action. Sketch connectivity is therefore unavailable, not reported as passing. Existing GT-prefix STEP files in these runs are partial controls, not generated STEP successes. See joint-summary.json for explicit nulls and trace paths.

P0/P1/P2 also each get one identical sample-23003/action3 free continuation with their own trained Pointer checkpoint. Results are in experiments/joint-P*/results.json and summarized in HANDOFF.md; they test termination beyond fixed cardinality but cannot establish general free-generation performance from one case. No merged numeric/Pointer weights or invented successful program is claimed.

## Production contract and minimal remaining work

Preserve Qwen3.5 step0, sketch-v2.1 shared vertices, N1/T1 length scales, CandidateKey semantics, source maps/action offsets and full candidate-bank contracts as baseline references. Keep the proven EDGE-only no-repeat/FACE-reuse repair. Numeric role transforms and257-class head remain research candidates. CE is the selected objective for the next candidate; GNN benefit and final joint decoder contract are not certified.

At most three targeted next tasks:
1. Resolve numeric contract coverage/legality: support observed Count2051 and knot-count2058, enforce compatible Degree/Count and knot order/multiplicity without future GT domain, and positive radius. Reuse the12 records plus the already-surveyed out-of-range case; add a real periodic/nonunit fixture only when obtainable. Run one bounded corrected probe, not a sweep; reuse step60/optimizer only if tensor and semantic contract remains unchanged.
2. Add incident EDGE→FACE selection eligibility using CandidateKey with a valid loose-EDGE path; reuse these4 fixtures for CPU constraints and one bounded GPU/predicted executor check. Preserve repeated FACE and list boundaries. Do not rebuild Native assets.
3. Once those two contracts pass, run4–6 short joint checks with one explicitly integrated checkpoint and a prepared long-history control; use CE. Further GNN evidence should be only a targeted paired check if GNN ON is to be claimed beneficial. No rerun of the existing300 updates without a concrete change.

Data remains `ready_for_review_not_published` per staging review_ready.json/SESSION_STATE.md; active published root `/mnt/aoss/mixed500k-v2-20261102`. Train41285 records/500018 actions, Val768, Test1536. No final v3 root/revision is confirmed. Read-only checks found no conventional v3-20261102/v3-20261103 release at AOSS; Data Session owns publication. Independent v3 release is also required before formal production. No data files/index/splits were modified.

## Delivery

AFS `/mnt/afs/L202500475/experiment/pre500k-final-validation-resume-20261103/`.
AOSS `/mnt/aoss/cad-mllm-stageone/handoffs/pre500k-final-validation-resume-20261103/`.
Archive `pre500k-final-validation-resume-20261103.tar.gz` contains source/config/cohort manifests, tests, real metrics/logs/traces, patches, reports and reproduction commands, excluding full model/data, checkpoint tensors and duplicate caches. A standalone final session snapshot attachment preserves the project transcript/metadata. Exact successful upload/readback receipts are DELIVERY.json; no planned upload is counted as delivered. See HANDOFF.md for safe next-session commands and limits.
"""
)
(R / "REPORT.md").write_text(report)
print("Wrote REPORT.md and evidence summaries")
