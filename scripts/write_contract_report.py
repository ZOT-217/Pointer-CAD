"""Assemble final decisions from persisted evidence; does not execute experiments."""

import json, subprocess, os, datetime, statistics
from pathlib import Path

R = Path("/mnt/afs/L202500475/experiment/pre500k-contract-freeze-20261103")
W = Path(__file__).resolve().parents[1]
A = Path("/mnt/aoss/cad-mllm-stageone/handoffs/pre500k-contract-freeze-20261103")
commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    cwd=W,
    env=dict(os.environ, GIT_CONFIG_GLOBAL=str(R / "gitconfig")),
    text=True,
).strip()
st = json.load(open(R / "metrics/stability-summary.json"))
co = json.load(open(R / "experiment/compiler-01/complete.json"))
cp = json.load(open(R / "metrics/checkpoint-final.json"))
release = json.load(open(R / "metrics/data-release.json"))
assert sum(x["updates"] for x in st.values()) == 48 and all(
    x["complete"] for x in st.values()
)
comparisons = []
for arm in ["S0", "S1", "S2"]:
    v = st[arm]["metrics"]["step60/heldout"]
    train = st[arm]["metrics"]["step60/train"]["coordinates"]
    ordinary = train["record_means"]["cadevolve-100k-4c56e440abf1498e6603f276"]
    comparisons.append(
        f"| {arm} | 12 | {ordinary:.6f} | {v['coordinates']['record_macro_mae']:.6f} | {v['coordinates']['site_micro_mae']:.6f} |"
    )
comparison = "\n".join(comparisons)
roles = st["S2"]["metrics"]["step72/heldout"]
roletable = "\n".join(
    f"| {k} | {v['sites']} | {v['prediction_mean']:.6g} | {v['prediction_variance']:.6g} | {v['mean_loss']:.6g} | {v['site_micro_mae']:.6g} |"
    for k, v in roles.items()
    if "sites" in v
)
operation = {}
for row in co["reports"]:
    for op, n in row["operation_histogram"].items():
        if op not in operation:
            operation[op] = (row["identity"][1], n)
optable = "\n".join(
    f"| {op} | {sample} | {n} | PASS |" for op, (sample, n) in sorted(operation.items())
)
numdoc = f"""# Numeric stability — bounded result, not a long-run guarantee

Common actual checkpoint: `{cp["common_start"]}` (Joint48 exists, model and optimizer read). All arms use the same exact12-entry schedule, heldout2 real records, AdamW moments/step, seed20261103 for old48 without RNG, new operation target contract and clipping. Earlier Numeric50, Joint60 and P0/P1/P2 were not rerun. New updates: S0=12, S1=12, S2=24 (18+6 same-optimizer resume), total48≤60. S2 follows original48→66→72; it never merges independent models.

S0: every trainable lr1e-4. S1: only Scalar Head/NumericEncoder lr1e-5, other lr1e-4. S2: only LoRA lr1e-5, all other trainables lr1e-4. No simultaneous loss-weight/feedback/architecture changes. Full matched12-step comparison:

| Arm | New updates at comparison | Ordinary coordinate mean, m | Heldout record-macro MAE, m | Heldout site-micro MAE, m |
|---|---:|---:|---:|---:|
{comparison}

Initial ordinary mean−0.362494m, initial heldout macro0.296379m/micro0.300530m. Heldout=sample-05020/action3 and sample-07037/action4,18 scalar coordinate sites; tiny diagnostic set, not a population estimate. Train coordinate macro deduplicates repeated ordinary schedule entries and covers3 records. Exact cohort, schedule and all per-position values are in startup/actions files. Stress67380 is training, never heldout here.

S2 fixed checkpoints: heldout macro0.225897 at+6,0.145595 at+12,0.023465 at+18,**0.096350 at+24**. Final micro0.092205m. Final ordinary mean+0.065160m. The first18 updates ended after six numeric actions;6 additional Pointer/paired/large-bank updates completed the second mixed cycle. Report uses the final72 checkpoint, not the best66 endpoint. The rebound0.0235→0.0964m is real; optimization is improved and bounded in this probe, but phase-dependent oscillation remains.

## What the inspection established

- Scalar objective: per-site role target loss then mean across the action; Count averages high/low CE; Knot adds repeat CE and advance residual only when ADVANCE. Record loss averages normalized record MSE. Grammar/Pointer/Scalar/Record coefficients all1. Pointer CE added once. No sum-vs-mean bug or repeated optimizer.step found.
- Exactly one backward and one optimizer.step per scheduled action; zero_grad per update; one global clip norm1 before step. Group partitions cover609 unique trainables (8 Scalar/Encoder,372 LoRA,229 other);555 states initialized because some heads never receive a loss in this cohort. AdamW beta(.9,.999),eps1e-8,weight_decay.01 unchanged.
- Shared scalar projection remains Linear(2048,1), with role-specific targets/feedback. This creates shared optimization coupling but is not itself a proven implementation error. N1 calibration/head initialization are loaded from the same saved state, not reinitialized.
- Feedback uses SI values under identical N1 scales in training/inference. No future GT domain, own-position target injection, optimizer-group duplication or unintended parameter update found. Deterministic operation sign mistakes were corrected identically in all arms.
- At identical ordinary sites, algebra decomposes S0's+0.876597m mean shift into direct head change+0.082301m, hidden-state change at fixed old head+0.798964m, interaction−0.004669m. S1 reduces direct head change to+0.008256m, while hidden contribution stays+0.799277m. This motivates LoRA LR control. It is not a comparison of unrelated gradient norms and not an independent learned-head merge.
- S2 controls that drift substantially in the matched12 steps. The exact residual cause within mixed-task hidden-state updates is not fully separated. Lower scalar LR alone is insufficient. Freeze S2 as the conservative optimizer candidate; do not claim long-run convergence from24 updates.

## Final per-role heldout diagnostics

| Role | Sites | Prediction mean | Prediction variance | Mean target-space loss | Physical MAE |
|---|---:|---:|---:|---:|---:|
{roletable}

CP Count causal range validity100%, exact0/2; Knot Count range validity100%, exact1/2; Degree exact1/2. These use GT-prefix causal degree/count context, not predicted-program validity. Knot repeat/advance site accuracy75%, full pattern exact0/2; sequential physical Knot MAE9.72755. Monotonic decoding is a representation guarantee; correct repeats/counts remain learning issues.

Train positive lengths11 sites (one ordinary radius and10 Chamfer distances) remain strictly positive/finite. No heldout-radius fixture exists in these two heldout actions, so no heldout Radius accuracy claim. Per-role means/variance/loss, numeric gradient norms and update magnitudes at every checkpoint are in `metrics/stability-summary.json` and raw numeric JSON files.

Scalar head48→72 parameter delta norms: `{cp["scalar_head_delta_norm_from_step48"]}`. Per-step numeric/encoder/backbone norms are raw pre-clip diagnostics; all losses/gradients finite, clipped globally to1. These norms are not independently treated as causal proof. Selected checkpoint includes model+optimizer+RNG. Actual66 restore compared all555 optimizer states/moments and performed a finite zero-update backward; subsequent6 updates resumed successfully and reproduced the step66 evaluation exactly.

Outcome: select LoRA1e-5, Scalar/NumericEncoder/other1e-4; no new architecture. Compiler/production readiness does not depend on these accuracy values. Full training launch remains separate: compiled published data and resource admission for39,641-token actions are pending. If phase oscillation remains unacceptable in the full training preflight, the smallest isolated follow-up is2–3 optimizer updates with the same S2 rates but accumulation across a complete mixed task cycle; compare the same fixed sites. Do not change LR/loss/feedback simultaneously or reopen a large architecture search.
"""
(R / "NUMERIC_STABILITY.md").write_text(numdoc)
report = f"""# Pre500K contract freeze — final decisions

| Decision | Status | Evidence / remaining condition |
|---|---|---|
| A. L4/L5 compiler | **GO / COMPILER READY** | Deterministic numeric contract,12 operation families,7 real records/160 actions,296 Pointer use-sites, actual writer/readback and resume passed |
| B. Full500K supervision production | **COMPILER READY / WAITING FOR DATA RELEASE** | Final v3 AOSS root `/mnt/aoss/mixed500k-v3` and complete.json still absent; independent Data Session owns publication |
| C. Full500K training launch | **NOT READY TO LAUNCH** | Conservative S2 optimizer selected and resume works; published compiled dataset and39,641-token action resource admission remain pending; task-phase numeric oscillation is reduced, not eliminated |

Free-running STEP success, tiny-cohort NURBS accuracy, large-bank recall, GNN gain and A+ are **not A/B gates**. This supersedes the previous session's overly strict production criterion. No full500K production/training, split modification, Native/CandidateBank rebuild or full OCC replay was performed.

Final code `{commit}`, branch `preparation/pre500k-contract-freeze-20261103`, baseline `6ba19c34295c45f2ccdd29260eafe3ab3155ea75`. Worktree `{W}`. AFS `{R}`. AOSS `{A}`.

## P0 numeric semantics

ChamferDistance now uses the same strictly-positive target/inverse as Radius/FilletRadius. Verified Shell thickness, Extrude distance magnitudes and optional Boolean tolerance use an exact-zero nonnegative square parameterization. Offset/coordinates/translation remain signed; direction and angles retain their actual semantics. No executor clamp. See NUMERIC_CONTRACT.md for complete field→role→target→inverse table and source evidence. Optional BooleanTolerance has source/parser/codec coverage but no real optional-field fixture in this cohort.

ResultBodyOrdinal gets causal minimum1 and remains an actual state reference: CRS GT validation and worker post-execution body membership/uniqueness decide legality. No arbitrary99 or universal semantic threshold. uint16 is a declared codec capacity, not a substitute for state membership.

24 targeted structural/operation/compiler tests,12 legacy tests, one optimizer grouping test passed;2 additional reader tensor checks overlap the compiler tests and are not added as independent coverage. Chamfer/Shell/Extrude transformed-GT executor commits3/3; external one-action stopping is explicitly distinguished from full-program generation.

## P2 compilation and large-count evidence

| Operation | Example record | Instances in that record | GT compile |
|---|---|---:|---|
{optable}

All7 records compile/write/read back. Numeric target inverse maximum positive/nonnegative error≤3.47e-18m. All296 CandidateKeys remain at original bank rows; target/source/association remaps and causal feedback positions pass. Native graph/topology contracts reuse prior18/18 GT evidence. Full GT CRS state/reference semantics validate without OCC replay. Actual AOSS record readback and tensor rehydration passed (`metrics/compiler-aoss-readback.json`). Resume probe compiled1 record, then resumed to2 with only1 new record; original file mtime unchanged.

Large NURBS sample-29574: degree6,CP2051,Knot2058, exact Count representation; max Knot inverse error5.21e-18. Full sequence40,955 tokens; one action+conditioning39,641. All positions preserved.8,192 is insufficient for this real action; no truncation/drop. Model config262,144 is not a GPU-capacity measurement. Production compiler can preserve this record before the training allocation is chosen.

Frozen schema/config/commands: SUPERVISION_CONTRACT.md, FINAL_CONFIG.yaml, COMPILER_HANDOFF.md. The compiler emits new supervision/maps plus original asset locators; it never regenerates L0–L3.

## P1 bounded stability

S0=12,S1=12,S2=24 new optimizer updates, total48. Same actualJoint48 initialization and optimizer; old experiments not repeated. S2 is original48→66→72 via real optimizer/RNG resume. No checkpoint merging.

{comparison}

The rows above compare all arms after12 updates (ordinary mean, heldout macro and micro columns are defined in NUMERIC_STABILITY.md). S2 additional full-cycle confirmation ends at72: heldout macro0.096350m/micro0.092205m, versus initial0.296379m/0.300530m. Best intermediate66 macro0.023465m rebounded after Pointer tasks; final result is not hidden. Select LoRA lr1e-5 with Scalar Head/NumericEncoder/all other lr1e-4, unchanged AdamW/clip/loss weights. See NUMERIC_STABILITY.md for fixed-position means/variance, loss, gradients, update norms and limits.

Shared-hidden drift, not direct scalar-head movement alone, dominates the observed mean shift. Lower scalar LR alone failed. Count/repeat learning remains weak, despite legal encoding. No additional free-generation evaluation was run: the changed contract was tested directly with transformed GT executor actions.

## Durable trajectory and data

Selected AFS checkpoint `{cp["afs"]}`; AOSS `{cp["aoss"]}`. Stored step72, original48+24 this session, model/optimizer/RNG together. AOSS torch.load and actual scalar tensor readback passed. Raw model training code: S0/S1 `07a7b13`; S2 initial18 `4f86aa5` (the launch argument was symbolic HEAD, resolved in `experiments/S2/launch.json`); continuation6 `{cp["checkpoint_code_commit"]}`. Final compiler/packaging changes do not rewrite checkpoint weights. No full model weights in delivery archive.

Data read-only receipt: `metrics/data-release.json`; v3 staged41285 Train records/500018 actions,Val768,Test1536;167 shards/24.410GB. Proposed release unavailable;v2 complete.json remains active. No publication was performed here.

Next sequence: independent Data Session publishes v3; then execute the prepared production command in COMPILER_HANDOFF.md. Training launch follows compiled data availability and a resource-appropriate long-action admission check, with S2 rates and fixed-site drift monitoring. No free-STEP prerequisite and no new architectural study.
"""
# Give the comparison table its explicit header in REPORT as well.
report = report.replace(
    "\n" + comparison + "\n",
    "\n| Arm | New updates | Ordinary mean(m) | Heldout macro MAE(m) | Heldout micro MAE(m) |\n|---|---:|---:|---:|---:|\n"
    + comparison
    + "\n",
)
(R / "REPORT.md").write_text(report)
(R / "commits.txt").write_text(
    "BASE 6ba19c34295c45f2ccdd29260eafe3ab3155ea75\n"
    + subprocess.check_output(
        [
            "git",
            "log",
            "--format=%H %s",
            "6ba19c34295c45f2ccdd29260eafe3ab3155ea75..HEAD",
        ],
        cwd=W,
        env=dict(os.environ, GIT_CONFIG_GLOBAL=str(R / "gitconfig")),
        text=True,
    )
)
print(commit, "report written")
