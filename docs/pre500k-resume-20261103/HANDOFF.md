# Next Session — read evidence first

Decision: **No-Go for L4/L5 supervision production and500K training**. Do not rerun completed60 numeric/300 controlled Pointer updates. Actual revision is commits.txt; delivery integrity and session attachment receipt are DELIVERY.json.

```bash
cd /mnt/afs/L202500475/experiments/pre500k-final-validation-resume-20261103
cat REPORT.md HANDOFF.md DELIVERY.json commits.txt
export GIT_CONFIG_GLOBAL="$PWD/gitconfig"
git -C /mnt/afs/L202500475/Pointer-CAD-pre500k-resume-20261103 status --short --branch
cat experiments/pointer-summary.json experiments/pointer-free-summary.json
cat session-saves/latest.json
```

Current saved context: project-scoped live transcript and SQLite metadata, errors=[] receipts in session-saves/. Do not execute root restore/save scripts. Project wrapper `bin/save-codex-state.sh` in the resume worktree is inspected and non-interrupting; it accepts the actual saver `--session-id` and `--rollout` overrides. For a new native Session, set those explicitly to that Session, rather than reusing the hardcoded current ID. Do not invent a rollout path.

Completed: numeric60 plus checkpoints20/40/60; PointerP0/P1/P2 each100 with65 heldout teacher actions,8 heldout and9 stress fixed-cardinality decodes;305 total Pointer-related updates including early smoke;4 corrected paired GPU fwd/bwd with0 updates. Tests7+24 pass (overlapping test coverage, not31 unique).

Results: P0/P1/P2 EDGE Hit@1=45.95/48.87/40.78%; heldout predicted set recall55.36/58.22/47.47%; bank20445 recall29.29/26.79/14.64%. GNN benefit unproven; A+ not adopted; keep CE candidate.
Numeric heldout Degree/CP Count exact5.56/5.56%,knot Count23.61%; knot MAE9.697 and only1/72 predicted sequences nondecreasing. Circle radius remains negative. Integer classes0..256 fail surveyed CP2051 coverage. GT geometry5/5 is not predicted geometry.
Paired corrected predicted action commits1/4; exact pair0/18; incidence6/18; GT4/4. Earlier prose reporting0/4 is superseded by raw JSON. Preserve FACE reuse and EDGE uniqueness;17 GT edges graph-covered and1 loose fallback.
Joint numeric60:5 grammar semantic failures,1 long-history timeout; no new action/STEP. P0 free continuation fails nonnegative integer parse; P1 fails Shell body-mode executor; P2 fails RotateTransform world-axis parse. All use same sample-23003/action3; none supports successful free termination. GT-prefix partial STEP files must not be counted as predicted STEP success.

Next minimal work (no automatic production):
1. Correct numeric Count coverage and Degree/Count/knot-order/positive-radius legality; retain exact reversible parameter semantics and no future GT domain. Reuse selected12 and existing extreme-count survey fixture. Unsupported periodic/nonunit real weights remain explicitly unvalidated.
2. Correct paired incident eligibility with CandidateKey and loose-edge support; reuse4 fixtures. No new Native production.
3. Validate one integrated candidate on4–6 bounded continuations after those fixes. CE; no claim of GNN benefit without evidence. Data Session must separately publish v3.

Checkpoint files and optimizer states are retained on AFS, exact paths/sizes in experiments/checkpoint-references.json. No full backbone is included in checkpoints. P*-latest.pt are internal snapshots; P*-portable.pt load with the existing inference runner. Numeric step60 is a loadable portable format with optimizer state. Current probe CLIs do NOT implement optimizer resume flags; do not invent --resume. If architecture changes, explicitly decide compatible state migration or fresh step0. Do not treat those separate checkpoints as one jointly trained model.

The current process completed. Before any future launch check relevant experiment process/logs. No active full production or training is intentionally left by this validation.

To reproduce a single already-run inference only when a concrete change requires it (output must be new):
```bash
cd /mnt/afs/L202500475/Pointer-CAD-pre500k-resume-20261103
bash scripts/run_unified.sh scripts/probe_resume_joint.py \
  --checkpoint /mnt/afs/L202500475/experiments/pre500k-final-validation-resume-20261103/experiments/pointer-01/P1-portable.pt \
  --jobs /mnt/afs/L202500475/experiments/pre500k-final-validation-resume-20261103/cohort/pointer-free-jobs.json \
  --output /mnt/afs/L202500475/experiments/pre500k-followup-manual-new/joint-P1 \
  --seconds 120
```

AOSS restore fallback, only if AFS deliverable is absent: list the archive and extract into a new empty folder. Full data/model remain external references.
```bash
tar -tzf /mnt/aoss/cad-mllm-stageone/handoffs/pre500k-final-validation-resume-20261103/pre500k-final-validation-resume-20261103.tar.gz
```

Archive source/ contains current changed files and diagnostic runners; patches/validation-from-baseline.patch applies only to a new clean863b3be worktree. Never apply it again to this existing worktree. Original recovery snapshot/patch is separately retained. Use commits.txt and git show for review; no reset/clean required.
