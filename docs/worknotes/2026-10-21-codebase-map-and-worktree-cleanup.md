# CAD-MLLM codebase map and minimal worktree cleanup

Date: 2026-10-21. Scope: existing worktree inventory, Git refs/ancestry, current launch plans, and three previously identified cleanup candidates. No worktree, production pin, experiment, or model code was changed for this map. Paths below are under `/mnt/afs/L202500475/`.

## Authoritative starting points and live dependencies

| Role | Checkout and commit | Use |
| --- | --- | --- |
| B4 development | `Pointer-CAD-pointer-v05-b4-ddp-training`: training code `3182811`, pre-map documentation HEAD `0666e52` | Start future B4 training/causal decoder changes here; retain the Python 3.9 model environment. `3182811` is an ancestor of `0666e52`. |
| A-line controller | `cadquery2crs-a-line-throughput-round2-20261020`: `07de5ec` | Latest Round 2 controller code. Its archive/upstream overlap is opt-in; `cadquery2crs-a-line-throughput-round2-20261020/docs/worknotes/2026-10-20-a-line-throughput-round2.md` says to cut over each lane only after its previous controller exits. Protect both controller checkouts while lane cwd/cutover status remains uncertain. |
| Pinned Native producer | `cadquery2crs-a-line-production-20261019`: `c318398` | Current continuous-plan Native producer and output root; protect both active Lane A/B outputs. |
| Pinned B3 producer | `cadquery2crs-pointer-b3-hotpath-20261019`: `205e680` | Current B3 v0.5 producer and best B3 representation source; do not develop in this pinned runtime checkout. |
| Pinned CQ Assets producer | `cadquery2crs-cq-assets`: `44b2beb` | Current asset/render producer; keep checkout and pin. |
| Historical 3K root | `cadquery2crs-cad-e2e-production-20261017`: `160e71b` | `cadquery2crs-a-line-throughput-round2-20261020/config/continuous_e2e_train_20261019.json` still names `outputs/cad-train-samples-3000-20261017`; keep its files in place. |
| Train2K runtime | `Pointer-CAD-pointer-v05-b4-train512-owner-scale`: `2890101`; outputs in `experiments/pointer-v05-b4-scaleup-20261016/train2k-owner-state-context` | The [Train2K launch note](2026-10-20-b4-train2k-owner-scaling.md) names this pre-DDP checkout. Actual trainer process cwd has not been established; keep checkout and outputs regardless of branch age. |

The A-line `config/continuous_e2e_train_20261019.json` at `07de5ec` pins Native `c318398`, B3 `205e680`, and CQ Assets `44b2beb` by separate checkout paths. Their functionality being outside the controller branch is intentional, not an unmerged defect. Do not change these pins or restart either lane for consolidation.

Compact lineage: B4 Owner Context `78e60e9` → Train512/Train2K launcher `2890101` → DDP code `3182811` → inference audit documentation `0666e52`. The EDGE diagnosis `fa0a565` diverged earlier and is a reference, not a replacement baseline. A-line `c318398` → B3 pin/update `607ded5` → reviewed controller `6efe7e5` → Round 2 `07de5ec`; the B3 producer follows `60367ad` → `17a42b1` → `205e680` on a separate branch. The symbolic branch `da74625` also forks from `60367ad`.

## Classification of all registered worktrees

`KEEP_ACTIVE_RUNTIME` includes pinned or potentially live checkouts and the historical 3K output root. `KEEP_HISTORICAL_FOR_NOW` is deliberately conservative: old experiments, ignored outputs, and uncommitted work have not been migrated. Git refs preserve commits, but they do not preserve ignored output files. Counts include the stale cadquery2crs worktree registration.

| Repository / class | Count | Worktrees |
| --- | ---: | --- |
| Pointer-CAD / `KEEP_ACTIVE_DEV` | 1 | `Pointer-CAD-pointer-v05-b4-ddp-training` |
| Pointer-CAD / `KEEP_ACTIVE_RUNTIME` | 1 | `Pointer-CAD-pointer-v05-b4-train512-owner-scale` |
| Pointer-CAD / `KEEP_HISTORICAL_FOR_NOW` | 11 | `Pointer-CAD`, `Pointer-CAD-native-v2-phase1`, `Pointer-CAD-pointer-v05-b4-owner-state-context`, `Pointer-CAD-pointer-v05-b4-scaleup`, `Pointer-CAD-pointer-v05-bline-integration`, `Pointer-CAD-pointer-v05-edge-diagnosis`, `Pointer-CAD-pointer-v05-geometric-audit`, `Pointer-CAD-pointer-v05-owner-context-e2e`, `Pointer-CAD-pointer-v05-status-independent-eval`, `Pointer-CAD-pointer-v05-vlm`, `Pointer-CAD-stageone-vlm-native-v2-pilot` |
| Pointer-CAD / `SAFE_REMOVAL_CANDIDATE` | 3 | `Pointer-CAD-native-v2-audit`, `Pointer-CAD-vlm-reconciliation`, `Pointer-CAD-github-stage-one-20261019` |
| cadquery2crs / `KEEP_ACTIVE_RUNTIME` | 5 | `cadquery2crs-a-line-production-20261019`, `cadquery2crs-a-line-throughput-round2-20261020`, `cadquery2crs-cad-e2e-production-20261017`, `cadquery2crs-cq-assets`, `cadquery2crs-pointer-b3-hotpath-20261019` |
| cadquery2crs / `KEEP_HISTORICAL_FOR_NOW` | 22 | `cadquery2crs`, `cadquery2crs-a-line-b3-hotpath-20261019`, `cadquery2crs-a-line-b3-opt-20261019`, `cadquery2crs-action-decoder`, `cadquery2crs-github-stage-one-20261019`, `cadquery2crs-native-v2-a-scale-throughput`, `cadquery2crs-native-v2-acceleration`, `cadquery2crs-native-v2-audit`, `cadquery2crs-native-v2-certified-9k`, `cadquery2crs-native-v2-direct-resume`, `cadquery2crs-native-v2-phase1`, `cadquery2crs-native-v2-production`, `cadquery2crs-native-v2-sampling-throughput`, `cadquery2crs-native-v2-scheduler-recovery-v4`, `cadquery2crs-native-v2-throughput-next`, `cadquery2crs-native-v2-v4-integration`, `cadquery2crs-native-v2-zero2cad-pinned-7b3d0de`, `cadquery2crs-old-c1e38a8`, `cadquery2crs-pointer-b3-opt-20261019`, `cadquery2crs-pointer-v02`, `cadquery2crs-pointer-v05-symbolic`, `cadquery2crs-representation-audit` |
| cadquery2crs / `INVESTIGATE` | 2 | `cadquery2crs-new-203bed7` (uncommitted source/test/note edits); `cadquery2crs-new-b7a7866` (prunable registration; directory absent) |

The prior inventory and targeted status checks found uncommitted edits in `Pointer-CAD-pointer-v05-b4-scaleup`, `cadquery2crs-native-v2-a-scale-throughput`, and `cadquery2crs-native-v2-zero2cad-pinned-7b3d0de`; all stay protected. No other worktree is promoted to a cleanup candidate in this pass.

## Three priority cleanup candidates

| Candidate | Valuable commit remains reachable from | Four checks |
| --- | --- | --- |
| `Pointer-CAD-native-v2-audit` (`74e3c09`) | `main` and `native-v2-audit` | Clean tracked/untracked state; no `git clean -ndx` entries; no known runtime/plan reference; no unique ignored output. |
| `Pointer-CAD-vlm-reconciliation` (`bef37dd`) | `feature/stageone-vlm-decoder-reconciliation` | Same four checks. |
| `Pointer-CAD-github-stage-one-20261019` (`52180ea`) | `research/stage-one-20261019` and `origin/research/stage-one-20261019` | Same four checks. |

For all three, `git status --porcelain=v1 --untracked-files=all` and `git clean -ndx` returned empty; no local `outputs/` directory exists. No path appears in the inspected current A-line plan or Train2K launch note, and no readable local process cwd matched. Remote ACP process cwd was not observable; 35 local process cwd links were unreadable. Recheck runtime use and cleanliness immediately before any approved removal.

**Approval-only commands; not executed here:**

```bash
git -C /mnt/afs/L202500475/Pointer-CAD worktree remove /mnt/afs/L202500475/Pointer-CAD-native-v2-audit
git -C /mnt/afs/L202500475/Pointer-CAD worktree remove /mnt/afs/L202500475/Pointer-CAD-vlm-reconciliation
git -C /mnt/afs/L202500475/Pointer-CAD worktree remove /mnt/afs/L202500475/Pointer-CAD-github-stage-one-20261019
```

These commands retain branch refs and use no `--force`. The absent `cadquery2crs-new-b7a7866` registration is an investigation item, not part of this approval list.

## Narrow reuse for the next design/implementation session

| Functionality | Exact source | Smallest reuse action |
| --- | --- | --- |
| Inference BF16 Native encoding | `Pointer-CAD-pointer-v05-edge-diagnosis/models/crs_pointercad/model.py:621-625` at `fa0a565`: autocast around `_native_maps` in `inference_pointer_decode`. B4 DDP `model.py:617-626` lacks that guard although its training path has it. | Port only the inference guard and check parity when coding inference; do not merge the diagnosis branch's no-repeat policy. |
| Pre-Native symbolic supervision | `cadquery2crs-pointer-v05-symbolic/src/cadquery2crs/supervision/symbolic_v05.py:248,296,313` and `symbolic_release_v05.py:265` at `da74625`. | Adapt symbolic target compilation and pending-to-certified binding to the new B3 contract after representation design; retain the evidence boundary. Do not import its entire release workflow by default. |
| Pointer resolution and typed failures | `cadquery2crs-pointer-b3-hotpath-20261019/src/cadquery2crs/neural_extrude_v01.py:30,172-211,213` (`InferenceFailure`, `bridge_candidate`, constrained single-step example), plus `representation/decoder_v01.py:390,424`. These files are already present unchanged at `205e680`; the earlier `cadquery2crs-action-decoder` tip is `d1eda9d`. | Reuse and generalize the current B3 bridge/error patterns inside the future shared decoder. No cherry-pick is needed. The old Extrude example is not a full inference engine. |

Do not merge deprecated tokenizer changes, status-independent evaluation, or unproven no-repeat policies into default B4. Retain the historical refs `feature/pointer-v05-edge-diagnosis` (`fa0a565`), `feature/pointer-v05-symbolic-supervision` (`da74625`), and `feature/stageone-constrained-extrude-inference` (`d1eda9d`) even if their worktrees are considered for later cleanup.

## Exact next entrypoints

1. **Canonical B3 representation, supervision, and Python 3.11 CAD execution:** next session create one new development branch/worktree from `cadquery2crs-pointer-b3-hotpath-20261019` at `205e680`; keep that pinned runtime checkout untouched. It already contains `representation/parser_v02.py`, `bindings_v02.py`, `decoder_v01.py`, `runtime.py`, `crs/reconstruction.py`, and `neural_extrude_v01.py`. Consult the current A-line controller `07de5ec` and pinned Native producer `c318398` for execution interfaces; do not alter the running plan or regenerate data during design.
2. **B4 training and causal decoder:** next session branch from `Pointer-CAD-pointer-v05-b4-ddp-training` at documentation HEAD `0666e52` (code baseline `3182811`), retaining its Python 3.9 model environment. Do not start from `Pointer-CAD-pointer-v05-b4-train512-owner-scale` (`2890101`) or an earlier diagnosis branch.
3. Keep the Python 3.9 model and Python 3.11 CAD environments separate when integrating inference. A later narrow runtime boundary may connect them; no environment or production change is part of this map.
