# B4 Pilot128: one-epoch nonzero-LR continuation

**Results update, 2026-10-19:** the existing continuation completed step 933,
with 311 additional updates and exact optimizer recovery. Final validation
ordinary unique EDGE is 76/588 and full EDGE strict is 79/1192. See the
[current research status](../stage-one-status.md) for the saved trajectory,
report attribution and limits. Publication did not launch training/evaluation.

At preparation time there was no ACP launch, GPU training, full-model
evaluation, data recertification or new receipt. The implementation below
follows analysis commit `3744047c8b579b48954d669c56c1ce2c3a7e0171`;
its original preparation narrative and decision criteria are preserved.

## Training configuration

| Setting | Value |
|---|---|
| Source | `/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/pilot128/step-00000622.pt` |
| Budget | Global steps **622 → 933**, exactly **311 additional optimizer steps** |
| Data/order | Same 128 records; third epoch, existing `action_order(SEED + 2)` convention; 2,487 actions |
| Accumulation | **8** sequential actions per optimizer update; final block has 7 |
| Optimizer | Original AdamW weights, moments and individual parameter step counters restored |
| Schedule | Explicit new **constant LR `2.5e-5`**; no warmup or cosine continuation |
| Objective/model | Existing ordinary single-positive Pointer CE and all other action-loss terms; unchanged architecture, B-Rep, Query/Key, B3 bindings and CandidateBanks |
| Fixed evaluation | Accepted **E1** at **622, 722, 822, 933**, same fixed train/validation actions and single-action/current-graph batching |
| E1 modes | Whole model eval; only UV-Net BN uses current-input batch statistics; buffers and evaluation RNG restored by the existing evaluator |
| Checkpoints | Existing global interval 25, plus every required E1 boundary and orderly interruption |

The only optimizer-group changes at the parent transition are `lr` and scheduler bookkeeping `initial_lr`; moments, betas, decay and per-parameter counters are loaded exactly before these changes. `ConstantLR(factor=1, total_iters=311)` keeps LR positive for every update. The continuation uses the existing training loop and strict `legacy.resume` / `verify_resume_state` implementation.

## Exact ACP startup command

Execute inside an allocated ACP GPU environment with the existing PointerCAD environment and AFS mounts:

```bash
bash /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-scaleup/config/pointer_v05_scaleup_acp.sh pilot128-continue
```

**Reuse this exact command after preemption.** It selects the highest nonempty published checkpoint in the continuation directory, ignoring temporary files. It never selects an original Pilot128 checkpoint other than the explicitly pinned parent for first initialization. At step 933 the trainer verifies the restored state, completes a missing final E1 if necessary, and exits successfully before another optimizer step. If final E1 already exists it is reused. A completed restart still initializes/restores the model for compatibility checks; it performs no training or new evaluation. No extra trainer arguments are accepted in this launch mode.

Output directory:

```text
/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/pilot128-continuation-lr2p5e-5/
```

Final checkpoint: `step-00000933.pt`. Structured training metrics: `metrics.jsonl`. Full stdout/stderr per invocation: `logs/launch-<UTC>-<unique>/console.log`. The original `pilot128/` checkpoint and metrics are read only. Certified overlays are opened with `read_only=True`, preventing new verification copies.

Each required E1 is saved atomically to `fixed-eval-step-XXXXXXXX.json` after its checkpoint, then appended to metrics. These JSON files are authoritative for the four-point trajectory: a preemption after checkpoint publication can finish the missing evaluation on restart without replaying an optimizer update. Metrics can contain repeated resumed steps/evaluation entries; use the per-step JSON for comparisons.

## Identity and restoration

`config/pointer_v05_scaleup/pilot128_continuation.json` explicitly records the parent identity, original budget/LR, new budget/LR and E1 schedule. The parent metadata canonical SHA256 is `875a0f526558c447c513263891bc13c73858cf51d9265735940066db0a0383aa`. Its old trainer source SHA256 is `4cba7e0178b1b7229be88ee79f0963dc09aeeaa462cb120d84b95fbfb160f42f`.

Before the initial restore, the parent must match its pinned metadata, completed epoch position and consumed-order hash. Runtime metadata must match the original metadata after reversing **only** the declared LR/epoch/step changes and the explicitly recorded trainer-source transition. All original model/loss/data source hashes, parameter shapes/dtypes, base identity and validation action hash remain checked. The existing strict checkpoint loader then restores and verifies model tensors, rank-local BN buffers, optimizer, scheduler, Python/CPU/CUDA RNG and stream position before the new schedule is activated.

Continuation checkpoints record the new configuration, parent/source transition, fixed train action hash and current trainer/helper/launcher/config hashes. Recovery requires exact continuation metadata and state compatibility, including a positive constant LR and `global_step = 622 + ceil(cursor / 8)`. Existing continuation checkpoints also block a direct attempt to reinitialize from the parent. The original experiment is not relabeled as having used the new settings.

The accepted E1 implementation, its loose-edge singleton BN handling and automatic launcher recovery were already present as uncommitted dependencies of the completed Pilot128. Their existing contents are included in this commit so it remains runnable from Git; this task introduces no new model behavior or normalization policy. Unrelated dirty readiness notes and the BN comparison script remain outside the commit.

## Read final E1 results without inference

This exact CPU command prints all four accepted E1 points, including complete EDGE and duplicate categories:

```bash
/root/miniconda/envs/PointerCAD/bin/python - <<'PY'
import json
from pathlib import Path
root = Path('/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/pilot128-continuation-lr2p5e-5')
assert (root / 'step-00000933.pt').is_file(), 'Final checkpoint is missing'
for step in (622, 722, 822, 933):
    report = json.loads((root / f'fixed-eval-step-{step:08d}.json').read_text())
    assert report['global_step'] == step
    for split in ('train', 'validation'):
        result = report[split]
        assert result['model_mode'] == 'eval_uvnet_bn_batch_stats'
        print(f"step={step} {split} action_loss={result['mean_action_loss']:.6f}")
        for name in ('all', 'type:EDGE', 'ordinary_unique_EDGE', 'EDGE/identity:duplicate',
                     'EDGE/identity:unique', 'type:FACE', 'type:BODY', 'type:PROFILE'):
            row = result['groups'].get(name)
            if row is not None:
                print(f"  {name}: strict={row['strict_top1']}/{row['slots']} "
                      f"inclusive={row['inclusive_top1']}/{row['slots']} "
                      f"margin={row['mean_margin']} MRR={row['tie_aware_mrr']:.6f}")
PY
```

Primary baseline at step 622: ordinary unique EDGE **train 104/578, margin −0.980733; validation 76/588, margin −1.324053**. A fitting gain is train **≥133/578 plus improved mean margin**; validation **≥94/588** is worth noting. Both improve: optimization headroom with transferable benefit. Train improves while validation is flat: generalization limitation. Both remain flat with flat margins despite positive LR: prioritize the already proposed minimal candidate identity/context experiment. Duplicate strict accuracy does not veto ordinary EDGE improvements. These are diagnostic heuristics, not statistical significance thresholds.

## Expected resource use and focused checks

Original H100 80 GB measurement: 622 updates / two epochs in **59m55s active time**, peak allocated GPU memory approximately **11.9 GiB**. Half that active duration is **29m57.5s**. Allow **30–40 minutes** for this one-epoch continuation with startup, four E1 points and checkpoint I/O under comparable H100/AFS conditions; reserve **one hour**. External queue, ACP restarts and downtime are excluded. Peak allocation should remain near **12 GiB**; reserved memory was not established here. An available CCI H100 with a continuous 40–60 minute slot would also be adequate, but this task prepares only the manual ACP command.

CPU-only inspection of the real source checkpoint confirmed step 622, epoch 1/cursor 2,487, cosine LR zero, 627 populated Adam states with individual counters spanning 10–622, and matching original tracked source identities before the trainer edit. No full model was constructed for that inspection. Toy checkpoints exercise the actual restore/checkpoint/training-loop control flow; they do not certify future numerical GPU behavior.

Validation completed:

```bash
PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python -m pytest -q tests/test_pointer_v05_continuation.py tests/test_pointer_v05_acp_restart.py tests/test_pointer_v05_scaleup.py
bash -n config/pointer_v05_scaleup_acp.sh
```

**17 tests passed.** Checks cover parent/source rejection, exact model/buffer/moment restoration, unequal per-parameter Adam counters, positive constant LR, recovery after an optimizer-boundary interruption, exactly 311 updates and final step 933, interrupted final E1 recovery, successful repeated completion without another update/evaluation, original artifact preservation, automatic shell checkpoint selection, and existing E1 BN buffer/singleton behavior. The repository's optional historical vault index was unavailable at its configured path; this preparation uses the accepted analysis and local implementation.
