# B4 v0.5 controlled scale-up readiness

## Scope and provenance

This is a manually launched, single-GPU ordered categorical CE experiment based on
`826d65dadf9c35cbcf7a45741f89143c5fd18ac5`. The only imported evaluation
change is tie-aware fixed ranking. No status-only adapter, owner-context change,
no-repeat default, group loss, public grammar change, Native replay or ACP job is
part of this handoff.

The source is the frozen CRS `stage2-expanded9k-v1` (manifest SHA256
`191ff3db07bbf902eec77511df33f2c28e6090f385285f8c3f3869ed5f6b0196`),
the accepted Native V2 v3 publication, the accepted B3 compiler commit
`88bc60c134c30ae131bb8bcf1be9c17f8d7c3e27`, and the certified upstream
eight-view Arrow index. The selected Native manifest had 6,808 accepted
records at selection time (SHA256
`c63384912da374bde46a7976d066992ec03f3dc290f34f8ec6393c09bd6d8b50`).
The A-line v3 manifest subsequently advanced to 8,947 accepted, 140
excluded and zero pending records (SHA256
`b46ade3bedb6d71bcc320586d427d25a1208ad0988af3cfc03d6753607632135`
when checked). All 640 selected records and their five file hashes still
matched the newer manifest. The fixed selection pins its original snapshot in
`config/pointer_v05_scaleup/selection.json`. The selection excludes all source
identities present in the previous 32-record B3 release, so validation cannot
contain a checkpoint-training identity. All 640 selected records have unique
three-part original CAD identities across the split; variants and alternate
images cannot cross it.

These records originate in the upstream Zero2CAD **test** split. The 512/128
division is an internal controlled train/validation split, not a score on the
upstream official test benchmark.

## Prepared data

`scripts/prepare_pointer_v05_scaleup_data.py` selected 512 train and 128
validation identities before expansion into actions. The first 128 train
identities are the pilot subset. The static Native action counts are 2,487
pilot actions, 10,506 full train actions and 2,240 validation actions.
Selection capped records with an EDGE finishing list above 64 or an action
above 2,048 emitted command atoms; 153 records are kept in the stress inventory in
`selection.json`, including long lists. This is an explicit training cap, not
a change to frozen data or the model objective. This cap is on emitted atoms,
not Qwen tokenizer subtokens; Gate 1 measures actual GPU memory. Actual B3 operation/Pointer
counts and split checks are in `dataset-stats.json`.

The accepted B3 publisher is limited to 32 records per release, so the 640
selected examples are compiled as 20 independent, exact-anchor 32-record
overlays under `outputs/pointer-v05-scaleup-data-20261016/releases/`. The
publisher performed the binding and overlay validation before writing each
manifest; no second consumer receipt pass is required for Gate 0.
`index.json` binds every record to its shard, split and published overlay.
The B4 loader reads those overlays and exact execution-local Native banks; it
never reconstructs CAD. It checks every Pointer target index against its exact
CandidateBank before a training action, without rehashing Native packs.
Published overlays persist on AFS in this worktree's ignored `outputs/` and are
deliberately excluded from the compact handoff archive. Do not move the
worktree without regenerating the index paths.

Sixteen extra `check_pointer_v05_release.py` processes were found to be
re-reading already published Native/B3 evidence solely to write consumer
receipts. They had run for approximately 20-35 minutes each and produced no
training artifact or new binding. They were terminated; ten had already
written receipts and the remaining shards were unaffected because their
overlays were complete. The A-line was not touched.

## Manual commands

Run from the shared worktree in a manually allocated ACP shell. The same
PointerCAD Python installation at `/root/miniconda/envs/PointerCAD/bin/python`
is used by the launcher. All training outputs and invocation console logs go
to `/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/<stage>/`.

```bash
cd /mnt/afs/L202500475/Pointer-CAD-pointer-v05-b4-scaleup
bash config/pointer_v05_scaleup_acp.sh preflight
bash config/pointer_v05_scaleup_acp.sh microfit
bash config/pointer_v05_scaleup_acp.sh pilot128
bash config/pointer_v05_scaleup_acp.sh train512
B4_STAGE=microfit B4_CHECKPOINT=/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/microfit/step-00000320.pt bash config/pointer_v05_scaleup_acp.sh evaluate
B4_STAGE=microfit B4_CHECKPOINT=/mnt/afs/L202500475/experiments/pointer-v05-b4-scaleup-20261016/microfit/step-00000020.pt bash config/pointer_v05_scaleup_acp.sh resume
```

The last two commands illustrate the exact evaluated/resumed stage path;
choose a checkpoint that actually exists. `evaluate` writes its report under
the stage's `evaluation/` directory. `resume` writes to the same stage output
and verifies exact model/LoRA tensors and buffers, AdamW, cosine scheduler,
Python/CPU/CUDA RNG, action order and optimizer-boundary cursor. An abrupt
kill during a step loses work since the latest checkpoint; normal SIGTERM or
the configured wall-time margin saves the next completed boundary. Invocations
have separate console logs. A stage never advances to another automatically.
Set `B4_MAX_WALL_SECONDS` to the allocated ACP window in seconds when it is
shorter than the 21,600-second default; the trainer stops and saves a valid
optimizer-boundary checkpoint with a 900-second margin. The timer includes
startup and fixed initial evaluation.

## Decision gates

| Gate | Input | PASS / STOP condition |
| --- | --- | --- |
| 0 | 640 published B3 overlays, fixed split and direct consumer checks | PASS: 512/128 index, target-bank checks, image mapping and representative dataloader inputs passed. |
| 1 | 16-32 clean Pointer targets from several records | In fixed `model.eval()` ranking, strict unambiguous EDGE top-1 approaches or exceeds 90%, BODY/PROFILE remain sensible, all target indices and gradients are finite. Otherwise STOP and inspect saved false predictions/logits. |
| 2 | First 128 train records and same 128 held-out records | Inspect fixed train/validation curves and ordinary unique EDGE ranking against step 0 and matched random `1/N`; no material EDGE learning, nonfinite gradients or runtime instability means STOP. |
| 3 | All 512 train and same 128 held-out records | Report fixed ranking, loss, numeric MAE, bank/list sizes, duplicate-owner effects and runtime. No automatic expansion. |

Gate 1 fits the actual Qwen/LoRA + UV-Net + Native + image path, not a cached
head probe. It selects single EDGE uses from Fillet/Chamfer to avoid the
unresolved ordering semantics of multi-edge Fillets. Gate 2 and Gate 3 are
fresh, independent B4 initializations from the accepted Qwen pretrained
backbone. They do not start from the 32-record checkpoint or Gate 1 weights.
The current 21-target micro-fit spans 19 train records (5 Fillet EDGE, 5
Chamfer EDGE and 10 BODY/PROFILE targets); it is a Gate 1 debugging subset,
not the representative pilot distribution.

The 32-record experiment completed eight passes and 256 optimizer steps with
total loss 5.354 to 1.123, grammar 24.6% to 78.4%, BODY 60.2% to 91.3%,
PROFILE 30.7% to 32.4%, and EDGE 2.0% to 5.3% under historical training
instrumentation. It showed optimization, not full Pointer memorization. Those
train-mode numbers are not directly comparable to this fixed eval's strict
and inclusive top-1 or tie-aware MRR; UV-Net BatchNorm mode matters.

## Runtime and resource estimate

The previous 2,040 action executions took about 1,712 seconds, or 0.84
seconds/action in that diagnostic workload, with 23.53 GiB peak CUDA
allocation. At the same rate, two pilot passes (4,974 actions) would take
about 70 minutes of training actions; two full passes (21,012 actions)
about 4.9 hours. Fixed evaluations, more complex selected actions, image
loading and checkpoint writes add time. These are planning estimates, not
measured scale-up timings. The proposed first allocation is one A100/H100
80GB, 12-16 CPUs, 64-96 GiB host RAM, at least 100 GiB local scratch and
shared AFS. Measure memory and action wall time in Gate 1 before accepting
the resource request for later gates. Multi-GPU is not requested.

The fixed evaluator uses `model.eval()` and checkpoint UV-Net BatchNorm
buffers, BF16 Native encoding, exact execution-local banks, strict and
inclusive top-1, tie-aware MRR, random `1/N` top-1 expectation, per-type and
ordinary unique EDGE groups. It uses teacher-forced GT prefixes; repeated
argmax counts are also teacher-forced diagnostics. The accepted code has no
validated general self-history grammar/count rollout for these 640 records,
so no generated CAD execution score is claimed here.

## Current CPU checks

The read-only preflight passed on the direct published overlays. It read 512
train and 128 validation records, checked every Pointer target index against
its CandidateBank, and ran three real dataloader/model-input samples. Each
sample had eight `[1, 18, 18]` image grids; representative token lengths were
732 and 761. The fixed evaluation inventory covers 251 pilot-train actions and
254 validation actions, including EDGE, FACE, BODY and PROFILE targets. The
full split contains 10,506 train actions, 2,240 validation actions and 24,274
Pointer targets. GPU execution remains untested until the manually launched
ACP smoke.

Fixed evaluation chooses up to two actions per record: one ordinary finishing
EDGE action where available and one FACE/BODY/PROFILE action. It uses all 128
held-out identities at both larger gates and the same 128 pilot training
identities for train-side curves at Gate 3. The full 512-record training
stream is still consumed for optimization. This keeps the repeated fixed
evaluation bounded while retaining non-EDGE ranking coverage.

## Manual launch checklist

1. Confirm `preflight` prints `PASS` for 512 train, 128 validation and CPU model inputs.
2. Request one 80GB GPU and run only `microfit`; inspect peak memory and fixed EDGE training fit.
3. If Gate 1 passes, separately run `pilot128` and inspect fixed validation ordinary EDGE versus initial/random.
4. If Gate 2 passes, separately run `train512`; retain stage outputs and checkpoints on AFS.
5. Use `evaluate` for a saved checkpoint or `resume` after a normal ACP cutoff; pass the matching `B4_STAGE` and checkpoint.

Gate 0, Gate 1 data preparation, Gate 2 data preparation and Gate 3 data
preparation are **READY**. GPU runtime validation remains **PENDING
USER-LAUNCHED ACP SMOKE**. No ACP job or GPU training was launched during
preparation.
