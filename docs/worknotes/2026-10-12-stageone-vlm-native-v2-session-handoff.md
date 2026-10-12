# Stage One provisional Native V2 VLM pilot handoff

## Stage B NURBS encoder correction (2026-10-12 late UTC)

The first 2-H100 Stage B run stopped after optimizer step 3, before its first
checkpoint, when rank 1 encountered a valid `NurbsSurface` resolved geometry
in a causal Native V2 state. The original resolved-geometry encoder omitted
this CRS surface type and raised `ValueError`; its output and logs remain at
`/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-B`. That output contains
only `run_data.json`, `metrics.jsonl` and logs; it cannot be resumed. The
frozen CRS and completed Native V2 files were not changed.

The resolved-geometry type table now includes `NurbsSurface` and the two
elliptical CRS surface types. The sketch-reference type embedding keeps its
previous shape. This adds trainable rows to the resolved-geometry embedding,
so **the old Stage A checkpoints are incompatible with the corrected model**.
The Stage B launch gate checks the current trainer and encoder source hashes
and rejects the old Stage A checkpoint. A new Stage A two-GPU smoke,
same-world-size resume comparison, and strict checkpoint reload are required
before retrying Stage B. Use fresh output directories such as
`stageone-vlm-v2-acp-A-nurbs`, `stageone-vlm-v2-acp-A-nurbs-resumed`, and
`stageone-vlm-v2-acp-B-nurbs`. The wrapper refuses an output with existing
training metrics to preserve failed-run evidence.

The ACP wrapper scans the exact selected training actions and fixed held-out
actions for unsupported resolved, sketch-reference, and profile-curve types
before distributed model loading. It saves the coverage report under that
invocation's AFS log directory. The selected Stage B scan admitted 256 train
records plus 128 held-out actions, 4,972 action IDs in total, and found no
unsupported types. The repaired model completed one real eight-view
`NurbsSurface` forward/backward and AdamW step on CCI for
`sample-03127/action 5` (12.04 GiB peak reserved, 2.15 seconds for the action).
The old B's three training steps and loss decline are not quality evidence.

Date: 2026-10-12 UTC. Worktree: `Pointer-CAD-stageone-vlm-native-v2-pilot`.
Authoritative base: `a8d31377`. Reconciliation guidance: `bef37dd`. No ACP job was launched.

## ACP startup fix (2026-10-12 evening)

The user-provided ACP logs fail on both ranks with `ModuleNotFoundError: ijson`
before training. The preceding `PASS` described the snapshot gate only. The
base PointerCAD image on restored CCI also lacked ijson. The additional runtime
requirement is now explicit and pinned to ijson 3.3.0; its CPython 3.9 Linux
x86_64 wheel on shared AFS matches the digest published in the PyPI release
metadata. The offline installation command below verifies that digest and uses
`--no-deps`, preserving the existing VLM/CUDA packages. Each fresh ACP instance
must run the installation in its own PointerCAD environment.

The final runtime preflight on CCI passed in 5.49 seconds, including actual
compiled Flash Attention and DGL CUDA execution and official processor loading.
Missing dependencies are checked before snapshot reads/hashes, and a failed
preflight exits before creating training artifacts or launching distributed processes
(its console log is now retained under the output directory).
The wrapper also checks complete nonempty model files and uses the selected
Python for distributed launch. **19 targeted tests passed**, including missing
ijson, broken compiled extension, missing/empty shard, early wrapper exit,
interpreter consistency, action cursor/prefetch, packed V2, Gate B, and actual
Qwen processor/MRoPE regressions. Python compilation, shell syntax and diff
whitespace checks passed.

Fresh CCI single-GPU smoke completed two optimizer steps, accumulation 2,
two ID-only workers, and four logically consumed actions. Peak reserved GPU
memory was 13.65 GiB; the two optimizer blocks measured 0.668 and 3.003 action/s.
Rank peak RSS was 5.18 GiB and worker RSS approximately 616.5 / 616.3 MiB.
The same pack was hashed once (0.0475 seconds) across all four actions; the
supervision cache retained two records. This is plumbing evidence on small
samples, not a throughput estimate for ACP or evidence of trained inference.

Measured startup phases: snapshot gate 4.19 seconds, manifest index 10.28,
full train grammar scan 74.19, processor load 0.67, model load 40.56, model
shard hashes 39.36 total, Arrow hashes 33.81 total. These are this CCI run's
measurements, including its AFS conditions, not promised ACP durations. No
integrity gate or full grammar coverage was bypassed. Progress now logs every
500 scanned records and each model/Arrow hash.

Evidence and the verified wheel are under
`/mnt/afs/L202500475/experiments/stageone-vlm-v2-runtime-20261012`:
`results.json`, `wheel-provenance.json`, `tests.log`, `preflight-cci.log`,
`snapshot-gate.log`, `smoke.log`, and the fresh checkpoints under `smoke/`.
Strict reload of the new checkpoint passed against exact code/model/data
identities. On an actual FACE-pointer action, deterministic forced-prefix
grammar/pointer/scalar/record output deltas were all zero (tolerance 1e-4).
The reload and conditioning checks are in `checkpoint-verification.json`;
conditioning sensitivity is not evidence of learned geometric reasoning.
ACP two-GPU A and its same-world-size recovery evidence remain required before
B; no ACP job has been launched by Codex.

## Boundaries and code

The trainer remains the official Qwen2.5-VL-3B path in
`models/crs_pointercad/model.py`, `sequence.py`, `training.py`, and
`scripts/train_provisional_v2_vlm.py`. The V2 patch is the packed record
reader in `brep_bridge.py`, the `native_backend=v2` branch in `training.py`,
and the explicit Mirror `PLANE3/mirror_plane` exclusion in `sequence.py`.
The frozen CRS and completed Native V2 record/pack files were not modified.
The provisional manifest is not a Native V2 production release.

## Frozen provisional data

Read-only audit output:
`/mnt/afs/L202500475/experiments/stageone-vlm-v2-provisional-full-20261012`.
All five output files are read-only (0444). `audit_receipts.jsonl` contains
individual accepted/rejected identities, reason or hashes, and eight decoded
RGB view hashes; `audit.json` records audit script SHA256 and Arrow shard hashes
are pinned in `provisional_manifest.json`. It checked pack SHA256/size/CRC,
every member and owner array, finite values, owner adjacency/key sets, causal
steps and no future body, frozen CRS and certification, supervision alignment,
model candidate banks, and certified Arrow images. It can resume from its
receipt journal only before finalization and refuses to overwrite a frozen
manifest.

- Accepted: **7,402 records, 157,202 action examples**; all 7,402 on-disk
  record directories were admitted. Rejected: **1,685**, all missing Native V2
  `record.json` for a frozen identity, with no malformed completed pack found.
- Frozen: 9,087 records, 202,839 actions. Completion is 81.46% by record and
  77.50% by action, so the accepted subset is shorter on average. Operation
  completion ranges from Transform 68.21% and Mirror 71.08% to Revolve 81.82%.
- Grouped split: 6,636 train records / 141,464 actions, 766 held-out records /
  15,738 actions. Split SHA256
  `01112f043ae6d563c5df42f92643b574d676390bd67c8a8772c9607474bd7b7f`.
  Independent verification reports zero cross-split groups after unioning
  original sample, source hash, canonical trajectory, and rounded construction
  geometry over the full frozen 9,087. Each accepted original was unique in
  this snapshot; the grouping rule protects future variants too.
- Model-bank ordering differs from frozen integer ordering for 104,127 BODY
  slots, with 103,110 target-index remaps. RESOLVED_GEOMETRY bank size differs
  for 5,492 slots; 5,359 target indices remap. Every admitted target is present
  exactly once in its legal runtime bank. Training resolves semantic CandidateKey
  and never uses the frozen integer target index. FACE/EDGE/PROFILE and
  SKETCH_REFERENCE banks matched exactly in this audit.
- Explicit omissions: 118 accepted Mirror PLANE3 targets are excluded because
  the Mirror plane/FRAME3 contract disagrees. Marker presence, many Sketch
  numeric literals, variable list length, action skeleton choice, and full
  free-running program generation are outside these supervised heads.

## Model and CCI evidence

Verified shared AFS store:
`/mnt/afs/L202500475/hf-data/models/Qwen2.5-VL-3B-Instruct`.
Pinned Hugging Face commit `66285546d2b821cf421d4f5eb2576359d3770cd3`.
Both safetensors SHA256 values match
`docs/audits/2026-10-07-stage2-qwen25vl-production-integration/backbone.json`.
Rank 0 verifies the model shards, official processor assets, image index,
certification, and 13 Arrow shards at run boundary; ranks receive that exact
identity and verify their own trainable tensor shapes/dtypes.

CCI exposes one H100 **MIG 3g.40gb**, not a full 80 GiB device. Actual
forward/backward and AdamW profiles on Qwen2.5-VL, eight views, and V2:

| Action | B-Rep FACE/EDGE | Supervised slots | Seconds/action | Peak reserved |
| --- | ---: | ---: | ---: | ---: |
| Empty Sketch | 0 / 0 | grammar 33, record 12 | 1.85 cold | 12.86 GiB |
| FACE Sketch | 18 / 36 | pointer 1 | 0.68 warm | 13.15 GiB |
| EDGE Fillet | 110 / 200 | pointer 7, scalar 1 | 0.72 | 13.88 GiB |
| Large Sketch | 1,024 / 2,201 | pointer 1 | 7.23 cold | 20.01 GiB |
| B subset maximum Boolean | 1,512 / 4,100 | pointer 2 | 3.58 cold | 20.72 GiB |

The large action's 505 MiB pack first hash took 3.03 seconds. A 2-worker
DataLoader prefetches only IDs (`prefetch_factor=1`), not ZIP or images. In the
full snapshot smoke, rank RSS peaked at about 5.19 GiB and each worker about
0.58 GiB. An 8 MiB owner cache test produced 233 evictions; rereading the same
state after eviction reused the verified pack receipt and performed no third
full pack hash. The largest admitted raw state features are about 169 MiB,
below the 256 MiB state budget. Decoded NPZ headers and ZIP member sizes are
bounded before allocation. The maximum admitted state (4,856 FACE / 11,698
EDGE, sample-01247/action 73) failed in UV-Net edge-attention allocation with
a CUDA allocator/NVML assertion on the 40 GiB MIG. This is an observed failure,
not a confirmed peak-memory measurement. Stage C requires a successful
forward/backward profile of this action on a full 80 GiB H100 before launch.

Checkpoint format pins ordered grammar classes, source/config/processor hashes,
model and Arrow shard identities, tensor names/shapes/dtypes, data split,
selected train and held-out IDs, optimizer/scheduler config, global step,
logically consumed global action cursor, order prefix hash, per-rank RNG and
rank-local non-backbone buffers (including UV-Net BatchNorm statistics).
The completed single-GPU optimizer-boundary resume test used accumulation 2,
two prefetched ID workers, and consumed exactly actions 0/1/2. Compared with
continuous training at step 2 in the final code, maximum tensor differences
were 9.97e-5 (model) and 7.63e-6 (optimizer); RNG, rank-local buffers, and
action IDs matched within the recorded tolerance. This is bf16
training-path numerical tolerance, not bitwise optimizer equality.
Deterministic eval reload on an actual FACE-pointer action produced zero
grammar/pointer/scalar/record logit delta (tolerance 1e-4). Image swap and
zeroed B-Rep changed both grammar and pointer logits; these are conditioning
checks, not evidence of learned geometric reasoning. The checkpoint has only
two optimization steps and is **not trained inference**.

Final evidence on shared AFS:

- `experiments/stageone-vlm-v2-commit-reference-20261012`: final two-step
  checkpoint, `run_data.json`, and action/RSS/cache metrics journal.
- `experiments/stageone-vlm-v2-commit-resumed-20261012`: resumed action suffix.
- `experiments/stageone-vlm-v2-commit-resume-evidence-20261012.json`: PASS,
  accumulation 2, two workers, global cursor 3, no duplicate/omitted IDs.
- `experiments/stageone-vlm-v2-commit-verification-20261012.json`: strict reload
  PASS and all four head logits delta 0. Also ran the fixed 128 held-out action
  evaluator: 9 operation types, 2,817 grammar targets, 234 pointer slots,
  65 scalar components, and 624 record components. Grammar accuracy was
  0.60%, pointer top-1 19.23%, scalar MAE 1.897 and record MAE 1.575 in raw
  target units. These are smoke-checkpoint plumbing results, with no paired
  pretraining baseline or credible learned-quality claim.
- `experiments/stageone-vlm-v2-split-evidence-20261012.json`: independent
  leakage check PASS.
- `experiments/stageone-vlm-v2-profile-20261012.json`,
  `stageone-vlm-v2-profile-large-20261012.json`,
  `stageone-vlm-v2-profile-b-tail-20261012.json`, and
  `stageone-vlm-v2-extreme-failure-20261012.json`: measured profiles/failure.
- `experiments/stageone-vlm-v2-cache-evidence-20261012.json`: bounded cache
  eviction and revalidation measurements.

Tests: **25 passed** with actual pinned Qwen processor assets; the targeted
gate/cursor/cache tests also passed after the final gate refinements. Python
compilation, shell syntax and `git diff --check` pass.

## Manual ACP stages

Run inside manually allocated ACP GPU instances with the PointerCAD environment
active. The wrapper validates the immutable provisional snapshot and gates;
Codex has not submitted any ACP job.

```bash
# ACP images must install the streaming reader in their own environment.
# This shared wheel is CPython 3.9/Linux x86_64; pip verifies its pinned PyPI hash.
cd /mnt/afs/L202500475/Pointer-CAD-stageone-vlm-native-v2-pilot
/root/miniconda/envs/PointerCAD/bin/python -m pip install --no-index --no-deps \
  --find-links /mnt/afs/L202500475/experiments/stageone-vlm-v2-runtime-20261012/wheels \
  -r scripts/acp/requirements-provisional-v2.txt
export PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python

# Corrected Stage A: manually allocate 2 full H100s, then execute:
OUTPUT=/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs \
  bash scripts/acp/run_provisional_v2_vlm.sh A

# Repeat A from its first optimizer boundary, with the same 2-GPU allocation:
OUTPUT=/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs-resumed \
  bash scripts/acp/run_provisional_v2_vlm.sh A \
  --resume /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/step-00000001.pt

# Produce A recovery evidence (global IDs, tensors, optimizer and per-rank RNG):
"${PYTHON_BIN}" scripts/compare_v2_resume.py \
  --reference /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/stop-00000002.pt \
  --resumed /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs-resumed/stop-00000002.pt \
  --resume-source /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/step-00000001.pt \
  --output /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/resume-evidence.json

# Strict A checkpoint reload on CCI or an available ACP GPU:
"${PYTHON_BIN}" scripts/verify_v2_checkpoint.py \
  --corpus /mnt/afs/L202500475/cadquery2crs-corpus/stage2-expanded9k-v1 \
  --provisional /mnt/afs/L202500475/experiments/stageone-vlm-v2-provisional-full-20261012 \
  --image-index config/stage2_expanded9k_zero2cad_arrow_index.json \
  --arrow-root /mnt/afs/L202500475/hf-data/datasets/Zero-To-CAD-100k \
  --model /mnt/afs/L202500475/hf-data/models/Qwen2.5-VL-3B-Instruct \
  --checkpoint /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/stop-00000002.pt \
  --output /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/checkpoint-verification.json

# Stage B: after 2-GPU A checkpoint and A diagnostics pass, manually allocate 2 H100s:
OUTPUT=/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-B-nurbs \
GATE_A_CHECKPOINT=/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/stop-00000002.pt \
GATE_A_VERIFICATION=/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/checkpoint-verification.json \
RESUME_EVIDENCE=/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/resume-evidence.json \
  bash scripts/acp/run_provisional_v2_vlm.sh B

# Evaluate B after the final held-out metrics are written:
python scripts/check_provisional_v2_gate_b.py \
  --run /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-B-nurbs \
  --provisional /mnt/afs/L202500475/experiments/stageone-vlm-v2-provisional-full-20261012 \
  --checkpoint-verification /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-B-nurbs/checkpoint-verification.json \
  --resume-evidence /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-A-nurbs/resume-evidence.json \
  --output /mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-B-nurbs/gate-b.json

# Stage C: only after the B report says PASS; manually allocate 4 full H100s:
GATE_B_REPORT=/mnt/afs/L202500475/experiments/stageone-vlm-v2-acp-B-nurbs/gate-b.json \
EXTREME_PROFILE=/mnt/afs/L202500475/experiments/stageone-vlm-v2-full-h100-extreme-profile.json \
  bash scripts/acp/run_provisional_v2_vlm.sh C
```

The wrapper now imports the runtime dependencies, checks the local model and
official processor, and probes Flash Attention/DGL CUDA on the allocation's
visible GPUs before the expensive snapshot gate. Distributed launch uses
`PYTHON_BIN -m torch.distributed.run`; the old `TORCHRUN_BIN` override is ignored.
Startup phase logs distinguish runtime/snapshot checks from completed training
steps, and expose grammar scan progress and model/Arrow hash timings. Full
identity verification remains required at each new training run boundary.
Every invocation now writes startup checks, both stdout/stderr, and tracebacks
to `${OUTPUT}/logs/launch-<UTC>-<unique-id>/console.log` while also streaming
to the platform console. Torchrun additionally persists individual rank
stdout/stderr under that invocation's `ranks/` directory (`--redirects 3
--tee 3`). `PYTHONUNBUFFERED=1` enables prompt Python output. Logs are retained
for failed launches and resume invocations with unique paths; the wrapper
continues to exec the chosen Python, preserving its exit code and signals.
`metrics.jsonl` remains the structured training metric journal. No environment
packages changed for this logging patch; checkpoint source identities remain
compatible because the trainer and model code did not change.
The trainer's source hash changed for these progress logs; strict compatibility
continues to reject earlier-code checkpoints. Recreate the bounded A smoke and
its resume/reload evidence with this code before proceeding to B.

A runs 2 optimizer steps on at most 16 admitted action examples. B chooses a
deterministic representative 256 train-record subset, with the fixed 128-action
held-out sample and two epochs, 1 action/GPU forward, accumulation 8, about
303 optimizer steps per epoch (the exact `run_data.json` is authoritative).
C consumes all 141,464 admitted train actions per epoch with the same held-out
set, 1 action/GPU forward, accumulation 8, and 4,421 optimizer steps per
epoch. Wall caps are 0.5h / 6h / 24h respectively; they are stop/recovery
budgets, **not duration estimates**. The two-GPU and four-GPU throughput must
be measured on ACP before schedule or cost commitments. Four full H100s and
at least 64 GiB host RAM are the provisional C allocation assumption; shared
AFS I/O and extreme geometry remain uncertainty. The pilot does not target
16 GPUs.

The historical 1.31 seconds/action and 14.3 hours/epoch on four GPUs are
ideal estimates only and are superseded by the measurements above. They are
not used to promise B/C training duration.

Every 25 B or 250 C steps, log per-head held-out denominators/metrics, action
throughput, GPU allocated/reserved, host/worker RSS, pack rehash time, cache
hits/misses/evictions, and checkpoint. Stop for nonfinite loss/gradient, OOM,
invalid identity, data drift, or wall cap. SIGTERM requests a checkpoint at
the next completed optimizer step. Resume only at the same world size with
identical run configuration and sample order. Gate B promotion requires paired
held-out action loss improvement with positive 90% grouped bootstrap lower
bound, at least 2% relative loss improvement, operation coverage, grammar no
serious regression, and no major regression in sufficiently supervised
pointer/scalar/record heads. Sparse heads report denominators rather than a
false significance claim. Training loss alone cannot authorize C.

Generate each A/B `checkpoint-verification.json` with
`scripts/verify_v2_checkpoint.py`, passing the same corpus/provisional/index/
Arrow/model paths used in training, the final checkpoint, and `--output`.
Verification is a one-GPU eval process and checks checkpoint identities from
the original world size; it does not continue the distributed optimizer.
Use `scripts/profile_provisional_v2_vlm.py --sample-id sample-01247
--action-index 73` with the same data paths and `--output` on a full H100 to
create the mandatory `EXTREME_PROFILE` before C. These commands do not submit
ACP allocations; this CCI has no ACP submission CLI.

## Constrained CAD check and remaining blockers

After B has a credible trained checkpoint, plan a one-step NewBody Extrude
trial using the existing
`cadquery2crs-action-decoder/src/cadquery2crs/neural_extrude_v01.py`
candidate-key bridge and CAD decoder/executor. Adapt its conditioning prefix
to all seven official VLM processor fields, pass eight images through the
frozen visual encoder and MRoPE path, and compare predicted PROFILE,
distance/taper, direction/cleanup against held-out causal states before CAD
execution. The adapter currently calls the old text backbone and its action
skeleton is fixed; it cannot support a free-running CAD generation claim.

**Gate B recommendation: not yet ready to train.** The full read-only audit,
CCI single-GPU smoke, real checkpoint reload, and one-GPU recovery checks pass.
The 2-GPU NCCL Stage A smoke has not run because ACP jobs require manual
launch. The extreme 4,856-face tail failed on the 40 GiB MIG and requires a
successful full-H100 profile before C. No B
held-out learning evidence exists yet. Stage A is prepared for manual launch;
B follows only after its distributed smoke and recovery pass.
