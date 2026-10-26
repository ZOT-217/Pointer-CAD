# B+ v0.6 Train500K-Actions — manual four-H100 experiment

**Preparation status: READY FOR 4-GPU SMOKE. No NCCL smoke, GPU training, GPU profiling, or ACP allocation has been run.** Production DDP remains unverified until the prepared real-Qwen NCCL smoke succeeds.

Worktree: `/mnt/afs/L202500475/Pointer-CAD-bplus-v06-train500k-actions-20261026`

Branch: `exp/bplus-v06-train500k-actions-ddp4-20261026`

Parent: `db004c7c02ddbba2238197b84692c3e13651fd1a` (the supplied Batch2 implementation).

The supplied performance worktree remains clean at its original parent commit. No Train8K configuration, checkpoint, selection, historical E1 report, or running job was changed. All experiment artifacts live under:

`/mnt/afs/L202500475/experiments/pointer-v06-bplus-train500k-actions-20261026`

## 1. Frozen data policy and the E1 provenance exception

The splitting unit is **source dataset + UUID**, retaining official source split, source row ID, Sample Key, and variant identity. Exactly one published `000-v000` variant is selected per source. Delivery `group_id` is a storage shard, not a design family. There is no stable cross-UUID parent-design field in the available source metadata; latent geometric or template similarity across UUIDs is not asserted to be isolated.

- **Train:** 22,850 complete official-Train Ready records, **500,015 unique supervised Actions**. All 8,192 frozen Train8K rows are preserved exactly and in order; 14,658 rows are added. The exact threshold is crossed only by the last complete record. Two epochs expose 1,000,030 Actions, but unique training supervision remains 500,015.
- **Internal Dev:** 512 complete official-Train Ready records, **11,482 available Actions**, chosen before additional training rows, outside all Train8K/E1/held-out source UUIDs. Explicitly labeled *Internal Dev*, not official Validation. Monitoring uses the existing fixed-example rule, rather than all 11,482 Actions on every evaluation.
- **Official Validation:** all 9,734 original source identities are reserved and never trained. The Arrow source exists, but no certified B+ v0.6/Native/image evaluation manifest is published in the current stageone release. Internal Dev is therefore the active development set.
- **E1:** all 128 original records, original targets/images, and the 254-Action fixed-example comparison are unchanged. **The existing image index proves these records originate from official Test, despite their historical `zero2cad100k-train` aliases.** E1 is retained for historical comparison; it is not used to select the new checkpoint or tune settings.
- **Final Test reserve:** 645 official-Test sources, frozen by identity before any Test targets are inspected. All 9,087 historically indexed Test sources are conservatively excluded because their experiment exposure is not uniformly recorded. Of the remaining 680 sources, 35 overlap official Validation by UUID and are also excluded. The official Validation and Test splits have 516 overlapping UUIDs overall. Train has zero UUID overlap with either official held-out split.

It is impossible to retain historical Test-derived E1 monitoring and simultaneously claim that **every** official-Test record has only ever been used for final evaluation. This preparation preserves the mandated E1 comparison, explicitly discloses that exception, and reserves a separate unexposed final-Test subset. Results on that subset must be labeled **645-source official-Test final reserve**, not the full 9,767-source official Test split. It is a conservative provenance reserve, not a new random 80/10/10 split or a claim of representative full-Test coverage.

The stageone Train Ready index has 69,793 certified rows. Its source UUIDs are verified against official Train metadata. Seventy-two otherwise eligible official-Train rows share legacy **alias strings**, but not UUIDs, with E1; those are excluded to retain the existing consumer's identity-disjointness contract. The eligible pool is 69,721 records. `data/split-policy.json` lists every such exclusion, every reserved legacy source, all original split references/hashes, and the reviewed frozen development/evaluation manifests.

## 2. Deterministic selection and exact coverage

Seed: `pointer-v06-train500k-actions-20261026-proportional-strata-v1`.

The preparer uses the existing certified index's Action/Pointer counts, lightweight Arrow metadata columns for source operations, and no geometry/image payload scans. It groups the non-nested remainder into coarse Action-count, available source-operation-family, and Pointer-density strata. Within each stratum it ranks Sample Keys by SHA-256, then merges ranks by fractional position in the stratum. This preserves approximately proportional representation instead of assigning equal quotas to rare operations. Internal Dev is frozen first with a separate seed suffix; the train remainder is ranked separately and whole records are retained until the threshold is met. Missing source-operation metadata is recorded, not invented. Exact B+ operation/Grammar/Pointer statistics are computed from selected published overlays; small Native `record.json` metadata supplies state sizes. No assets are replayed, regenerated, or recertified.

| Supervision | Exact targets per epoch |
|---|---:|
| Unique Actions | 500,015 |
| Grammar targets | 11,683,148 |
| Typed Pointer targets | 970,987 |
| BODY | 364,996 |
| EDGE | 296,142 |
| FACE | 23,990 |
| PROFILE | 196,202 |
| SKETCH_REFERENCE | 84,749 |
| RESOLVED_GEOMETRY | 4,908 |

| B+ operation family | Actions | Records containing family |
|---|---:|---:|
| Sketch | 167,769 | 22,850 |
| Extrude | 81,025 | 22,078 |
| Revolve | 83,712 | 17,673 |
| Sweep | 816 | 711 |
| Loft | 662 | 483 |
| Shell | 3,530 | 3,465 |
| Fillet | 9,382 | 8,315 |
| Chamfer | 18,388 | 17,031 |
| Boolean | 93,328 | 20,919 |
| Transform | 40,829 | 8,005 |
| Mirror | 297 | 251 |
| Split | 277 | 265 |

| Size measure | Median | P90 | P99 | Maximum |
|---|---:|---:|---:|---:|
| Actions / record | 18 | 38 | 95 | 629 |
| Command Atoms / record | 626 | 1,334 | 3,339 | 45,538 |
| Atoms / Action | 17 | 80 | 106 | 37,102 |
| Atoms / Sketch Action | 80 | 80 | 198 | 37,102 |
| Pre-action Native entities (faces + edges + loose edges) | 147 | 850 | 6,258 | 28,906 |
| Typed candidate bank size | 7 | 46 | 340 | 20,707 |
| Native record.pack bytes / record | 2,210,558.5 | 11,979,157 | 150,678,944 | 1,383,375,953 |

There are 8,387 records with a candidate bank larger than 128, 21,998 with more than one historical BODY candidate, and one with multiple final result bodies. Historical BODY count is not a count of simultaneously live bodies. Atom counts are serialized supervision Atoms, not Qwen tokenizer positions. Full label counts, Dev summaries, and eligible-versus-selected strata/source-operation distributions are in `data/selection-summary.json`.

## 3. Training configuration and schedule

`config/pointer_v06_train500k_actions.json` and `experiment.json` freeze the settings and artifact hashes. The existing trainer and model builder are used:

- Four DDP ranks on **4 × H100 80GB**, preferably one node; BF16.
- Original local `Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`; fresh LoRA and Native/Grammar/Pointer/numeric/Owner heads. No Train8K checkpoint initialization.
- Existing LoRA rank 8, non-reentrant Qwen/Native activation checkpointing, Native BF16 path, action-count loss normalization, and AdamW defaults remain unchanged.
- Global batch **16 Actions**: four Actions per GPU/update, normally two Batch2 Qwen microbatches per GPU. Guarded pairs use at most 2,304 padded Qwen positions and 1,024 combined Native entities; rejected pairs execute sequentially.
- Two epochs, LR `1e-4`, cosine `T_max=62,502`, original seed `20261016`. No warmup or LR scaling was added.
- `ceil(500015 / 16) = 31,251` updates per epoch; **62,502 total**. Every epoch ends with a 15-Action partial global block; no dropped or duplicated tail Actions. Epoch-end checkpoints: `step-00031251.pt`, `step-00062502.pt`.
- Regular checkpoints every **750** updates, plus initial/evaluation/epoch/final/interruption saves. Existing latest-complete-checkpoint resume restores optimizer, scheduler, per-rank RNG/buffers and Action cursor with provenance checks.
- Fixed train/E1 monitoring every **10,000** updates and at initial/epoch/final boundaries. Internal Dev runs in the same allocation on rank zero: first 128 fixed records at ordinary E1 boundaries, all 512 at each epoch end. Other ranks wait; no extra allocation is needed.
- Final checkpoint policy: minimum **full 512-record Internal Dev mean Action loss** among the two epoch-end checkpoints; ties choose the earlier step. E1 and Test do not select the checkpoint.

**Global batch 16 is different from Train8K global batch 8.** Both dataset size and optimizer batching/exposure differ; the comparison does not isolate dataset size alone.

## 4. One manual bounded real-Qwen NCCL smoke

Run this first on the **same manually allocated four-GPU node** intended for production:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-v06-train500k-actions-20261026
bash config/pointer_v06_train500k_nccl_smoke.sh
```

The wrapper expands to the existing `benchmark_pointer_v06_batch2_ddp.py` under `python -m torch.distributed.run --standalone --nproc_per_node=4`. It passes `--four-gpu-smoke --global-actions-per-update 16 --batch-actions 2 --batch-max-padded-tokens 2304 --batch-max-native-entities 1024 --warmup 1 --iterations 2`. The explicit workload is `data/nccl-smoke-workload.json`; its seven complete source records are referenced by `data/nccl-smoke-selection.json`.

There are **19 distinct workload Actions**, global blocks **16 + 3**. Each pass exercises local full-block counts 4/4/4/4 and partial counts 0/1/1/1, including an idle rank. Dynamic target heads differ: rank 0 EDGE/Owner; rank 1 PROFILE/SKETCH_REFERENCE; rank 2 FACE; rank 3 no Pointer target. One normal warmup pass, one normal measured pass, and one deliberately forced guard-fallback pass produce **six optimizer updates in one model initialization**. All use the exact shared `action_optimizer_update` and DDP wrapper used by production.

Pass criteria include finite gradient norms, a nonzero Owner gradient in the normal measured pass, actual normal Batch2 usage, actual forced fallback, equal replica parameter digests and optimizer/scheduler counts, and peak reserved HBM below 95% of device memory. The smoke uses the production cosine horizon of 62,502 updates. Normal and fallback timings, head signatures, per-rank allocated/reserved HBM, and replica checks are written under `smoke/invocation-*/results/rank-*-results.json`. Console and rank logs include startup failures. The shell has a 1,800-second wall limit with a 60-second TERM grace. It writes no production checkpoint and does not trigger formal training.

The tiny workload gives bounded functional/timing evidence only; it cannot establish full-corpus peak memory or a statistically representative throughput estimate. Do not claim production DDP passed before the smoke's four rank reports succeed. The prior CPU/Gloo tests were not repeated.

## 5. Exact production and resume commands

After manually reviewing a successful smoke, start production on the same allocation:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-v06-train500k-actions-20261026
bash config/pointer_v06_train500k_actions_ddp4_acp.sh
```

The launcher verifies the frozen selection and invokes:

```bash
/root/miniconda/envs/PointerCAD/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 \
  --log-dir "$LOG_DIR/ranks" --redirects 3 --tee 3 \
  scripts/train_pointer_v06_ddp.py \
  --selection /mnt/afs/L202500475/experiments/pointer-v06-bplus-train500k-actions-20261026/data/selection.json \
  --output /mnt/afs/L202500475/experiments/pointer-v06-bplus-train500k-actions-20261026/training/train500k-actions-ddp4-batch16-owner-state-context \
  --require-full-selection --epochs 2 --global-actions-per-update 16 \
  --checkpoint-every 750 --eval-every 10000 --training-metrics loss --lr 1e-4 \
  --internal-dev-evaluation \
  --batch-actions 2 --batch-max-padded-tokens 2304 --batch-max-native-entities 1024
```

`LOG_DIR` is created uniquely by the wrapper for every invocation under the dedicated training output's `logs/launch-...`. Full stdout/stderr, rank logs, `metrics.jsonl`, checkpoints, E1 reports, and separate Internal Dev reports are retained. Internal Dev reports publish atomically; resume also completes a missing final Dev report when the E1 report already exists. The wrapper uses `exec` to preserve trainer exit code/signal behavior. **Resume uses exactly the same wrapper command**; do not copy a Train8K checkpoint into this output.

If the actual four-GPU allocation spans two nodes, run the wrapper on each with `TRAIN500K_NNODES=2`, distinct `TRAIN500K_NODE_RANK=0` and `1`, and the same `TRAIN500K_MASTER_ADDR` and `TRAIN500K_MASTER_PORT`. It launches two local ranks per node, four total, global batch 16. Four one-GPU nodes use `TRAIN500K_NNODES=4`. For the smoke, also set the same fresh shared AFS `TRAIN500K_SMOKE_RUN` path on every node; the reports then share one output directory. Use the same topology for training/resume because local-world-size is checkpoint provenance. No 8- or 16-GPU launch is part of this experiment.

## 6. Evaluation and final-Test procedure

The same teacher-forced metric definitions remain in `owner.fixed_examples` and `owner.evaluate(bn_batch_stats=True)`: mean Action validation loss, Grammar accuracy, strict EDGE top-1 (`groups['type:EDGE']['strict_top1'] / slots`), tie-aware EDGE MRR, scalar MAE, and structured-record MAE (`record_mae`). No historical E1 targets or results are reprocessed.

Manual commands on an already allocated GPU, from the experiment worktree:

```bash
# Existing fixed-E1 evaluator, final training step (31251 selects epoch one).
bash config/pointer_v06_train500k_evaluate.sh e1 62502

# Same fixed-example metrics on the frozen Internal Dev subsets.
bash config/pointer_v06_train500k_evaluate.sh dev128 62502
bash config/pointer_v06_train500k_evaluate.sh dev512 62502

# Existing held-out Sketch termination diagnostic and bounded Free-running path.
bash config/pointer_v06_train500k_evaluate.sh termination 62502
bash config/pointer_v06_train500k_evaluate.sh freegen 62502
```

E1 expands to `scripts/evaluate_pointer_v06_fixed_e1.py --selection <experiment>/data/selection.json --checkpoint <experiment>/training/train500k-actions-ddp4-batch16-owner-state-context/step-00062502.pt --report <experiment>/evaluation/e1-step-00062502.json`. Internal Dev adds `--split internal_dev --dev-record-limit 128` or `512`. The normal trainer already writes monitoring reports; standalone commands are for an explicitly requested replay, not required extra GPU experiments.

The termination manifest is copied byte-for-byte from Train8K: 16 held-out Curve lists across six E1 records, 48 held-out continue/exit decisions, plus nine decisions on `sample-20329` labeled **train diagnostic**. The Free-running manifest is copied byte-for-byte from the existing eight-E1-record benchmark and covers both entrypoints. Budgets remain 64 Actions, 512 Atoms/Action, 8,192 Qwen tokens, reference grammar runtime, cache off, Sketch diagnostics, and 1,800 seconds per request. Ground-truth-prefix termination has a 300-second per-sample bound. These diagnostics do not select the checkpoint.

After training, first freeze the Dev-selected checkpoint **without reading Test targets**:

```bash
/root/miniconda/envs/PointerCAD/bin/python -m scripts.prepare_pointer_v06_final_test lock-checkpoint
```

Once Job C has delivered certified Test packages, bind only the already frozen 645-source reserve:

```bash
/root/miniconda/envs/PointerCAD/bin/python -m scripts.prepare_pointer_v06_final_test bind-test
bash config/pointer_v06_train500k_evaluate.sh final-test
```

Binding reads existing `job-C-test/delivery.jsonl` and certified packages. It never runs Job C or regenerates assets. By default it refuses to bind an incomplete reserve. If production permanently fails some reserved assets, the separately explicit `bind-test --allow-unavailable` option freezes available packages and lists every unavailable source; evaluation reports the full 645-source denominator and missing assets, rather than silently treating the surviving set as the full reserve. The manifest binds the preselected checkpoint SHA-256, training-selection hash, and frozen Test-reference hash. Test evaluation uses **all supervised Actions in the bound Test records**, with unchanged metric calculations; its action sampling differs explicitly from the small fixed-E1 comparison. No Test result feeds training, hyperparameters, or checkpoint selection.

## 7. Runtime, memory, and remaining limitations

The measured historical anchor is **Train2K**, not a completed Train8K throughput result: 46,569.83 training-step seconds / 10,966 updates = 4.246746 seconds/update, with four Actions/rank on two H100s. The approximately 54-hour Train8K figure was a planning estimate. At the historical update time, 62,502 new updates take **73.73 training hours**, plus E1/Dev evaluation, startup, checkpoints, and control/I/O. Plan **65–100 hours elapsed on four H100s** (260–400 GPU-hours), with roughly 75–80 hours as an unaccelerated central planning case. No unmeasured Batch2 speedup is credited. Four ranks may add straggler/collective cost; guarded fallback and large records affect throughput. Six tiny smoke updates are not enough to replace this long-tail estimate.

- Historical peak allocated HBM was about 61.4 GB/rank (57.2 GiB) in the older sequential run. Batch2 HBM on real NCCL is unverified. Guards reject oversized *pairs*; they do not truncate or guarantee that an oversized individual Action fits. The nested Train8K portion already contains an Action of 15,503 Atoms and a state of 20,810 entities; the new selection's maxima are 37,102 and 28,906. No supervision was silently shortened or dropped.
- The existing corpus loader eagerly retains selected overlays on every rank. Selected serialized overlay bytes total **29,192,768,089** (~29.2 GB) before Python-object expansion. Host memory is an additional requirement: provision roughly **1 TiB host RAM** for a colocated four-rank job until actual startup RSS is known. A typical smaller host-memory quota may be a production blocker even with four 80GB GPUs. The seven-record GPU smoke does not certify full-selection host memory. No alternate trainer/data architecture was introduced.
- Reserve about 30 GB for training checkpoints (approximately 90 saves at historical checkpoint sizes) and additional space for logs/evaluation traces. Four-rank checkpoint size and large-tail HBM remain unmeasured.
- Job C completeness affects only final-Test binding. Unfinished CadQuarry, CADEvolve, and official Validation production do not block this preparation.
- Source UUID isolation is exact; cross-UUID design similarity is unknown. The final-Test reserve is conservative and much smaller than the official split. Historical E1/Test provenance prevents a claim that the full official Test split is pristine.

## 8. Reproduction and minimal validation

CPU-only reproduction, from this worktree:

```bash
PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python \
  -m scripts.prepare_pointer_v06_train500k_actions --workers 8
PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python \
  -m scripts.prepare_pointer_v06_train500k_launch
PYTHONDONTWRITEBYTECODE=1 /root/miniconda/envs/PointerCAD/bin/python \
  -m scripts.check_pointer_v06_train500k_manifest
```

Existing lightweight source/selected metadata caches make reruns avoid corpus rereads; frozen JSON writes refuse to replace different content. `selection-plan.json`, `selection.json`, `selection-summary.json`, `split-policy.json`, `fixed-e1-reference.json`, `internal-dev-reference.json`, `official-validation-reference.json`, `test-reference.json`, and the smoke manifests are on AFS. Their hashes are pinned by the checked-in configuration. `selected-metadata.jsonl` contains per-selected-record overlay hashes and target/size metadata.

Validation is limited to manifest/hash/count/group checks, exact nested/E1 row preservation, source split verification, proportional ranking/order invariance, complete/partial Action block accounting, shell/Python syntax, imports and the existing selection loader, plus captured launcher arguments with a stub executable. Small synthetic CPU fixtures check Dev checkpoint choice/tie-breaking, atomic Dev report publication/reuse, missing Test asset rejection, source identity binding, and changed-checkpoint rejection; no real Test targets are read. No prior CPU/Gloo correctness suite was repeated and no model/GPU execution occurred. Receipts, deterministic reproduction log, and the CPU preparation log are under `<experiment>/validation/`.
