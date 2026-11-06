> Current dataset-production amendment: [Pruned CRS regeneration](REGENERATION.md). It supersedes historical single-terminal-STEP production constraints. EOS geometry conditioning and all accepted representation rules remain unchanged. Full regeneration is in progress, not a completed release.

# Manual production and local experiment runbook

**Current production follow-up:** the user stopped the first batch. Use the corrected revision and a fresh output root, as described in [PRODUCTION_FIX.md](PRODUCTION_FIX.md). Old partial shards are retained for diagnosis and must not be mixed into the retry. The existing WorldDatum implementation remains accepted.

Worktree: `/mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1`. Run commands there unless the command uses an absolute script path. ACP jobs are submitted manually by the user; none have been launched by this implementation.

## Prepared membership and resources

Frozen index root: `/mnt/afs/L202500475/mixed500k-v3-geometry-locators-20261104/indexes`.

| Split | Baseline records | Baseline actions |
|---|---:|---:|
| Train | 41,285 | 500,018 |
| Val | 768 | 13,811 |
| Test | 1,536 | 27,050 |

`configs/pcad_extended_v1_1/shards/manifest.json` lists eight existing deterministic complete-record shards, balanced by action counts. Loads: 67,611, 67,611, 67,611, 67,609, 67,609, 67,609, 67,609, 67,610. Rows retain byte-range locators into frozen indexes; source records are not recopied to partition work. Keep the source index paths unchanged. Counts are before filtering/pruning, not hard acceptance targets.

Use the primary account CPU ACP environment with 64 CPUs per job and primary AFS plus authorized `/mnt/aoss` mounts. The environment must supply `/root/miniconda/envs/cadquery2crs` and the read-only runtime `/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src`, as in `scripts/run_pcad.sh`. The launcher sets BLAS/OpenMP threads to one; producer workers are capped by 64, requested workers, affinity and cgroup quota. No GPU is needed.

Paste exactly one of these commands into each separate manually submitted 64-CPU job:

```bash
# Job 0
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 0
# Job 1
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 1
# Job 2
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 2
# Job 3
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 3
# Job 4
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 4
# Job 5
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 5
# Job 6
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 6
# Job 7
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1_1/scripts/pcad_acp_shard.sh 7
```

Equivalent explicit producer invocation for shard 0:

```bash
scripts/run_pcad.sh -m scripts.pcad_shards produce \
  --manifest configs/pcad_extended_v1_1/shards/shard-000.jsonl \
  --output /mnt/afs/L202500475/derived/pcad-extended-v1.1/shards/000 \
  --workers 64
```

The wrapper preserves full console output in `/mnt/afs/L202500475/derived/pcad-extended-v1.1/logs/` with shard, timestamp and process ID. Outputs use distinct numbered shard directories. Existing output directories are refused. Preserve interrupted partial output/logs; rerun that manifest into a new directory using explicit arguments, and use only its completed output as the numbered shard input for merge.

Each retained record contains normalized Native arrays, committed candidate-bank snapshots, normalization/pruning metadata, typed tokens, aligned pointer values, positive keys and reference substep spans. The final event is only `<em>`, with no result pointer. Each attempted record has a retained/filtered index outcome; failures include `filter.json`. `complete.json` is written after all records have outcomes. Failed partial arrays are excluded from publication. Fixed-domain, unsupported variant, missing final STEP and multiple unsampled final Body limitations are record-level filters; review resulting retention by source and operation.

## Merge and publish only after shards finish

```bash
scripts/run_pcad.sh -m scripts.pcad_shards merge \
  --manifests configs/pcad_extended_v1_1/shards \
  --shard-root /mnt/afs/L202500475/derived/pcad-extended-v1.1/shards \
  --output /mnt/afs/L202500475/derived/pcad-extended-v1.1/final
```

Merge requires all planned completion markers and exact membership. It creates Train/Val/Test indexes and reports retained records/actions, source/operation retention and pruned actions, filters, action/record token distributions, maximum bank size and Native throughput. Local bounded merge was exercised: [report](evidence/production-report.json).

After the full shards are actually completed and merged, publish only to this new isolated destination:

```bash
scripts/run_pcad.sh -m scripts.pcad_publish \
  --final /mnt/afs/L202500475/derived/pcad-extended-v1.1/final \
  --output /mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1.1
```

The publisher requires a merged v1.1 completion marker and refuses an existing destination. It copies only retained derived record directories and indexes; RGB stays as source locators and PointCloud is not repacked. Published index paths are relative to the publication root. No publication was performed during implementation.

## Local single-device micro-overfit

`configs/pcad_extended_v1_1/microfit.json` uses local Qwen3.5-2B, rank-8 language LoRA, lambda_pointer=1 and freshly compiled train04851 (Sketch/Sweep) at `outputs/pcad_extended_v1_1/release-final-01/train04851`. It is independent of full production. Current confirmed device is one **H100 MIG 3g.40gb** allocation. The actual two-pass smoke succeeded; optimizer training has not started.

```bash
mkdir -p outputs/pcad_extended_v1_1/microfit-01
scripts/run_pcad.sh --model -m scripts.pcad_train \
  --config configs/pcad_extended_v1_1/microfit.json \
  --output outputs/pcad_extended_v1_1/microfit-01 \
  > outputs/pcad_extended_v1_1/microfit-01/console.log 2>&1
```

This runs 100 single-action optimizer steps cycling over this Train record, including its `<em>` event, and saves `microfit.pt`, metrics and full console logs. `--smoke` instead selects Sketch and Sweep for two forward/backward passes with no optimizer step. The separate `release_smoke.json` selects fresh test08219 Sketch/Extrude and requires `--smoke`; the trainer rejects Test data for optimizer training. Use fresh output directories. No four-GPU launch or ACP submission is embedded in these tools.

After a checkpoint exists, test free generation separately:

```bash
scripts/run_pcad.sh --model -m scripts.pcad_infer \
  --checkpoint outputs/pcad_extended_v1_1/microfit-01/microfit.pt \
  --record outputs/pcad_extended_v1_1/release-final-01/train04851/supervision.json \
  --output outputs/pcad_extended_v1_1/free-rollout-01 --max-actions 16
```

Source RGB conditioning and the existing `normalization.global` transform are read from that record; no target actions or future geometry are supplied. The transform is required explicitly by `rollout()` and written to `normalization.json` alongside normalized generated CRS. Consumers validating that CRS must retain the sidecar and use the frame-aware adapter (or convert geometry back to the source frame). Generated tokens/selected candidates drive actual execution; committed generated geometry supplies subsequent Native. Errors stop with retained event logs, without repair or substitution. Successful smoke and fixed-token live-bridge evidence do not establish learned free-rollout quality.

## Bounded reproduction only when needed

```bash
scripts/run_pcad.sh --model -m unittest \
  tests.test_pcad_extended_grammar tests.test_pcad_extended_feedback \
  tests.test_pcad_extended_execution tests.test_pcad_extended_pruning
scripts/run_pcad.sh -m scripts.pcad_pilot \
  --manifest configs/pcad_extended_v1_1/pilot.jsonl \
  --output outputs/pcad_extended_v1_1/pilot-reproduce
scripts/run_pcad.sh -m scripts.pcad_pilot \
  --manifest configs/pcad_extended_v1_1/coverage-pilot.jsonl \
  --output outputs/pcad_extended_v1_1/coverage-reproduce
```

These replay only the 27+4 main real examples. `followup.jsonl` and `followup-more.jsonl` are the two separately recorded failed supplemental probes. Never substitute full-corpus shard manifests into the OCC replay tool.

Fresh microfit and release-smoke inputs are produced directly with `producer.compile_record()` from the existing pilot rows 18 and 4. See the bounded reproduction command in [release evidence](RELEASE_FINALIZATION.md). Do not rebuild the full pilot or point current configs at historical `compiled-01` sidecars.

The non-noop pruning fixture is explicitly synthetic and excluded from corpus membership. Reproduce it only for this regression:

```bash
scripts/run_pcad.sh -m scripts.pcad_pruning_fixture \
  --manifest configs/pcad_extended_v1_1/pilot.jsonl --record 4 \
  --output outputs/pcad_extended_v1_1/pruning-fixture-reproduce
scripts/run_pcad.sh -m scripts.pcad_pilot \
  --manifest outputs/pcad_extended_v1_1/pruning-fixture-reproduce/manifest.jsonl \
  --output outputs/pcad_extended_v1_1/pruning-execution-reproduce
```
