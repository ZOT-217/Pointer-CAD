# Manual production and local experiment runbook

Run from `/mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1`. ACP submission remains manual. No production shards or AOSS publication have been launched by this work.

## Prepared membership

Input indexes: `/mnt/afs/L202500475/mixed500k-v3-geometry-locators-20261104/indexes/`.

| Split | Records before filtering | Actions before filtering |
|---|---:|---:|
| Train | 41,285 | 500,018 |
| Val | 768 | 13,811 |
| Test | 1,536 | 27,050 |

Eight complete-record manifests are committed under `configs/pcad_extended_v1/shards/`. Their action loads are 67,611, 67,611, 67,611, 67,609, 67,609, 67,609, 67,609 and 67,610. Longest records are assigned first to the least-loaded shard with deterministic record-key tie breaks. Each row points to the canonical index byte range, preserving source membership without copying assets. Keep those certified indexes at their existing paths.

## One shard per 64-CPU ACP job

Use the primary account's ordinary CPU ACP environment with the primary AFS and authorized `/mnt/aoss` mount. It must provide the existing `/root/miniconda/envs/cadquery2crs` runtime and the read-only CRS source path used by `scripts/run_pcad.sh`. That launcher limits BLAS/OpenMP threads to one per worker. Worker count is the minimum of 64, requested workers, CPU affinity and cgroup quota; it does not assume that the visible host CPU count is allocated capacity.

Paste one command into each separately submitted 64-CPU job:

```bash
# Job 0
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 0
# Job 1
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 1
# Job 2
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 2
# Job 3
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 3
# Job 4
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 4
# Job 5
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 5
# Job 6
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 6
# Job 7
bash /mnt/afs/L202500475/Pointer-CAD-pcad-extended-v1/scripts/pcad_acp_shard.sh 7
```

For explicit arguments, the equivalent command for job 0 is:

```bash
scripts/run_pcad.sh -m scripts.pcad_shards produce \
  --manifest configs/pcad_extended_v1/shards/shard-000.jsonl \
  --output /mnt/afs/L202500475/derived/pcad-extended-v1/shards/000 \
  --workers 64
```

The wrapper writes complete console logs to `derived/pcad-extended-v1/logs/`, with a timestamp and process ID. Each output directory must be new; existing shards are never overwritten. For an interrupted shard, preserve its partial directory/logs and run the same manifest into a fresh directory. Only completed output belongs at the numbered shard path used for merging.

Each retained record contains `supervision.json`, global/local normalization metadata, per-prefix bank identities, transformed owner NPZ arrays, declared Profile/Reference arrays, and terminal supervision. `records.jsonl` records both retained and filtered outcomes; a failed record has `filter.json`. `complete.json` is written only after every record has an outcome. Partial arrays in filtered record folders are never published.

Missing terminal STEP or multiple unsampled terminal Bodies are explicit asset filters. Fixed-domain and unsupported-runtime failures are also whole-record filters. Inspect the resulting source/operation retention report; baseline counts are not acceptance targets.

## Merge and publish after completion

```bash
scripts/run_pcad.sh -m scripts.pcad_shards merge \
  --manifests configs/pcad_extended_v1/shards \
  --shard-root /mnt/afs/L202500475/derived/pcad-extended-v1/shards \
  --output /mnt/afs/L202500475/derived/pcad-extended-v1/final
```

Merge requires every listed shard's completion marker and exact record membership. It creates Train/Val/Test indexes, filtering outcomes, retained actions/records by split, source and operation retention, action/program token quantiles, largest candidate bank, and measured Native production time/rate. The local bounded merge was exercised; its report is in `evidence/native-production-report.json`. Short-pilot throughput is not a full-run forecast.

Only after actual production completion, publish new derived files:

```bash
scripts/run_pcad.sh -m scripts.pcad_publish \
  --final /mnt/afs/L202500475/derived/pcad-extended-v1/final \
  --output /mnt/aoss/cad-mllm-stageone/derived/pcad-extended-v1
```

The publisher requires the merged completion marker, copies retained derived records only, leaves RGB/PointCloud as original locators, and refuses an existing destination. Published index paths are relative to the publication root. Do not point it at canonical data or unfinished shards.

## Local single-H100 micro-overfit

`configs/pcad_extended_v1/microfit.json` uses Qwen3.5-2B, one device, rank-8 LoRA and the already compiled training record 39428 (Sketch, Extrude, Mirror, Chamfer, Terminal). It is independent of full production. The locally tested device is an H100 MIG 3g.40gb allocation, not an 80GB whole GPU. No optimizer run has been launched.

```bash
mkdir -p outputs/pcad_extended_v1/microfit-01
scripts/run_pcad.sh --model -m scripts.pcad_train \
  --config configs/pcad_extended_v1/microfit.json \
  --output outputs/pcad_extended_v1/microfit-01 \
  > outputs/pcad_extended_v1/microfit-01/console.log 2>&1
```

This performs 100 single-action optimizer steps cycling over the record and saves `microfit.pt` plus all metrics. `--smoke` instead runs two forward/backward passes with no optimizer steps; the configured smoke indices select Mirror and Terminal. Retain full console/metrics logs. A successful smoke is not evidence of learned free generation or overfit convergence.

After a local checkpoint exists, the independent free-generation path is:

```bash
scripts/run_pcad.sh --model -m scripts.pcad_infer \
  --checkpoint outputs/pcad_extended_v1/microfit-01/microfit.pt \
  --record outputs/pcad_extended_v1/compiled-na/records/000000/supervision.json \
  --output outputs/pcad_extended_v1/free-rollout-01 --max-actions 16
```

Only `assets.rgb` is read from that record. New tokens and actual pointer choices drive execution; Native comes from committed generated geometry. Invalid grammar/kernel results stop with an error and retained event logs. There is no automatic candidate replacement or repair. The live bridge was tested with fixed real tokens; learned free-rollout success has not been established.

## Reproduce bounded checks

```bash
scripts/run_pcad.sh -m unittest discover -s tests -p test_pcad_extended_grammar.py
scripts/run_pcad.sh --model -m unittest discover -s tests -p test_pcad_extended_feedback.py
scripts/run_pcad.sh -m scripts.pcad_pilot \
  --manifest configs/pcad_extended_v1/native-pilot.jsonl \
  --output outputs/pcad_extended_v1/pilot-new
```

The pilot replays only the listed 25 records. Do not substitute the full production manifests into this OCC replay tool. Existing full logs and outputs remain under `outputs/pcad_extended_v1/`; selected compact evidence is tracked in the documentation.

The current microfit configuration uses the recompiled `<na>`-aligned record under `outputs/pcad_extended_v1/compiled-na/records/000000`. Producer outputs now include `pointer_values` alongside `value_ids`, with equal lengths.
