# Local H100 micro-overfit — 2026-11-06

Decision: **PASS for bounded learnability; proceed with CPU derived-data production.** This is one-record memorization, not held-out generalization or successful free CAD rollout.

Data: latest endpoint recovery `endpoint-union-retry-01/records/000233`, original Train record `train05693`. This uses the corrected v1.1 supervision and the saved reconstructed Native. Complete Sketch → Sweep → Fillet → End sequence; 66 label/value targets, six pointer events. Fillet selects from 12 Edge candidates; its remaining-positive groups are 4→3→2→1. Sweep's two banks are singletons, so those two top-1 selections alone are not evidence of discrimination.

Model: real Qwen3.5-2B, existing language LoRA and geometry/two-head model; original eight RGB views. Local H100 MIG 3g.40GB. AdamW learning rate 1e-4, 100 actual optimizer updates (25 cycles). Training step time summed to 105.5 seconds, excluding initialization, evaluation and checkpoint writing. No representation, normalization, loss objective or Native production changes.

The small source changes add detached accuracy reporting and matching before/after evaluations. Seven focused feedback/endpoint/Union regressions passed. Metrics count a pointer correct if its top candidate is in the grammar-approved positive set.

## Same-record evaluation in model.eval mode

| Action | Initial total loss | Final total loss | Final token correct | Final pointer correct |
|---|---:|---:|---:|---:|
| Sketch | 8.619099 | 0.032207 | 48/48 | 0/0 |
| SweepFeature | 10.436565 | 0.001894 | 9/9 | 2/2 |
| FilletFeature | 12.042899 | 0.886773 | 8/8 | 4/4 |
| End | 6.035447 | 0.000516 | 1/1 | 0/0 |

Mean action loss: 9.283503 → 0.230348. Tokens: 0/66 → 66/66. Pointers: 3/6 → 6/6, including Fillet 1/4 → 4/4. Reported final values are evaluation-mode results, not the lower training-mode loss. Teacher forcing uses ground-truth committed state and prior selected candidates. Free autoregressive generation/execution was not run.

Evidence: [summary](evidence/quick-microfit/summary.json), [before](evidence/quick-microfit/evaluation-before.json), [after](evidence/quick-microfit/evaluation-after.json), [100 updates](evidence/quick-microfit/metrics.jsonl). Checkpoint and console are retained locally in `outputs/quick-microfit-01/`; checkpoint is not committed to Git.

Reproduce into a fresh output directory:

```bash
bash scripts/run_pcad.sh --model -m scripts.pcad_train \
  --config configs/pcad_extended_v1_1/quick_microfit.json \
  --output outputs/quick-microfit-02
```

## Next production jobs (manual ACP)

Use the fixed worktree below. Run **one line in each separate 64-CPU ACP job**, with primary AFS and existing AOSS input access. Do not run all lines on one node. At preparation time regenerated shard directories 001–007 did not exist. The producer refuses existing output directories. Do not duplicate any subsequently launched job.

Shard 0 is complete via consolidated/recovered indexes; do not launch shard 0 again. Its final effective index is `/mnt/afs/L202500475/derived/pcad-extended-v1.1/regenerated-01/endpoint-union-consolidated-01/effective-records.jsonl`; final corpus assembly must include that corrected membership rather than the old partial `shards/000` directory.

```bash
bash /mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union/scripts/pcad_regenerate_shard.sh 1
bash /mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union/scripts/pcad_regenerate_shard.sh 2
bash /mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union/scripts/pcad_regenerate_shard.sh 3
bash /mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union/scripts/pcad_regenerate_shard.sh 4
bash /mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union/scripts/pcad_regenerate_shard.sh 5
bash /mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union/scripts/pcad_regenerate_shard.sh 6
bash /mnt/afs/L202500475/Pointer-CAD-pcad-v1_1-endpoint-union/scripts/pcad_regenerate_shard.sh 7
```

No ACP job was submitted and no full dataset was published by this experiment.
