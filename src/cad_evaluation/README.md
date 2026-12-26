# Independent offline evaluation with portable resource budgets

Inference and evaluation are separate commands and phases. The CQ evaluator reads saved programs and verifies cohort completeness. The evaluator uses `sandbox.py` to run `execute_cadquery_worker.py` in isolation and compare the predicted STEP with the reference STEP. The geometry scorer in `geometry/score.py` can also score two STEP files without a CQ program; a PCAD results adapter is not wired yet.

## Inference / resume

Set `CHECKPOINT`, `MODEL`, `INDEX` and `OUTPUT` to absolute paths. The index is the CadQuery baseline's `test_records.jsonl`, not the PCAD training index. Use the active model environment or set `EXP3_PYTHON` to its interpreter.

```bash
scripts/run_cadquery.sh -m cadquery_baseline.inference.generate \
  --checkpoint "$CHECKPOINT" --model "$MODEL" \
  --index "$INDEX" --output "$OUTPUT/generation" \
  --max-new-tokens 2048 --seconds-per-program 120 --resume
```

`--resume` validates the checkpoint/model, selection/order, RGB locators and generation
limits; preserves every flushed record and program (including recorded failures and
truncations); and continues only the remaining records. A partial trailing JSONL line
is retained separately before it is removed from the append position. An interrupted
record without a committed generation row is generated again. Model-load failure on
resume stops the invocation rather than consuming the remaining record slots.

## Offline evaluation

After generation finishes, activate a dedicated CadQuery environment with Bubblewrap installed. `--cad-python` selects the isolated worker interpreter; it defaults to `CAD_PYTHON` or the current Python executable. Keep the worker environment separate from project data.

```bash
PYTHONPATH=src:../CAD-MLLM-Pipeline/src python -m cad_evaluation.evaluate_cadquery \
  --index "$INDEX" --generations "$OUTPUT/generation/generations.jsonl" \
  --output "$OUTPUT/new-evaluation" \
  --workers 4 --occ-threads 1 --cpu-budget 4 \
  --memory-gb 6 --cpu-seconds 45 --timeout 60
```

- `--workers`: independent record workers; no fixed machine-specific maximum.
- `--occ-threads`: OCCT threads per worker, default 1. The worker explicitly initializes
  OCCT's thread pool to this value; BLAS/OMP thread settings do not control OCCT.
- `--cpu-budget`: optional cap inside the detected CPU allocation.
- Without explicit worker count, concurrency is the minimum of CPU budget divided
  by OCC threads and memory budget divided by per-worker memory limit.
- Detection uses CPU affinity, cgroup v2/v1 quotas and memory limits, with OS fallbacks.
  Explicit settings that exceed the detected allocation are rejected.
- Example on 32 CPU cores/256GiB: default 32 × 1, or `--workers 8 --occ-threads 4`.
  More threads do not change metric definitions; test performance for the workload.
- Worker limits remain configurable: address space, CPU seconds, wall seconds. CPU
  time is summed across threads, so increasing threads may exhaust a CPU-time cap sooner.

`settings.json` records the actual budget, concurrency and worker source hash.
`progress.json` records progress; `summary.json` appears when offline evaluation
finishes. Per-record `record.json` and flushed `results.jsonl` retain failures. Chamfer
is saved before IoU, so timeout during IoU preserves completed distance metrics.

Metric formulas, original-frame geometry, tessellation tolerances, 4096 surface
samples, RNG seeds and certified reference selector are unchanged. All records stay
in completion/execution/valid-solid and all-record IoU denominators; conditional
geometry means include explicit coverage. No generated program is repaired.
