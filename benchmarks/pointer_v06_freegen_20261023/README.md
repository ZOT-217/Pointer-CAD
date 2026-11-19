# B+ v0.6 Free Generation

The fixed manifest contains eight held-out records from the existing 128-row E1 selection. They span 2, 5, 10, 16, 24, 32, 42 and 47 ground-truth actions, and their continuation prefixes leave at least one future action. The manifest records the exact checkpoint-independent source CRS, Native STEP, Arrow image index, and Prefix length.

The runner loads one checkpoint and one Qwen Processor per process. Each output directory must be new. Every request has its own trace and output directory. `--sample-timeout-seconds` bounds each free-generation request; a timeout is retained as a typed result with the durable Action trace and does not trigger an inference retry.

## Smoke

Run one process per entrypoint on sample 20329:

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
CHECKPOINT=/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 timeout --kill-after=30s 40m /root/miniconda/envs/PointerCAD/bin/python -u scripts/benchmark_pointer_v06_freegen.py smoke \
  --mode image_to_cad --checkpoint "$CHECKPOINT" \
  --output-dir /mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-smoke-20329-image-20261023 \
  --device cuda:0 --cad-python /root/miniconda/envs/cadquery2crs/bin/python \
  --b3-source /mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021 \
  --max-actions 8 --sample-timeout-seconds 1800

CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 timeout --kill-after=30s 40m /root/miniconda/envs/PointerCAD/bin/python -u scripts/benchmark_pointer_v06_freegen.py smoke \
  --mode continue_from_state --checkpoint "$CHECKPOINT" \
  --output-dir /mnt/afs/L202500475/experiment/legacy-outputs/pointer-v06-smoke-20329-continuation-20261023 \
  --device cuda:0 --cad-python /root/miniconda/envs/cadquery2crs/bin/python \
  --b3-source /mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021 \
  --max-actions 8 --prefix-actions 2 --sample-timeout-seconds 1800
```

Run both commands before starting the fixed benchmark. The smoke output includes `results.jsonl`, `summary.json`, `report.md`, `samples/sample-20329/<mode>/generation-trace.json`, and the generated or partial CRS/STEP. `smoke_checks` records checkpoint/Processor, Vision, Native/UV-Net, Qwen, grammar, pointer, numeric, commit, and export evidence. A successful smoke requires a Qwen forward, at least one committed action, and a valid exported artifact; process survival alone is not success.

## Fixed eight-sample benchmark

```bash
cd /mnt/afs/L202500475/Pointer-CAD-bplus-inference-p1-fixes-20261022
CHECKPOINT=/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/training/train2k-ddp2-owner-state-context/step-00010966.pt
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 timeout --kill-after=30s 9h /root/miniconda/envs/PointerCAD/bin/python -u scripts/benchmark_pointer_v06_freegen.py benchmark \
  --manifest benchmarks/pointer_v06_freegen_20261023/manifest.json \
  --checkpoint "$CHECKPOINT" \
  --output-dir /mnt/afs/L202500475/outputs/pointer-v06-freegen-8x2-step10966-20261023 \
  --device cuda:0 --cad-python /root/miniconda/envs/cadquery2crs/bin/python \
  --b3-source /mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021 \
  --max-actions 64 --sample-timeout-seconds 1800
```

The benchmark runs both `image_to_cad` and `continue_from_state` for every manifest row. It materializes the certified Arrow bytes into request-local `view_00.png` through `view_07.png`, then passes only those images and the legal Prefix CRS to the existing inference entrypoints. No GT action, pointer, or supervision sidecar is read by the predictor.

The benchmark uses the same 64-action cap for both entrypoints so the longest 47-action target can finish. Smoke uses the requested 8-action cap. The 1,800-second request deadline applies after the single model load. GNU `timeout` adds a process-group guard for blocked native calls or model loading; if this outer guard fires, the durable trace and console exit status are the timeout evidence, and the process may not reach summary export. ACP start/stop remains manual.

If a selected input is unavailable, the runner tries only the four predeclared held-out E1 fallback IDs in the manifest. It writes the actual sample IDs and replacements to `resolved-manifest.json` and `asset-replacements.jsonl`; it does not scan additional data. Result artifacts are `results.jsonl`, `geometry-results.jsonl`, `summary.json`, and `report.md`.

`geometry-results.jsonl` and the report use direct-coordinate OCC Boolean IoU. The target and generated STEP are imported without centering, scaling, rotation, or best-fit alignment. Complete and partial CAD results have separate IoU rows; each reports measured, eligible, and all-run counts. The report includes family sequence edit distance and body-count differences. It does not report normalized or aligned IoU as if it were direct-coordinate IoU.

## Optional checkpoint comparison

After the final checkpoint run is complete and the GPU budget is available, repeat the benchmark with `step-00009600.pt` and a distinct output directory. Do not mix the two JSONL files.

## Timing and metric protocol

Cold latency starts at script entry before Torch/Transformers imports and ends at the first synchronized result or typed failure. It includes the single checkpoint/model/Processor load; subsequent rows do not receive an invented cold latency. Warm latency starts with a request after model loading and includes eight-view preprocessing/encoding, CAD worker startup and prefix reconstruction, all prediction/grammar/commit operations, final or partial export, and worker cleanup. One-time Arrow extraction to PNG is recorded separately; image decoding/preprocessing and Vision Encoding occur inside every timed request.

CUDA synchronization occurs at phase/action/request boundaries. Qwen forwards use CUDA Events and one later synchronization, without an added synchronization per Token. Qwen input-position counts include the repeatedly processed uncached prefixes. Serialized action Subtokens also include deterministic/bound atoms and head-predicted numbers; they are labeled separately from LM-selected TEXT Subtokens, Grammar Atoms, and committed CAD Actions. Stage timings overlap: predictor host time contains Qwen dispatch/wait, worker parent time contains worker internal time. Do not sum these overlapping columns. Grammar worker time includes current-prefix reparsing and Candidate Binding; begin-action time also includes candidate/snapshot preparation. OCC commit includes lowering, validation, execution, and state update.

Each result records per-request peak allocated/reserved CUDA memory including the already loaded model, and the loaded-model baseline. `summary.json` includes successful/failed warm latency distributions, mean/median/p90, distinct per-attempted-action, per-committed-action and per-atom latency distributions, and GPU/Torch/CUDA information. With eight samples, percentiles are descriptive (nearest rank).

## Console logs

Retain the ACP command's stdout/stderr next to its output. If using `tee`, run `set -o pipefail` first and use a fresh log path in the existing output parent (for example `/mnt/afs/L202500475/outputs/pointer-v06-smoke-20329-image-20261023.console.log`). Do not create the result directory yourself: the runner refuses existing directories to prevent overwriting.

Smoke returns exit code 2 when it cannot demonstrate a real forward, a new committed Action, and a valid CRS/STEP export. The trace and result JSON files distinguish the cause. A load/setup exception retains its typed error, traceback, and cold time until failure in `run-error.json`. Model failures in the batch remain result rows; they are included in completion and geometry denominators.
