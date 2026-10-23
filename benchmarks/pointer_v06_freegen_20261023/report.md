# B+ v0.6 Free-Generation Benchmark

## Status

GPU generation has not been run. All GPU measurements and generated quality values are intentionally left unreported until the user starts the ACP commands in [README.md](README.md). No GPU job was started by this preparation work.

## Quality

| Entry point | Complete CAD | Valid partial CAD | First-action failures | New commits | 3D IoU | Family sequence difference | Body count difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| `image_to_cad` | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| `continue_from_state` | not measured | not measured | not measured | not measured | not measured | not measured | not measured |

The eight-sample held-out manifest and all referenced Arrow images, GT CRSs, and GT STEPs were checked on CPU. The geometry evaluator's synthetic same-shape STEP check returned IoU 1.0; this is a software check, not a model result.

## Runtime

| Entry point | Cold end-to-end | Warm mean / median / p90 | Per action | Per atom | Qwen forwards | Native / UV-Net | OCC commit | Peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `image_to_cad` | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| `continue_from_state` | not measured | not measured | not measured | not measured | not measured | not measured | not measured | not measured |

No checkpoint or Processor was loaded for inference in this workspace turn. There are no measured GPU timings, Qwen token rates, or accelerator memory values yet.

## Failure Breakdown

No generation failures have been observed because neither real-checkpoint inference nor ACP execution has started. Runtime failures and model prediction failures will be distinguished in each JSONL result and Trace.

## Prepared Artifacts

- [Eight-sample E1 manifest](manifest.json)
- [Smoke and benchmark commands](README.md)
- Result artifacts after a run: `results.jsonl`, `geometry-results.jsonl`, `summary.json`, `report.md`, and one `generation-trace.json` per sample and mode.
- CPU verification: inference tests 14/14; benchmark tests 5 passed and 1 CadQuery check skipped in the PointerCAD environment; CAD worker tests 22/22 in the CAD environment. The same-shape geometry evaluator was run separately under the CAD environment and returned IoU 1.0. Timeout history retention, missing-GT handling, and synthetic load-failure timing were checked without opening a real model/checkpoint.
