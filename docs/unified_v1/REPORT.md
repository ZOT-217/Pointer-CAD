# Implemented result

Pointer selection repair on the independent repair branch is specified in
[POINTER_SELECTION.md](POINTER_SELECTION.md) and validated in
[POINTER_REPORT.md](POINTER_REPORT.md). The original implementation evidence below
is retained as baseline history.

New serializer/decoder, 1178-class unified Label/Value vocabulary, conditional Pointer head, causal feedback, Qwen3.5/Native/GNN loss, inference CAD worker, parallel CPU compiler, resumable DDP trainer, and manual four-GPU launch configuration are implemented. Exp3 and all original supervision/assets remain unchanged.

The seven original records (160 actions / 296 Pointer associations) and three necessary cross-source examples parse successfully. All 12 operation families execute a quantized action on their real original prefix. Two complete quantized programs additionally execute from empty state: sample-13130 (22 actions) and CADEvolve 1e2d22c3f6baf16f9563993f (5 actions). This is codec feasibility evidence, not learned free-generation accuracy or all-corpus CAD certification.

The original Split lowerer omitted the required Plane3D type; the new adapter derives that tag. No GT numerical field is restored during execution. Live worker Sketch→Extrude produces a new Native snapshot; actual model EDGE/FACE/BODY/PROFILE banks match its keys and order.

Six focused tests pass, including same-step Pointer scoring, shifted entity feedback, future-token invariance, exact base-1024 counts, periodic/custom NURBS validity and unmasked generation. A real Qwen3.5-2B Chamfer action ran forward/backward on CPU: Value CE 9.01268, Pointer CE 3.59099, finite nonzero Value/Pointer/GNN/LoRA gradients. Zero optimizer updates. New checkpoint construction/load matched all 654 saved tensors. No GPU job was launched. Real BF16 Qwen cache comparison also completed: incremental/full-forward Value argmax agreed; hidden mean/max absolute differences were .0319/.25 (not exact floating-point equality).

## Bounded token lengths

The seven full records total **10,027 CAD tokens**. Per-action median 19, p95 51, maximum 6,183. Their conditioning prefix is 573 positions. Sample-29574 has 6,708 CAD tokens total and its largest action occupies **6,756 model input positions** including conditioning. No text subtoken expansion or extra pointer-feedback positions occur.

| Operation | Actions | Median CAD tokens | Maximum CAD tokens |
|---|---:|---:|---:|
| Sketch | 54 | 51 | 6183 |
| Extrude | 20 | 19 | 28 |
| Revolve | 31 | 13 | 13 |
| Sweep | 1 | 12 | 12 |
| Loft | 1 | 8 | 8 |
| Mirror | 1 | 15 | 15 |
| Shell | 1 | 13 | 13 |
| Fillet | 5 | 11 | 28 |
| Chamfer | 7 | 19 | 23 |
| Boolean | 27 | 12 | 26 |
| Transform | 11 | 11 | 11 |
| Split | 1 | 43 | 43 |

Final result-root trailers are included in the last action's token count. These are new-codec measurements; no old 79,901-token bound is reused. Full compilation statistics and larger observed actions are in VALIDATION.json.

## Quantization and geometry

Initial range selection inspected the seven real records before implementation: source ordinary coordinates −0.114825…0.133225 m, lengths to .12 m, angles including −2π, unit NURBS weights, knots 0…1, degree 6, 2051 poles and 2058 knots. FIELD_COVERAGE.json adds two CadQuarry and one CADEvolve record and documents the numeric fields/categories. This initial range does not cover the entire corpus; out-of-range failures are retained explicitly.

Across the ten bounded records, emitted coordinate/length MAE is **0.0555 mm**, maximum **1.022 mm**; positive-length MAE **0.0212 mm**. Angle MAE **0.000265 rad**, maximum **0.00595 rad**. Direction component MAE 9.62e−6. Source physical units are retained. No final target B-Rep bounding box is used.

Sample-29574 preserves degree 6 / 2051 control points / 2058 expanded knots. Its OCC curve and closed face are valid. At 129 equal normalized arc-length samples, corresponding-point maximum error is **1.106 mm**, mean **0.612 mm**; relative length error **5.32%**. A separate 66-point bidirectional point-to-curve check has maximum **0.1324 mm**. These are sampled diagnostics, not a certified Hausdorff bound. Fine control-point quantization can add local variation even when the curve remains structurally valid. Two real CadQuarry mixed NURBS/arc loops also form valid closed faces; sampled corresponding-point maxima are at most 0.164 mm.

The new production compiler reports syntax/structural decoding only and performs no full OCC replay. A syntactically accepted general curve can still fail CAD execution; only the bounded geometric tests above were run.

## Production and launch status

The complete canonical compilation attempt finished:

| Split | Canonical records | Encoded records | Explicit failures | Canonical actions retained in index | Max successful input tokens |
|---|---:|---:|---:|---:|---:|
| train | 41,285 | 41,179 | 106 | 500,018 | 19,308 |
| val | 768 | 766 | 2 | 13,811 | 2,568 |
| test | 1,536 | 1,530 | 6 | 27,050 | 5,989 |

Successful Train encodings contain 13,939,187 CAD tokens / 497,904 actions. The remaining 106 failed records account for 2,114 actions and remain explicit in the index. Train failures: 72 out-of-range, 29 collapsed endpoints, 5 degenerate quantized arc sweeps. Val/Test add 2/6 failed records. This is **not a complete training release**.

The largest successful Train action is sample-54578/action8: **18,735 CAD tokens / 19,308 input positions**. Exactly one successful Train action exceeds the configured 16,384-position runtime guard; none in Val/Test. Its full sequence is stored, and training would log a zero-loss sampler slot under the inherited oversized-action policy. This resource choice is explicit and can be increased only for an appropriate allocation.

Canonical Train/Val/Test membership is preserved, and new supervision is written to a distinct AFS prefix. Compilation successes and failures both remain in the canonical index. Full training is blocked until every required record has an accepted new encoding. The current fixed 10-bit mapping can reject out-of-range values, endpoint collapse, or an arc sweep quantized to a degenerate limit. No failed record is truncated, clipped, or silently dropped. See VALIDATION.json and FAILED_SAMPLES.json for final counts and concrete identities.

GPU resource admission remains untested. The prepared single four-GPU smoke includes the real large NURBS and immediately precedes production when the complete data marker exists. The trainer retains the historical explicit zero-loss sampler-slot mechanism for oversized actions, based on new input lengths. Remote deployment did not occur because the collaborator SSH connection was closed. RUNBOOK.md contains exact compilation, launch, resume and inference commands.
