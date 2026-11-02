# Pre-500K unified integration — 2026-11-02

**Go: bounded unified integration experiments. No-Go: full Mixed500K-v3 training/production freeze.** Qwen3.5, production Sketch v2.1 + N1/T1, Pointer A, and GNN candidate/selected-feedback paths are integrated. NURBS role calibration, actual paired EDGE-FACE GPU coverage, and controlled learning evidence remain unresolved. No 500K compilation, epoch, ACP job, Data Session write, v2 index mutation, v3 staging write or split change occurred.

## Provenance and integration

Independent worktree `/mnt/afs/L202500475/Pointer-CAD-unified-integration-20261102`, branch `integration/pre500k-qwen35-sketch21-pointergnn-20261102`.

Actual common ancestor is `43c55ab0642a4b79423d48922e0324760b460357`. Base `7b27e268554feaee77769b3aef36cb2e26c7476b` preserves all 20 inherited production Sketch files; their existing snapshot hashes matched the canonical production worktree. Backbone `c81b1011fe814e619efd0f9d934372b6acbf3814`, Pointer `a06c122f3d6d095cc9885b8a93f26e75405878f7` and `25223b04b0d9520db220f212c3ffb5d8f64e3438` were applied with shared-file semantic conflict resolution. Numeric research `72b73807eb5ef078d28a33132dda7423450173f8` was read as design/evidence; its research patch was not cherry-picked as production implementation. All source branches/worktrees remain intact. The inherited macOS Knowledge Vault is not available on this CCI; local versioned source/reports were used.

## Architecture and default contract

One loader: `backbone_qwen35.build_model`, `Qwen3_5ForConditionalGeneration`, eight RGB views, four-axis mRoPE, existing Attention/DeltaNet cache, language LoRA rank8/alpha32, frozen vision. No Qwen2.5 LoRA/optimizer import, no second loader.

`config/unified/primary.json`: A ON, single-target CE, A+ OFF, random ordering OFF, full historical CandidateBank, GNN ON scale .1, `graph_enriched` selected feedback. OFF/.01/raw controls are separate config files. Legacy generic constructors remain compatible with old tests/checkpoints; the official unified factory/config/trainer entry explicitly applies the integrated defaults and checkpoint loading restores them. No silent GNN-off fallback is used by that entry.

Original v1 (`models/pointercad.py`): raw 128-D UV-Net pointer rows serve scoring and selected-entity CAD feedback; GNN outputs pass through 2048-D decoders and are scattered into curve/face entity token positions. B+ uses typed CandidateBanks and a compact registry/state prefix instead of that dense entity-token stream. The integration therefore does **not** claim bit-identical v1 semantics: raw + .1×128-D graph output enters EDGE/FACE scoring, and raw-selected + .1×graph output enters the existing type-specific feedback projection, accumulating on subsequent autoregressive positions. Existing zero-initialized EDGE owner scoring remains separate; graph feedback does not accidentally inject the owner-only scoring residual. Raw feedback is a real control. The original 2048-D UV-Net graph decoders are not used by this B+ path.

The exact Native edge/face CandidateKeys index graph rows; reverse-edge deduplication is unchanged (`UVNetEmbedder.unique`). Historical rows/bank order remain. Loose edges without graph rows retain raw features. No active-only production filtering. SelectionState is action/list/role local; pairs and Boolean roles retain their semantics.

The 20,445-entry test exposed memory growth from recomputing normalized candidate tensors at every slot. The fix reuses the complete normalized bank tensor within one Action, retaining the autograd graph and all rows. Existing Qwen/Native activation checkpointing is used for this stress case. No bank truncation or data filtering was introduced.

## Numeric and closure changes

N1 is production `ResidualNumericEncoder`: actual Qwen space-token 220 anchor, frozen norm 1.1778525; trainable gate .05; residual gain .1416017264 calibrated from exactly 1,088 numeric values across the existing 48 **training** records. No held-out statistic. All six encoder/gate parameter tensors have nonzero gradients on the first real Sketch minibatch. N0 remains explicit. Numeric feedback is one fixed slot; SI sidecars, curve families, source maps and downstream Pointer remapping remain.

T1 supervision divides SI values by separate role target scales, computes component-reduced MSE, and decodes back to SI before integer rounding, FRAME projection, feedback and Executor. The inherited final-root integer SmoothL1 remains explicitly recorded; discrete count treatment is pending. Length feedback=.05m/target=.1m; angle=pi; direction=1. Primary knot feedback/target and weight/integer targets are explicitly unresolved and fail at required use. Diagnostic overrides (knot=10, weight/integer=1) are labelled uncalibrated and saved in the smoke metadata; they are not production recommendations. Counts are not clamped in the unified path. See `NURBS.md` for domain/multiplicity/periodicity/positive-weight recommendations.

The B+ descriptors contain endpoint source paths and SI values, but no explicit endpoint identity for these records. The compiler now compares only the previous boundary or V0 in the **same action/profile/loop**, with max(1e-18 m, 8 ULP of local point magnitude). It never scans/deduplicates all coordinates, merges loops, averages coordinates, edits CRS/Native assets, or uses the 1e-6m Executor tolerance. Original endpoint floats remain verbatim in `vertex_topology.value_si`; an aliased parser endpoint uses its shared vertex representative, differing only by the recorded floating-point roundoff, not a changed source geometry. All downstream Action boundaries, numeric positions, source maps and Pointer associations are recomputed.

## Validation receipts

**83 unique CPU tests passed**: 81 in `cpu-final.log`, one legacy Qwen2.5 FP32 helper in the unchanged PointerCAD environment, one CPU/Gloo test with local socket access. The final numeric-buffer/config adjustment reran 17 overlapping tests, all passed; do not add those to 83. Initial failures and their logs are retained (scale-config equality fixed; an invalid test filename corrected; old helper used its compatible Transformers environment; sandbox Gloo restriction removed for that test).

Actual CCI device: H100 MIG 3g.40gb, 42,412,802,048 bytes. Final smoke: **five optimizer updates**, eight views each, finite losses and gradients:

| Action | Loss | Full candidate bank | GNN nonzero gradient / changed |
|---|---:|---:|---:|
| First Sketch | 15.23259 | no Pointer | 0/0 (no CAD graph) |
| Later Sketch with CAD state | 19.14474 | 6 | 39/39 |
| EDGE Fillet | 17.34680 | 324 × 12 slots | 56/56 |
| Boolean target/tool | 10.07165 | 56 × 3 slots | 0/0 (BODY-only path) |
| Large-bank EDGE | 63.17152 | 20,445, untruncated | 56/56 |

All 372 language LoRA tensors received gradients (first step's zero-initialized LoRA-B means only 186 have nonzero gradients, subsequent covered steps all 372); numeric encoder 6/6 and relevant Pointer query heads have nonzero gradients. The optimizer explicitly includes graph parameters; per-parameter update receipts are retained. Candidate identity checks and no-repeat finite masks pass. Graph-enriched feedback differs from raw (e.g. later FACE feedback norm delta ≈4.17). Normalized candidate matrix reuse preserves all bank rows. Official save/reload checks **every saved tensor** exactly, including BatchNorm buffers and numeric state.

An earlier failed large-bank invocation had completed four smoke updates before a CUDA allocator failure. Those four are discarded, not part of step zero; final smoke restarted from shared step zero. Thus **nine total integration optimizer updates across attempts**, no Pointer controlled run. Two initial invocations failed before updates (sandbox CUDA and missing paired sample). Logs distinguish attempts.

The existing 136-record Pointer diagnostic cohort has no real EDGE-FACE paired action. Schema fixtures verify repeated FACE/pair semantics on CPU; **real paired GPU coverage is not claimed**. The prepared controlled manifest retains both 10K+ and 20K+ stress records; only the largest was included in this GPU smoke.

Four original CadQuarry records (11 NURBS) now compile and execute: **4/4 closed valid wires and valid faces**, original overlays unchanged, all 16 Pointer mappings retained, exact candidate banks and all downstream Action boundaries checked. Two ordinary Line/Arc/Circle cases also pass. The complete real **17-Action GT fixture** passes the unified v2 worker, real Executor and STEP export; decisions were GT scripted, not learned generation. A separate actual cached model decoder predicts BODY/VECTOR3 for a prescribed Translate action, commits it and exports a partial solid STEP. Neither test establishes generated shape accuracy. No Chamfer/IoU is reported.

Full-prefix versus cached N1/T1 numeric diagnostic at matched SI feedback: **0.508–2.989 mm** scalar differences; hidden relative L2 ≈1.03–1.10%. BF16 equivalence is explicitly rejected. Full-prefix remains the numeric reference; production action cache is independently exercised. Existing Backbone FP32 cache evidence is reused, not rerun.

## Initialization, interfaces and remaining gates

Immutable ID: `pre500k-a8843bcf99455af68fb9d8cb`. Creation code commit `f53bc687c1896079b0f1fb64531f60110fec1412` is recorded separately from the final delivery commit. Later fixes do not change tensor topology. Package includes exactly one step-0 state with fresh LoRA/task heads, N1, anchor/gate/gain/scales, Native/candidate/GNN tensors and buffers; Qwen pretrained weights are referenced at exact revision, not copied. No optimizer is included. Grammar hash is the existing 121-label v0.6 hash; Sketch representation is v2.1.

`unified.factory` -> `backbone_qwen35.load_checkpoint` is the shared initialization path; `train_pointer_v06_ddp.py --unified-initialization` uses it and the existing scheduler/resume protocol. It validates required roles and the published v2.1 selection before training. Inference automatically selects the checkpoint's Sketch grammar. Trainer/runner CLI help and the shared actual loss/forward/reload paths were checked; a unified multi-GPU trainer run was not performed.

Controlled runner is prepared, **not started**: priority four arms ×50=200, or all eight ×43=344, with a hard maximum 350 for the shared program. Same initialization/trainables/buffers, fresh optimizer, identical exposures and per-action RNG; separate teacher-order generator. GNN .1 is primary; OFF is ablation. Raw feedback, .01, A+, random order remain independent switches. Ranking, predicted-prefix recall/exact, regression and full-bank stress are required for promotion.

Remaining gates: real paired GPU case; calibrated knot/weight/count roles and held-out complex-curve execution; controlled GNN/Pointer learning evidence; Mixed500K-v3 publication and final unified L4/L5 pass. Do not launch or publish that final pass from this session. Preserve L0–L3, physical groups, Native CandidateKeys and memberships; recompute Sketch-dependent positions/maps and rebind every use site exactly once in the future pass.
