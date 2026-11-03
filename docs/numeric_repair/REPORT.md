# Repair result

**CONFIRMED:** Baseline HEAD `274d22c2359741b179dbf8210605e107facaf4a5`; isolated branch `repair/unified-token-numeric-sketch-20261104` in `/mnt/afs/L202500475/Pointer-CAD-unified-token-numeric-sketch-20261104`. All 114 historical failures reproduced before changes. No original worktree/branch, Exp3, canonical membership, Native/image assets or old supervision was modified.

**FIXED:** All 114 now serialize, decode and parse: Train 106/106, Val 2/2, Test 6/6. The 76 range failures, 33 endpoint-collapse failures and 5 invalid Arc-sweep failures are resolved as compiler failures. All 80 successful controls (64 Train, 8 Val, 8 Test) and the original 7 contract records also pass. No records/actions are omitted. The complete per-record comparison is `BEFORE_AFTER_114.json`.

The codec was selected on Train and frozen before repaired Val/Test evaluation; see `frozen-contract.json`. The same frozen source hash is retained. Source descriptors include ordinary coordinates/lengths to 2.97025 m, operation angles to 376.991 rad, 1e−9 m radii and direction roundoff at ±1.0000000000000002. A redundant Arc center at −70.25 m is derived from chord/sweep, not encoded or clipped. Exact mappings and decoder semantics are in `SPECIFICATION.md`.

## Geometry evidence

| Cohort | Records parsed | All decoded profile faces valid | Source-profile issue, valid generated first solid |
|---|---:|---:|---:|
| Previous failures | 114/114 | 111 | 3 |
| Successful controls | 80/80 | 79 | 1 |
| Original contract | 7/7 | 6 | 1 |

All **1,643** profiles were checked with OCC. There are five invalid raw source faces and the same five invalid decoded faces: **zero newly invalid profiles**. All five generated prefixes execute from empty state to a valid first B-Rep through the existing executor (two actions each), without restoring GT numeric fields. This distinction matters: a valid subsequent solid does not make the intermediate raw face valid.

The three affected historical failures are `sketched_462e18a2_97518`, `sketched_462da47d_67785`, and `cadevolve-100k-ae9cb8a296697fdaf5dc6a27`. The other two are successful-control `sample-60798` and contract `sample-57980`. The existing executor behavior was reused, not modified to hide these results.

This is bounded profile/first-solid validation, **not** full trajectory replay for all 114 records. The new token streams retain all 3,295 actions in the 201-record cohort. They contain 137,442 CAD tokens; largest record is `sample-37226`, 15,526 tokens. These are record lengths, not per-action GPU admission bounds. Eleven focused CPU tests pass, including causal two-head training feedback and same-step unmasked Pointer generation.

## Coordinate comparison

Train-only comparison: 1,302 continuous loops, 17,203 emitted coordinate points. A: revised absolute range; B: offsets from the generated first-point origin; C: selected causal predictive deltas; D: uniform record-wide source Sketch coordinate-cloud scale/center, an **oracle diagnostic only**. D is not a final-B-Rep conditioning input or a production codec. Each loop is checked as a filled contour here; multi-loop profile/hole validity is measured separately above.

| Mapping | Point MAE (mm) | Max physical error (mm) | Max local/accumulated error (mm) | Distinct boundary-vertex collisions | Closed loops | Valid OCC faces |
|---|---:|---:|---:|---:|---:|---:|
| A | .18544 | 18.0334 | 18.0334 | 1,879 | 1,111 | 1,099 |
| B | .48557 | 38.0668 | 38.0668 | 1,537 | 1,273 | 1,269 |
| C | .24790 | 38.0682 | 38.0682 | **0** | **1,302** | **1,297** |
| D, diagnostic | .05840 | 1.5385 | 1.5385 | 205 | 1,276 | 1,269 |

Source points within 1e−12 m are treated as identical for collision counting. Including internal NURBS poles, collision counts are 5,320 / 5,800 / 0 / 1,380. A/B/C each use 34,406 coordinate BINs, with no extra coordinate positions for C. D would additionally require explicit center/scale metadata if implemented; its exact estimated metadata cost is in `RESULTS.json`, and no D stream was used in production. Actual operation-angle turn labels add positions; near-degenerate Arc bulges add an orientation label. Integer counts remain exact base-1024 digits.

Raw delta accumulation was also tested and rejected: it introduced invalid profiles in `sample-10170`, `sample-56233` and `cadevolve-100k-793ccdc7b81aeb6d621fe15c`. Predictive delta feedback removes accumulated drift. Sharing the anchor across the outer loop and holes fixed small NURBS glyph profiles (`sample-76115`); deterministic source reordering/reversal fixed disconnected quantized curve chains in `sample-73050`.

## NURBS precision

`sample-29574`: degree 6, 2,051 poles, 2,058 expanded knots, **513 distinct knots**, zero knot collisions, preserved integer multiplicities, strictly increasing distinct knots, valid OCC curve and closed profile face.

| Metric | Previous v1 | Repaired |
|---|---:|---:|
| 66-sample bidirectional point-to-curve maximum | .1324 mm | **.07335 mm** |
| 129 equal normalized arc-length corresponding-point maximum | 1.106 mm | **.07507 mm** |
| Corresponding-point mean, same arc-length sampling | .612 mm | **.07344 mm** |
| Relative curve-length error | 5.32% | **.001693%** |
| Normalized spline-parameter corresponding-point maximum | not measured previously | .09069 mm |

The previous 1.106 mm number used arc-length sampling; it was not a normalized knot-parameter metric. The latter is now measured separately. Normalized expanded-knot maximum error is .00029664. These sampled distances are not certified Hausdorff bounds.

Two additional existing real CadQuarry NURBS/Arc records have valid profiles and preserved knot structure. However, their maximum corresponding-point errors reach **.66284 mm** and **.29433 mm**, worse than the previous bounded report's maximum .164 mm. Geometry validity improved, but small-pole spline fidelity is not uniformly improved. This is an actual remaining precision limitation.

The 201-record survey found 941 real NURBS occurrences across 35 records, all nonperiodic and unit-weight. **Real periodic/non-unit-weight coverage is unavailable in this bounded cohort**; no full-corpus search was performed. Synthetic periodic and clamped non-unit-weight curves were tested through OCC: both valid, with multiplicities/periodicity preserved and relative length errors .363%/.374%. A separate exact-count test covers **2,046 distinct knots**, exceeding the 1,024-bin vocabulary, with 2,051 poles and 2,058 expanded knots.

## Remaining scope and handoff

**REMAINING:** Large-offset/large-delta physical error can still reach 38.07 mm; two additional real small-pole NURBS examples show precision regressions. Five raw profile faces remain invalid exactly where the source profile faces are invalid, although their generated first solids are valid. This is not a claim of universal geometric accuracy or five repaired source faces.

**UNVERIFIED:** Full 114-record quantized trajectories, actual real periodic/non-unit-weight data, full-corpus compilation and GPU training/admission. No full compilation, asset reconstruction, Native regeneration or GPU job was run. Old incomplete production markers remain intact.

`INTEGRATION.md` gives exact commands and format/vocabulary compatibility requirements. `CHANGED_FILES.txt` lists the committed changes. The compact handoff includes the repair patch, changed source/tests/scripts, bounded manifests, reports and logs; it excludes raw datasets, weights, checkpoints and session transcripts. Session state is preserved separately on AFS using the project-scoped saver.
