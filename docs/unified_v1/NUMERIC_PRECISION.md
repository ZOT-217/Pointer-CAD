# Targeted Numeric-r2 precision audit

The 38.068 mm maximum is a meaningful geometric distortion, not an isolated
translation or an acceptable extreme established by this audit. Four requested
frozen-cohort records exhibit 32–38 mm shape error. Actual post-merge
compile/decode reproduces the previously measured worst vertex errors exactly.
The architecture and frozen Numeric-r2 mappings were not changed.

| Record | Actual max vertex error (mm) | Loop dimensions (mm) | Error / longest record dimension | Error / shortest curve chord |
|---|---:|---|---:|---:|
| sample-74023 | 38.0682 | 30 × 1718.699 | 2.215% | 126.89% |
| sample-45011 | 38.0029 | 45 × 2578.048 | 1.474% | 84.45% |
| sample-33896 | 38.0029 | 45 × 2578.048 | 1.474% | 84.45% |
| cadevolve-100k-3e44783c8d7afe57812a645b | 32.1203 | 12.5 × 1432.358 | 2.242% | 256.96% |

Translation-removed errors equal the listed maxima. The denominator for record
size is the largest dimension of the union of certified feature bounding boxes;
loop dimensions include its explicit vertices/control points. The shortest-chord
ratio expresses local feature scale, not a claim that the narrow width itself
changed by that amount. These are unusually long, narrow features, but long
extent alone does not establish acceptable fidelity. Profile validity and closure
are topological checks and do not excuse this displacement. No broad new search,
new numerical representation, clipping, or GT-dependent decode was introduced.

Two additional real degree-2, three-pole, nonperiodic, unit-weight NURBS were
checked against the previous measured 129 corresponding-point samples. Current
OCC edge bounding boxes supply actual profile dimensions, excluding distant arc
centers (which would incorrectly inflate the denominator).

| CadQuarry record | Error (mm) | Curve control-polygon max span (mm) | Error / curve span | Profile max span (mm) | Error / profile span |
|---|---:|---:|---:|---:|---:|
| sketched_462de491_84189 | 0.662839 | 17.3881 | 3.812% | 59.6586 | 1.111% |
| profiled_462d5f56_50082 | 0.294325 | 19.2235 | 1.531% | 40.4402 | 0.728% |

Previously measured relative length errors are 0.948% and 0.0615%; profile area
changes are about 0.59% and 0.24%. Both source and decoded profiles were valid.
These measurements establish real spline coverage and finite reconstruction;
they do not establish precision suitable for every downstream CAD tolerance.

Evidence: experiment `precision.json`, `logs/precision.log`, frozen Numeric repair
`coordinate-comparison-frozen-detail.json` and `nurbs-additional.json`.
Reproduce with `scripts/run_unified.sh scripts/audit_unified_final_precision.py`.

## Canonical real NURBS coverage

A lightweight recursive metadata scan of all 43,589 canonical CRS records found
13,629 NURBS occurrences in 4,552 records: Train 13,419, Val 56, Test 154. Test was
read only for this requested coverage audit, never for codec parameter choice,
Validation subset selection or hyperparameter selection. There were zero read or
schema failures. No geometry reconstruction or OCC replay was performed.

There are **zero periodic occurrences and zero non-unit-weight occurrences** in
these canonical records. Synthetic tests therefore remain the only coverage for
those cases; real periodic/rational coverage is explicitly unverified.

The maximum distinct-knot count is **2,000**, in the real Train record
`cadevolve-100k-9f277e18a6cfb005f6822875`, action 8 (degree 3, 2,002 poles).
It is the only occurrence above 1,024 distinct knots. The separate contract
record `sample-29574` has 2,051 poles but only 513 distinct knots; large pole and
large distinct-knot counts must not be conflated.

Exact per-record metadata and the targeted summary are persisted in the final
experiment's `metadata/` directory. The compact package includes the summary and
coverage counts, not raw CRS assets.

The metadata scan traverses executed feature definitions (the numerical curve
arguments), not reconstructed Native B-Rep geometry. Its non-unit-weight flag is
`abs(weight - 1) > 1e-12`; the zero count refers to that explicit tolerance.
