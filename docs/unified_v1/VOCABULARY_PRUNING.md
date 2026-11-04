# Final vocabulary pruning

Authoritative deployed base: `3b0ddfd3f391aa076895cbc8b14548d5b8e54d12` (semantic integration `8de7a3cfa5a87a638b37144304a79a1fc43c1d32`). Independent branch `cleanup/unified-token-vocabulary-final-20261104`. No newer vec contract was found in the completed deployed source.

Format: `unified-cad-10bit-v1-numeric-r2-vocab-r3`. Numerical contract: `unified-cad-10bit-v1-numeric-r2` unchanged.
**1190 → 1172 classes; 148 non-BIN labels + exactly 1024 BIN values.**

Removed (18, zero occurrences in each of Train/Val/Test):

| Tokens | Exact reason |
|---|---|
| LOOP | Every compact loop is LOOP_DELTA; explicit general loops still use `<sl>` |
| NURBS_2, NURBS_3 | Every standalone spline uses NURBS_DELTA_2/3 |
| KNOT_UNIFORM_CLAMPED, KNOT_CUSTOM | Curve NURBS emits KNOT_UNIT_CLAMPED/GAPS; old decoder branches removed |
| NUM_ANGLE | Operation angles use ANGLE_TURNS; compact arc angles have implicit roles |
| NUM_GAP | No numeric_role path returns gap; old knot-gap branches removed |
| NUM_DELTA, NUM_BULGE, NUM_UNIT_GAP | Roles are implicit in compact productions; retain their quantizers unchanged |
| `<body_ptr>`, `<edge_ptr>`, `<face_ptr>`, `<profile_ptr>`, `<sketch_reference_ptr>`, `<resolved_geometry_ptr>` | All certified use-sites are intercepted by compile_record and become PTR_*; lowercase names exist only in decoded IR |
| `<cp>`, `<nurbs>` | Entire local/world NURBS productions are intercepted; `<cp>` only occurs within local source NURBS. Names remain in the expanded IR, not the neural vocabulary |

Static evidence: token_v1.py compile_record/numeric_role/Reader; producer profiles/pointer_v03.py emit_pointer; profiles/base.py local control points; profiles/pointer_v02.py emit_declaration and geometry_parser_v02.py. Original producer root: `/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src/cadquery2crs/representation`.

The first streaming audit remapped the 10 explicit compatibility labels. Producer review then proved 8 inherited IR labels redundant; an unpublished compact staging tar was relabeled once, reusing the full audit. `scripts/remap_unified_vocabulary.py` reproduces the final 18-token cleanup directly in one pass. No CRS recompilation, geometric re-encoding or asset regeneration was needed.

`VOCABULARY_BEFORE.tsv` contains all actual old IDs and full-corpus frequencies. `VOCABULARY_ID_MAP.tsv` explicitly maps every old ID, including REMOVED entries. `VOCABULARY_FINAL.tsv` lists all 1172 classes; `VOCABULARY_NON_BIN.tsv` explicitly lists all 148 non-BIN classes. No illustrative token aliases are used in these inventories.

Retained zero-frequency labels are **current contract support**, not old-checkpoint compatibility. BOS is required at action input. TEXT/TEXT_END encode the JSON-string atom for `Sketch.references[*].mode`: producer pointer_v02.py emits any nonempty string; no finite enum is imposed. Counts for this field are zero for zero2cad, cadquarry and cadevolve in each split (all nine source/split combinations); no TEXT-bearing source record exists to sample. Keep TEXT for supported open modes. Numeric roles NUM_KNOT and NUM_WEIGHT remain reachable in generic NurbsSurface records (u/v knots and rational weights); compact curve splines instead imply knot/weight roles. NUM_LENGTH, NUM_DIRECTION, NUM_SCALAR and NUM_POSITIVE remain explicit generic roles across the operation grammar. `0`–`3` are finite reference role-count labels emitted with category=grammar, not redundant BIN digits. Rare surfaces, general polylines, nonunit weights, periodic/custom splines and operation enums remain supported.

All 113 retained inherited grammar labels (explicit inventory):

```
<arc>
<av>
<bo>
<bool>
<circle>
<dir>
<dr>
<earc>
<ellipse>
<em>
<es>
<extent>
<frame>
<iv>
<line>
<list_sep>
<lv>
<or>
<plane>
<polyline>
<pr>
<pt>
<result_bodies>
<results_end>
<sbool>
<sc>
<se>
<sf>
<sh>
<sl>
<sloft>
<sm>
<sp>
<sr>
<sref>
<ss>
<ssplit>
<st>
<surf>
<sv>
<sw>
<sx>
<vec>
0
1
2
3
AngleExtentDefinition
BODY
BothExtentDirections
CCW
CUT
CW
ClockwiseLoopOrientation
ConeSurface
CounterclockwiseLoopOrientation
CylinderSurface
DistanceExtentDefinition
EDGE
EllipticalConeSurface
EllipticalCylinderSurface
EqualDistanceChamferType
FACE
FromEntityStartDefinition
INTERSECT
JOIN
MODE
NEW_BODY
NONE
NegativeExtentDirection
NoneLoopOrientation
NurbsSurface
OffsetStartDefinition
OneSideFeatureExtentType
OneSideToEntityFeatureExtentType
ParallelOrientationType
PerpendicularOrientationType
PlaneSurface
PositiveExtentDirection
PreserveGeneratedTopology
ProfilePlaneStartDefinition
RESOLVED_GEOMETRY
RotateTransform
Rounded
RuledLoftInterpolation
SELF_FRAME
SKETCH_REFERENCE
Sharp
SmoothLoftInterpolation
SphereSurface
SymmetricFeatureExtentType
TangentChain
ThroughAllExtentDefinition
ToEntityExtentDefinition
TorusSurface
TranslateTransform
TwoDistancesChamferType
TwoSidesFeatureExtentType
TwoSidesToEntityFeatureExtentType
UNION
UnifySameDomain
WORLD_DATUM
XY
XZ
YZ
construction
false
feature_input
projected
right
round
transformed
true
```

Every compiled record was ID-remapped. Only envelope/supervision format, vocabulary and value_ids change. Backbone prefix.input_ids, CandidateBank indices, source legacy positions and all CandidateKeys are not vocabulary IDs and remain unchanged. Action boundaries, sequence lengths, pointer spans, entity_refs, quantization metadata, asset locators and ordered split indexes are preserved.

Model dimensions follow the final vocabulary (1172 embeddings/output classes). Config, payload and checkpoint contract mismatch is rejected; old r2/Grammar/Numeric checkpoints are not compatible continuations. Start from the verified Qwen3.5-2B step-0 with fresh Value head/embedding. No old trained checkpoint conversion was attempted. Unified training was not observed running on the inspected CCI/deployment; ACP-wide job status is not visible from that check. Isolation means any existing old-contract job remains unaffected. Active Image-to-CQ paths are frozen and only shared read-only as asset inputs.
