# WorldDatum record-frame handling — ACCEPT

Base: `bf46d16f27c84b365d20c277c87f8cdfd3d1b35e`. This focused change resolves the reported normal-offset WorldDatum blocker. It does not change global center/scale, numeric domains, vocabulary, Pointer architecture, canonical CRS/assets, or Native/B-Rep transforms.

## Consistent geometry and immutable identity

`CandidateKey(WORLD_DATUM, name, 0)` remains the source identity for XY/YZ/XZ. `datum_frame.model_datum()` applies the existing record transform to canonical `world_datum_geometry(name)`: p_model=s(p_source−c). All three origins become −s·c; unit normals and axes remain unchanged. No tangent-origin substitution is used.

`State.global_transform` carries that same metadata across commits; `FrozenState` takes it from the existing normalization metadata. Both paths use `State.bank` and `candidate_snapshot`. Thus candidate parameters passed to GeometryEncoder, teacher-forced selection, free generation and actual selected-embedding feedback are in the same model frame. Ordinary FACE fields still exclude WorldDatum. Existing shared 128D parameter encoder/Pointer Head and all accepted list/pruning/grammar fixes remain unchanged.

Encoder compares a normalized CRS datum selection against the transformed expected datum, rather than the canonical source-frame plane. Incorrect geometry still fails with `normalization:WorldDatum_geometry_mismatch:<name>`. Lowerer preserves `source={type:WorldDatum,name:...}` with the selected normalized geometry; it never substitutes ResolvedGeometry.

Free rollout now requires the existing `global_transform` explicitly. `pcad_infer.py` reads only RGB locators plus `normalization.global`, and persists the transform as `normalization.json` beside `generated-crs.json`. No target actions, selections or future CAD state are supplied. The generated CRS remains in model coordinates; retain its frame sidecar for validation/physical interpretation. This is propagation of existing record metadata, not a predicted transform or a new normalization scheme.

## Local CRS validation adapter

The upstream Sketch validator has no frame parameter and imports `validate_selection_use` as a module-level function. `datum_frame.validate_feature()` binds only that dependency in a local copy of the existing Sketch validation function. It does not monkeypatch shared globals, edit upstream files, replace the source identity, or skip validation.

For a WorldDatum use, the adapter creates a shallow validation-context view whose selected geometry is inverse-transformed with p_source=p_model/s+c. It then calls the original `validate_selection_use`, including its original `validate_source` and `world_datum_geometry` comparison at source-space tolerance 1e−9. The original normalized geometry is returned to the caller. Non-WorldDatum uses call the original validator unchanged. Other feature handlers use their original validation functions directly. Structure, roles, references, profile and source checks are retained; context bookkeeping remains shared as required. Geometry execution stays in normalized coordinates.

The same adapter is used by static supervision production and action commit. Tests confirm wrong transforms, corrupted offsets and wrong datum names are rejected, source/context selections are unchanged, and the upstream validator still rejects normalized datum geometry when called without the adapter. There is no remaining validator-interface blocker for this pinned CRS runtime.

## Focused evidence

[25 tests pass](evidence/datum-frame/tests.txt), covering:

- XY/YZ/XZ forward transforms and inverse round trips within the existing CRS geometry tolerance;
- identity and zero-center/non-unit-scale cases leaving canonical datum geometry unchanged;
- transformed frozen/live candidate geometry equality and preservation of the frame across successful commits;
- actual normalized datum embeddings through the existing GeometryEncoder, identical teacher/free candidate banks and actual selected-embedding feedback on a tiny CPU backbone;
- WorldDatum source preservation, ordinary FACE isolation, and wrong-frame/geometry/name rejection;
- previously accepted remaining-positive scope, unused Sketch declaration pruning, Plane references, grammar and feedback regressions.

One real full encode→decode→execute record was run: **test08219**, the former nonzero-normal-offset blocker. Center `(0,−3.469446951953614e−18,0.004)` and scale `44.44444444444444` are unchanged. Its model XY origin is `(0,1.5419764230904951e−16,−0.17777777777777778)`. Inverse transformation returns `(0,0,0)` and passes the original WorldDatum comparison. Sketch and Extrude both execute; final live Body is `body_000001`. The selected key is WORLD_DATUM/XY and CRS source is WorldDatum/XY. [Exact evidence](evidence/datum-frame/real-execution.json), [bounded reproducer](evidence/datum-frame/reproduce_real_check.py).

No other real record was replayed. No corpus scan, full-corpus OCC replay, ACP, GPU training, canonical asset modification or Native/RGB/PointCloud regeneration was run. Production retention and throughput were not recomputed. Historical compiled supervision still requires regeneration before use with the amended v1.1 contract; this evidence is scoped to the WorldDatum fix, not full-corpus certification or trained-model quality.

The exact changed-file list is [CHANGED_FILES.txt](CHANGED_FILES.txt). Source evidence and logs also remain under `outputs/pcad_extended_v1_1/datum-frame/` on the primary AFS.
