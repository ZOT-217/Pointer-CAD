# Historical representation-contract reconciliation — bf46d16

**Update: the WorldDatum frame blocker below is resolved.** See [WORLD_DATUM_FRAME.md](WORLD_DATUM_FRAME.md) for the current implementation and focused ACCEPT evidence. Earlier test results and limitations below remain historical.

Date: 2026-11-06. Base: `f3704dac4561aa0dfc59848ce4eaa2632524e62b`, following `989d56a0fe8b6b5bdbf68bf8ab831b35442b62b0`. The two accepted audit fixes remain intact: only Fillet/EqualDistance Chamfer edge lists receive remaining-positive supervision; unused Sketch Profiles/References are pruned before derived rekeying.

## Authority

The user identified `/mnt/afs/L202500475/PCAD_Extended_v1_1_final_design_execution.md` as the renamed Design Lock. The entire file was re-read. Its actual text still specifies direct WorldDatum construction and a two-branch Sketch PlaneChoice. The latest explicit reconciliation instructions require field-specific datum pointers and Plane-reference pointers and therefore override those conflicting clauses. The [working specification](REPRESENTATION_SPEC.md) records these amendments with precedence and retains the historical source text for provenance. No external source/spec file was edited.

## Implemented

- Sketch PlaneChoice `<pface>` has a field-specific view of planar B-Rep FACE candidates plus XY/YZ/XZ, retaining `CandidateKey.kind=WORLD_DATUM`. Ordinary FACE slots, including Shell/Chamfer, exclude datums. Mirror/Split plane FACE views also exclude datums. Parser-derived field paths control routing; GT slot sidecars do not determine banks.
- PlaneChoice `<pref>` accepts committed Plane3D/PlaneSurface SketchReferences with `feature_input` role, excluding nonplanes and construction-only references. Availability remains after Sketch commit. The same `State.bank` and `candidate_snapshot` helpers supply frozen production and live inference views. No new token, head or persistent candidate entity type was added.
- The shared Pointer Head and selected-embedding feedback use the same field-derived bank name in teacher forcing and free generation. Fixed datum embeddings use the existing lightweight parameter encoder, with all three vectors verified finite and 128-dimensional on CPU.
- `<cref><caxis>` lowers to a persistent CRS Line3D from origin to origin+normalized direction; standalone `<caxis>` stays one-shot. Source finite lines continue encoding explicit endpoints with `<ln>` rather than inferring axis roles.
- ToEntity extents and FromEntity starts are removed from executable productions; source encoding returns named unsupported-variant errors. Runtime support was not expanded. Existing label IDs (`<to>`, `<from>`, `<ch>`) remain reserved; vocabulary remains 96 labels + 1024 bins.
- Each `<cref>` consumes its own `<end>` and the surrounding reference list consumes another; the last declaration ends with `<end><end><es>`. Exact sidecar padding is now `NA`, outside vocabulary/loss/feedback. There is no `<na>` compatibility path. Historical compiled supervision must not be passed to the amended trainer.

## Source-preserving datum mapping and exact blocker

For global p′=s(p−c), a source datum plane with unit normal n and n·p=0 becomes n·p′=−s(n·c).

When this normal offset is zero within CRS geometry tolerance, the origin's tangential movement is redundant. Encoder canonicalizes only the plane origin's tangential component and emits `<pface>` with the original datum key. Lowerer records the canonical WorldDatum selection; normal CRS structure/source validation runs unchanged. Source records, normalized selection dictionaries and canonical assets are not rewritten.

A nonzero normal offset cannot be represented by the three fixed model-origin datums and existing two-component in-plane SketchCS origin. Replacing the selected plane with the fixed origin plane changes geometry. Labelling a transformed plane WorldDatum fails the existing CRS source validator. A translated-datum candidate representation would additionally require an agreed transform available consistently to free inference and a CRS source lowering rule. This task does not introduce such conditioning, change global normalization, weaken validation or silently emit `<cplane>`/ResolvedGeometry.

Concrete existing test08219: center `(0, −3.4694e−18, 0.004)`, scale `44.44444444444444`; its source XY plane becomes `z′=−0.17777777777777778`. CRS rejects it with `selection_source_mismatch: selection geometry differs from WorldDatum geometry`. Encoder now reports `normalization:WorldDatum_shift_requires_source_preserving_mapping:XY` before token emission. [Exact geometry and errors](evidence/reconciliation/normal-offset-blocker.json). This record was read and statically validated, not OCC-replayed.

**Decision: BLOCKED.** Fixed-origin datum routing is implemented and tested, but there is no approved general source-preserving mapping for normal-offset cases under the current centered normalization and frozen CRS contract. Acceptance requires an explicit contract decision on this conflict; the code does not hide it with a direct-plane fallback or claim corpus retention.

## Bounded evidence

[22 focused tests pass](evidence/reconciliation/tests.txt): accepted audit regressions, WorldDatum identity/isolation, ordinary B-Rep Face selection, committed Plane-reference geometry/role filtering, `<caxis>` construction, reference-list termination, `NA`, unsupported variants, frozen/live view equality, and identical teacher-forced/free-generation datum scoring banks and actual feedback. Model-routing tests use the real PCADModel assembly with a tiny deterministic CPU backbone. They are not a Qwen/GPU smoke or learned-generation result.

Exactly one real record received a full normalized encode→decode→execute pass in this reconciliation: validation04342 (Sketch→Revolve→Fillet). Its nonzero center `(0,0,0.055)` and scale `18.181818181818183` move the XZ origin within its plane. The Sketch emits `<pface>` with WORLD_DATUM/XZ, CRS records `WorldDatum: XZ`, all three actions execute and final live Body is `body_000002`. [Evidence](evidence/reconciliation/real-execution.json). The other source record above establishes the normal-offset blocker with validation only. A preliminary first-Sketch probe on validation04342 exposed CRS's strict origin comparison before tangential canonicalization; its local diagnostic output remains on AFS, but it is not an additional full replay.

No 31-record pilot, corpus scan, Native/RGB/PointCloud regeneration, full-corpus OCC replay, GPU training, ACP job or AOSS publication was run. Existing terminal Native cost/coverage limitations remain unchanged. Old 21/31 production counts and Qwen smoke are historical, not recomputed acceptance evidence for this amended contract. The prepared production/microfit commands remain on hold; historical sidecars and snapshots are not compatible with this revision.

## Exact changed files

See [CHANGED_FILES.txt](CHANGED_FILES.txt), listing the source, tests, documentation and bounded evidence changed relative to `f3704da`. Use `git show --name-only --format= HEAD` to verify the committed list. `pcad_extended/pruning.py`, its accepted pruning regression, and the approved `S/U` list definitions/operation assignments were not changed.
