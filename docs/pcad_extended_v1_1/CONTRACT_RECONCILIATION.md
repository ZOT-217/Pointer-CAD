> 2026-11-07: The strict typed/frame restoration supersedes the WorldDatum and third Sketch PlaneChoice amendments below. See [current contract and verification](STRICT_TYPED_FRAME_RESTORE.md). Historical text is retained for provenance.

> Current dataset-production amendment: [Pruned CRS regeneration](REGENERATION.md). It supersedes historical single-terminal-STEP production constraints. EOS geometry conditioning and all accepted representation rules remain unchanged. Full regeneration is in progress, not a completed release.

# Representation-contract reconciliation — ACCEPTED

**Production follow-up:** the first user-launched batch was stopped after revealing a NURBS surface control-net transform bug and unnamed nonplanar Sketch filters. The earlier READY conclusion was bounded release evidence, not full-corpus certification. See [the minimal fix and restart evidence](PRODUCTION_FIX.md). WorldDatum and the accepted v1.1 design remain unchanged.

**Historical pre-production release check (2026-11-06): READY FOR PRODUCTION.** The WorldDatum frame implementation at `2e40564` is accepted; the fresh producer and actual Qwen checks now pass. See [release evidence](RELEASE_FINALIZATION.md). All previous BLOCKED conclusions at `bf46d16` are historical and superseded. The accepted positive-set and Sketch pruning fixes remain unchanged.

## Authority

The user identified `/mnt/afs/L202500475/PCAD_Extended_v1_1_final_design_execution.md` as the renamed Design Lock. The entire file was re-read. Its actual text still specifies direct WorldDatum construction and a two-branch Sketch PlaneChoice. The latest explicit reconciliation instructions require field-specific datum pointers and Plane-reference pointers and therefore override those conflicting clauses. The [working specification](REPRESENTATION_SPEC.md) records these amendments with precedence and retains the historical source text for provenance. No external source/spec file was edited.

## Implemented

- Sketch PlaneChoice `<pface>` has a field-specific view of planar B-Rep FACE candidates plus XY/YZ/XZ, retaining `CandidateKey.kind=WORLD_DATUM`. Ordinary FACE slots, including Shell/Chamfer, exclude datums. Mirror/Split plane FACE views also exclude datums. Parser-derived field paths control routing; GT slot sidecars do not determine banks.
- PlaneChoice `<pref>` accepts committed Plane3D/PlaneSurface SketchReferences with `feature_input` role, excluding nonplanes and construction-only references. Availability remains after Sketch commit. The same `State.bank` and `candidate_snapshot` helpers supply frozen production and live inference views. No new token, head or persistent candidate entity type was added.
- The shared Pointer Head and selected-embedding feedback use the same field-derived bank name in teacher forcing and free generation. Fixed datum embeddings use the existing lightweight parameter encoder, with all three vectors verified finite and 128-dimensional on CPU.
- `<cref><caxis>` lowers to a persistent CRS Line3D from origin to origin+normalized direction; standalone `<caxis>` stays one-shot. Source finite lines continue encoding explicit endpoints with `<ln>` rather than inferring axis roles.
- ToEntity extents and FromEntity starts are removed from executable productions; source encoding returns named unsupported-variant errors. Runtime support was not expanded. Existing label IDs (`<to>`, `<from>`, `<ch>`) remain reserved; vocabulary remains 96 labels + 1024 bins.
- Each `<cref>` consumes its own `<end>` and the surrounding reference list consumes another; the last declaration ends with `<end><end><es>`. Exact sidecar padding is now `NA`, outside vocabulary/loss/feedback. There is no `<na>` compatibility path. Historical compiled supervision must not be passed to the amended trainer.

## Accepted source-preserving datum mapping

For p_model = scale × (p_source − center), all three source datum geometries are transformed with the existing record transform before candidate encoding. `CandidateKey(WORLD_DATUM, name)` remains immutable. Teacher forcing, inference and selected-candidate feedback share the normalized geometry. Encoder compares against that same transformed datum. Lowerer preserves the original WorldDatum source; a local validation adapter inverse-transforms the comparison geometry and calls the original CRS source validator. Native and B-Rep transforms are unchanged. Details and prior real encode→decode→execute evidence: [WORLD_DATUM_FRAME.md](WORLD_DATUM_FRAME.md).

### Historical bf46d16 blocker (superseded)

The previous fixed-origin implementation could not represent test08219's normalized XY plane at z = −0.17777777777777778 and reported BLOCKED. Its [diagnostic](evidence/reconciliation/normal-offset-blocker.json) records that historical failure; it is not the current behavior. `2e40564` resolved the frame mismatch without changing normalization, source identity or validation semantics. Fresh production and Qwen evidence now verify this same record.

## Historical bounded evidence at bf46d16

[22 focused tests pass](evidence/reconciliation/tests.txt): accepted audit regressions, WorldDatum identity/isolation, ordinary B-Rep Face selection, committed Plane-reference geometry/role filtering, `<caxis>` construction, reference-list termination, `NA`, unsupported variants, frozen/live view equality, and identical teacher-forced/free-generation datum scoring banks and actual feedback. Model-routing tests use the real PCADModel assembly with a tiny deterministic CPU backbone. They are not a Qwen/GPU smoke or learned-generation result.

Exactly one real record received a full normalized encode→decode→execute pass in this reconciliation: validation04342 (Sketch→Revolve→Fillet). Its nonzero center `(0,0,0.055)` and scale `18.181818181818183` move the XZ origin within its plane. The Sketch emits `<pface>` with WORLD_DATUM/XZ, CRS records `WorldDatum: XZ`, all three actions execute and final live Body is `body_000002`. [Evidence](evidence/reconciliation/real-execution.json). At that historical revision, test08219 established the then-unresolved normal-offset blocker with validation only. A preliminary first-Sketch probe on validation04342 exposed CRS's strict origin comparison before tangential canonicalization; its local diagnostic output remains on AFS, but it is not an additional full replay.

No 31-record pilot, corpus scan, Native/RGB/PointCloud regeneration, full-corpus OCC replay, GPU training, ACP job or AOSS publication was run. Existing terminal Native cost/coverage limitations remain unchanged. Old 21/31 production counts and Qwen smoke are historical, not recomputed acceptance evidence for this amended contract. That production hold is now lifted by the release evidence. Historical sidecars and snapshots remain excluded; the current microfit uses newly compiled Train data.

## Current release evidence and changed files

The release check passes 25 focused tests, compiles test08219, reads all three snapshots and performs two actual Qwen forward/backward passes. See [release evidence](RELEASE_FINALIZATION.md) and [exact finalization file list](CHANGED_FILES.txt). No full pilot was repeated. Use `git show --name-only --format= HEAD` for the committed list.
