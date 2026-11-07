> 2026-11-07: The strict typed/frame restoration supersedes the WorldDatum and third Sketch PlaneChoice amendments below. See [current contract and verification](STRICT_TYPED_FRAME_RESTORE.md). Historical text is retained for provenance.

> Current dataset-production amendment: [Pruned CRS regeneration](REGENERATION.md). It supersedes historical single-terminal-STEP production constraints. EOS geometry conditioning and all accepted representation rules remain unchanged. Full regeneration is in progress, not a completed release.

# Reconciled working contract — 2026-11-06

Authority provenance: the user confirmed `/mnt/afs/L202500475/PCAD_Extended_v1_1_final_design_execution.md` is the renamed Design Lock. It was re-read in full. Its on-disk contents still contain the earlier direct-WorldDatum/two-branch PlaneChoice rules. The user's explicit reconciliation instructions and the two accepted audit fixes override those conflicting clauses below. Original file is unchanged; its previously copied contents remain in commit `f3704da`.

**WorldDatum frame reconciliation: ACCEPT.** The existing record transform now applies consistently to candidates, encoding, execution and source validation; [focused evidence](WORLD_DATUM_FRAME.md). This resolves the former normal-offset blocker, without claiming full-corpus production or model convergence.

Current amendments (precedence over the historical text below):

1. Remaining-positive supervision applies only to Fillet and EqualDistance Chamfer edge lists. All other pointers are singleton. Individual unused Sketch Profiles/References are removed before rekeying; Sketch commits remain atomic.
2. Sketch PlaneChoice is `<pface>` | `<pref>` | `<cplane>`. Its `<pface>` view includes eligible planar B-Rep FACE and immutable XY/YZ/XZ WORLD_DATUM keys with geometry transformed into the record frame. Ordinary FACE slots exclude datums. `<pref>` admits only already committed Plane3D/PlaneSurface references with `feature_input` role. No new pointer token/head is introduced.
3. The compiler preserves datum source identity. All three canonical source datums are transformed with p_model=scale*(p_source−center), including their origin, before candidate encoding/selection. Encoder compares normalized selection geometry with this transformed expectation. A local Sketch-validation adapter inverse-transforms only datum selection geometry for the original CRS source comparison; source type/name and all other validation stay unchanged. Runtime and free inference carry the same existing record transform across commits. No direct-constructor fallback or source/asset mutation occurs.
4. `<cref><caxis>` is a persistent axis represented by CRS Line3D (origin to origin+unit direction). One-shot `<caxis>` outside `<cref>` stays nonpersistent. Existing finite Line3D source references encode as `<ln>`; no inferred role conversion.
5. Unsupported ToEntity extents / FromEntity starts are absent from executable productions and rejected at source encoding. Existing token IDs stay fixed; reserved labels do not imply runtime support.
6. `<cref>` owns one `<end>`; the enclosing reference list owns another. After the last declaration, the suffix is `<end><end><es>`. The exact aligned sidecar padding literal is `NA`, absent from the vocabulary and from all losses/feedback. Old `<na>` sidecars must be regenerated; there is no compatibility alias.

7. Endpoint encoding absorbs at most four binary64 endpoint ULPs, without changing fixed domains or bins. Boolean Union admits an empty target list only when tools contain at least one Body, matching existing CRS semantics. Singleton supervision, tokens and terminators are unchanged. See [endpoint/Union remediation](ENDPOINT_UNION_REMEDIATION.md).

The [executable grammar](OPERATION_GRAMMAR.md) and [numeric contract](NUMERIC_AND_NORMALIZATION.md) reflect these amendments. No full production/training run may use historical pilot supervision as if it had the amended contract.

---

## Historical design text (overridden only by the amendments above)

PCAD Extended v1.1 — Final Design & One-Pass Codex Execution Contract
Status: Design freeze for implementation
Date: 2026-11-05
Purpose: This document supersedes the conflicting clauses in PCAD_Extended_V1_Representation_Spec_FINAL.md and its earlier execution handoff. It is the authoritative specification for the next implementation. The earlier spec remains the source for unchanged operation parameter semantics and CRS v0.7 details only.
Execution principle: one integrated Codex task, not seven separately gated phases. Implement the changes together, reuse the existing pipeline, run one bounded end-to-end pilot, then prepare/start the full derived-data processing as resource availability permits. Do not turn validation into a multi-day project.

0. Locked decisions at a glance
Area	Final decision
Backbone / model heads	Existing Qwen3.5-2B; one Label/Value head + one shared 128D Pointer query head
Sketch references	Create each persistent Sketch Reference as an explicit, independent vector sub-step within the Sketch Action; it becomes selectable only after commit
Pointer declaration	Explicit typed pointer tokens; token type determines the candidate bank
Pointer types	<pedge>, <pface>, <pbody>, <pprof>, <pref>; do not add a separate <pplane>
Sketch plane choice	Either point to an existing planar B-Rep Face using <pface>, or directly construct the plane/frame using <cplane> and its parameters. Existing Sketch CS fields remain; no new Plane/CS pointer head or special bank
Direct geometry	Use explicit constructor tokens such as <cplane> and <caxis>; remove <pd> completely
NA	May appear only in aligned sidecar/padding arrays for positions without a Pointer event. It is not a model token and is never predicted or given Pointer loss
Sketch snapping	Completely removed. No point-to-edge/vertex snapping and no <pe>/`<pd>` at ordinary Sketch curve points
Numeric vocabulary	1024 shared numeric bins; improve semantic slot names in compiler/config, not by adding role tokens
NURBS degree	Seven discrete grammar tokens <deg1> … <deg7>, not numeric bins
Final result	Remove terminal <res> Pointer selection. Prune non-result construction branches at dataset derivation; end program with <em>
Pointer loss	Pointer-CAD v1 sigmoid contrastive loss, not single-target softmax CE
Single-entity Pointer	Exactly one GT positive; all other current candidates are negatives
Unordered multi-entity list	At step t, positives are the remaining GT targets after the teacher-forced GT prefix; feedback remains the next GT candidate in source order
Geometric-equivalence mining	None. Do not infer extra positives from coplanarity, collinearity, executability, or locator similarity
Unknown labels	None in v1.1. Use the deterministic GT rule above
Hard masks	No EDGE–FACE incidence mask and no no-repeat mask at inference. The remaining-target positive set is a training target, not an inference-time mask
Selected feedback	Feed the actual selected candidate embedding, never the predicted query vector
Source data	CRS v0.7 and canonical splits remain frozen. Pruning is a derived training representation, not an upstream CRS edit
Native / RGB / PointCloud	Reuse existing valid assets and transform where mathematically correct; do not rebuild RGB/PointCloud


1. Relationship to the previous specification
Use PCAD_Extended_V1_Representation_Spec_FINAL.md for all unchanged details, including:
- the 12 supported operation families and their CRS v0.7 execution semantics;
- the two-head Qwen architecture and 128D candidate embedding interface;
- FACE/EDGE/BODY/PROFILE/SKETCH_REFERENCE encoder design;
- global normalization + local Sketch normalization;
- 1024-bin quantization domains, except the degree slot which is replaced by discrete tokens;
- NURBS control point, knot, and weight representation;
- action-level parse → bind → Action IR → execute → commit flow;
- source immutability, AFS/AOSS isolation, ACP manual-launch constraints.
Where the previous specification conflicts with this document, this v1.1 document wins. In particular, all old <pe>/`<pd>` generic-pointer semantics, in-Sketch <ref> declaration semantics, <res> terminal grammar, CE Pointer loss, and degree-bin rules are superseded.
2. Vocabulary and token semantics
2.1 Typed Pointer tokens
Replace generic <pe> with explicit type declarations:
Token	Candidate bank	Meaning
<pedge>	EDGE	Select an already committed B-Rep Edge
<pface>	FACE	Select an already committed B-Rep Face
<pbody>	BODY	Select an already committed Body version
<pprof>	PROFILE	Select an already committed Sketch Profile
<pref>	SKETCH_REFERENCE	Select an already committed persistent Sketch Reference


Rules:
1. The model emits the typed token. The decoder uses it to select the corresponding bank and invoke the same shared Pointer query head.
2. There remains exactly one Pointer head. Do not create one head per entity type.
3. CandidateKey/owner/local index are internal binding metadata, never model output tokens.
4. Candidate banks contain only objects committed before the current Action/sub-step. No future GT objects.
5. Existing operation grammar still defines which field is expected. The typed token makes the selected entity category explicit rather than inferring it solely from the parser slot. Parser checks that the emitted type is allowed in that field; invalid combinations fail normally.
6. For a Sketch Plane, do not add <pplane>, <pdatum>, or a new Plane-specific pointer mechanism. Use <pface> to select an existing planar Face, or <cplane> to directly construct the plane and its frame. Keep the existing Sketch CoordinateSystem parameterization. Do not invent a third Plane/CS bank.
2.2 Direct geometry constructor tokens
Remove <pd> entirely. Direct construction is declared by the geometry constructor itself:
<cplane> Q3[position] Q3[normal] Q3[x_axis_hint]
<caxis>  Q3[position] Q3[direction]
- <cplane> directly defines and uses a Plane3D/Frame3D for the current field. It does not create a persistent Reference.
- <caxis> directly defines and uses an Axis/Line3D for the current field. It does not create a persistent Reference.
- A direct constructor produces no Pointer event, no Pointer target, no candidate feedback, and no Pointer loss.
- NA may be used in a sidecar array to align non-Pointer token positions. It is never part of the model vocabulary, never predicted, and never included in CE.
- No PTR_RESOLVED_GEOMETRY and no persistent ResolvedGeometry Bank.
2.3 Persistent Sketch Reference creation
Replace the old embedded <ref> declaration with an explicit creation sub-step:
<cref> DirectReferenceGeometry RoleList <end>
Examples:
<cref> <ln> Q3[position] Q3[position] <con> <end>
<cref> <cir> Q3[center] Q3[normal] Q[length] <fi> <end>
<cref> <nu> <deg3> ... <kn> ... <uw> <con> <end>
Rules:
1. <cref> is an independent autoregressive vector sub-step, similar to creating a construction line as its own CAD action in a feature history.
2. It remains inside the enclosing CRS Sketch Action for CRS v0.7 compatibility. The decoder accumulates these sub-steps and writes them into Sketch.references when the Sketch Action is committed.
3. Each <cref> creates one persistent reference. It becomes available to <pref> only after the enclosing Sketch has successfully committed. Do not expose it earlier within the same uncommitted Sketch.
4. Geometry and roles are explicit. Existing roles are retained (<con>, <fi>, <proj>); do not invent new roles.
5. A Reference is not the same as a one-shot <cplane>/`<caxis>` direct constructor. Only <cref> registers a persistent SketchReference.
6. Do not add a <ref> token for selecting an existing reference; use <pref>.
7. No Sketch snapping. Ordinary profile curve points are absolute local coordinates and have no Pointer events.
2.4 NURBS degree tokens
Replace Q[degree] with exactly one categorical token:
<deg1> | <deg2> | <deg3> | <deg4> | <deg5> | <deg6> | <deg7>
Degree is not quantized and does not consume one of the 1024 numeric bins. All other NURBS decisions remain unchanged: direct pole coordinates, expanded knot values, <uw> for unit weights, <w> plus explicit weights otherwise, non-periodic direct generation only.
2.5 Numeric slot names
Keep the shared 1024-bin vocabulary. Rename internal slot keys to be explicit and operation-aware. This is compiler metadata, not additional model tokens.
Old/ambiguous key	New key / examples
uv	sketch_uv_u, sketch_uv_v
cs_origin	sketch_cs_origin_a, sketch_cs_origin_b
rot	sketch_cs_rotation or transform_rotation_angle according to field
pos	position_x/y/z or plane_origin_x/y/z
dir	direction_x/y/z, plane_normal_x/y/z, plane_x_axis_x/y/z
len	extrude_distance, fillet_radius, shell_inside_thickness, shell_outside_thickness, etc.
disp	transform_translation_x/y/z or extent_offset
scale	sketch_local_scale
angle	revolve_angle, transform_rotation_angle, twist_angle, etc.
sweep	arc_sweep_angle
taper	extrude_taper_angle
knot	nurbs_knot_value
weight	nurbs_weight


Slot-specific numeric ranges remain those in the previous spec unless a concrete CRS runtime constraint requires a narrower valid subset. Do not add role tokens such as <lv>/<av>/<iv>/<sv> and do not add separate numeric heads.
3. Pointer loss and multi-entity supervision
3.1 Loss function
Use the Pointer-CAD v1 sigmoid contrastive objective over the current candidate bank. Do not use single-target softmax cross-entropy for Pointer selection.

For Pointer query q_t, candidate embedding c_i, temperature tau, and score:
s_i = cosine(q_t, c_i) / tau
Given positive set P_t and negative set N_t:
L_pointer(t) = -1 / (|P_t| + |N_t|) * (
    sum_{i in P_t} log(sigmoid(s_i)) +
    sum_{j in N_t} log(1 - sigmoid(s_j))
)
Use numerically stable logsigmoid implementations. Reuse Pointer-CAD v1's temperature parameterization/initialization where the current implementation provides it. Do not introduce another loss head or auxiliary objective.
3.2 Positive/negative set construction
No geometric-equivalence mining is performed in v1.1.

Single-entity selection:
P_t = {GT candidate}
N_t = current candidate bank \ P_t
This applies even when other candidates appear coplanar, collinear, executable, or geometrically similar. Do not search for extra positives. Preserve the source dataset's explicit GT selection.

Unordered multi-entity list: for a field whose CRS semantics are an unordered set (e.g. multi-edge Fillet or equal-distance Chamfer edge list), let the GT list be [A, B, C, D]. Under teacher forcing:
Pointer event	GT prefix already selected	Positive set	Feedback candidate
1	{}	{A,B,C,D}	A
2	{A}	{B,C,D}	B
3	{A,B}	{C,D}	C
4	{A,B,C}	{D}	D


The positive set is the remaining GT target set after the teacher-forced GT prefix. The actual feedback candidate remains the next GT candidate in the source order. Do not randomly permute the GT list in v1.1.

Ordered or paired fields: do not use remaining-set supervision. Examples include Loft section order, Sweep path order, and Two-Distance Chamfer EDGE–FACE pairs. Each pointer event has its single corresponding GT positive.
3.3 No hard mask at inference
The remaining-target set is a training-label construction only. Do not use it as an inference-time no-repeat mask. Do not mask already selected candidates, EDGE–FACE incidence, GT owner, or future geometry. At inference, the typed Pointer token chooses the bank and the shared Pointer head scores the candidates normally. If the model repeats an entity or selects an invalid candidate, the executor may reject the action; do not silently substitute another candidate.
3.4 Candidate feedback
At every Pointer event:
- Training: use the actual GT candidate embedding from the committed GT prefix.
- Inference: use the embedding of the candidate actually selected by the model.
- Never feed back the predicted query vector.
Conceptually:
next_input = Embed(typed_pointer_token) + W_feedback(selected_candidate_embedding)
Keep the existing validated feedback implementation if mathematically equivalent.
3.5 Overall loss
L_total = L_label_value_CE + lambda_pointer * sum(L_pointer_events)
Do not add equivalent-candidate mining loss, unknown-label loss, incidence loss, no-repeat penalty, effect loss, or ranking loss.
4. Final-result pruning replaces terminal result selection
Remove the model-level <res> ... <end> terminal production and all terminal Body Pointer supervision.

Before compiling the new training sequence, derive a pruned record view from the frozen CRS source:
1. Start from the source record's explicit result_bodies.
2. Traverse the Body/Feature dependency graph backwards to retain the actions and predecessor bodies needed to construct those results.
3. Retain the Sketches, Profiles, SketchReferences, and other required geometry inputs used by retained actions.
4. Remove construction branches/features that do not contribute to any final result body.
5. Preserve the original relative order of all retained actions.
6. Rebuild per-prefix candidate availability from the pruned action sequence. Do not let removed branches appear in candidate banks.
7. At program end, emit <em> directly. The remaining final output bodies are the intended result set; no terminal pointer is predicted.
Important constraints:
- Do not modify the canonical CRS source or its original split membership. Pruning creates a derived training view/artifact only.
- Do not merely delete final Body records. Remove the complete disconnected construction branch and its dependent feature sequence.
- Multi-output operations (Mirror, Split, Boolean, Transform, etc.) require respecting actual CRS runtime semantics. Retain only outputs needed by the final dependency closure; if pruning would change the meaning of a retained action or cannot be represented safely, filter that whole record.
- After pruning, verify on a bounded sample that the surviving final live Body set corresponds to the original result_bodies (modulo the retained derived IDs) and that the retained action sequence still executes.
- Do not add a generalized migration framework or a full-corpus OCC replay. Reuse existing Body DAG / body_outputs / predecessors metadata and perform the minimum execution checks needed for ambiguous multi-output cases.
5. Operation grammar update rules
Use the 12 operation productions and field order in the previous representation specification, with these mechanical substitutions:
1. Every old P(K) ::= <pe> is replaced by the corresponding typed token:
   - P(EDGE) → <pedge>
   - P(FACE) → <pface>
   - P(BODY) → <pbody>
   - P(PROFILE) → <pprof>
   - P(SKETCH_REFERENCE) → <pref>
2. Remove all <pd> branches. Replace direct Plane/Axis alternatives with <cplane>/`<caxis>` constructors.
3. Replace Sketch Seq*(SketchReference)/`<ref>` with Seq*(CreateReferenceStep) where:
CreateReferenceStep ::= '<cref>' RefGeometry Seq+(Role) '<end>'
4. Replace NURBS Q[degree] with one of <deg1>…`<deg7>`.
5. Remove Terminal ::= '<res>' ...; Program ::= Action* '<em>' after successful execution of the pruned action sequence.
6. No <pe> or <pd> token remains anywhere in the model vocabulary or output grammar.
7. NA is sidecar-only alignment metadata, not grammar.
Sketch PlaneChoice (explicitly frozen)
PlaneChoice ::= '<pface>' PointerEvent
              | '<cplane>' Q3[plane_origin] Q3[plane_normal] Q3[plane_x_axis_hint]
This is the only Plane choice split in v1.1. Do not add <pplane>, <pdatum>, a separate coordinate-system pointer, or a new plane candidate bank. The <pface> bank contains eligible already-committed B-Rep Face candidates. The direct <cplane> branch constructs a Plane/Frame from parameters. Existing SketchCS fields (Dir6, two global-coordinate components, in-plane rotation, local scale) remain as specified in the previous document. If an existing fixed World Datum must be represented in a particular source record, encode it through the already specified direct coordinate/plane parameterization; do not add a new pointer type.
Multi-entity list semantics
- Truly unordered multi-entity fields use the same typed pointer token repeatedly, followed by <end>.
- For training Pointer Loss only, each event's positive set is the remaining GT target set after the teacher-forced prefix.
- Do not use this rule for ordered lists or pairwise tuples.
- No inference-time no-repeat mask.
6. Dataset derivation and production implications
6.1 What must be regenerated
The following derived artifacts must be regenerated because token positions, Pointer types, Sketch reference sequencing, pruning, and Pointer labels have changed:
- token/value supervision;
- typed Pointer event positions and candidate bindings;
- per-prefix candidate-bank snapshots/indexes for the pruned action sequence;
- multi-entity remaining-positive-set supervision;
- final filtered/pruned record membership and derived indexes.
6.2 What should be reused
Reuse where valid:
- frozen CRS source and split membership;
- existing Native Face/Edge samples and CandidateKey/locator identity;
- existing RGB and PointCloud assets (do not regenerate them);
- existing global-affine-transformable Native features;
- existing CRS reader, executor, CandidateBank builder, UV-Net/GNN encoders, Qwen backbone, and ACP worker infrastructure.
Only re-sample/re-execute geometry when pruning or normalization makes the existing Native state insufficient or mathematically invalid. Do not rebuild the entire asset corpus by default.
6.3 Production isolation
- Work only in the user's local CCI and /mnt/afs/L202500475/ namespace.
- Publish derived assets only under a new isolated AOSS path for this representation version.
- Do not touch the other PhD's CCI/AFS, 500K image+point-cloud training process, logs, checkpoints, or workspace.
- Do not interfere with the independent AOSS all-source PointCloud regeneration; do not wait for it.
- Prepare ACP 64-CPU chunk scripts/manifests. ACP is manually launched by the user; Codex must not submit jobs.
- Do not modify canonical CRS, Native, CandidateBanks, RGB/PointCloud, or original split indexes.
7. One-day Codex execution plan — one integrated task, not seven phases
Codex should execute the following as one coordinated implementation pass. It may internally order edits by dependency, but must not create seven approval gates or wait for user confirmation after each subtask.
Task A — inspect and map (short)
1. Read this document and the previous spec's unchanged 12-operation/runtime sections.
2. Inspect the current local CCI worktree, existing r3/v1.0 implementation, current Pointer-CAD v1 loss implementation, and existing Native/supervision producer.
3. Produce a concise file-level reuse map, then proceed immediately. Do not spend hours writing a separate architecture report.
Task B — implement the complete v1.1 changes together
Implement in one integrated branch/worktree:
- typed Pointer tokens and shared Pointer head dispatch;
- <cref> independent Sketch Reference creation sub-steps;
- <cplane>/`<caxis>` direct constructors; remove <pd> and generic <pe>;
- semantic Numeric Slot names;
- <deg1>…`<deg7>`;
- Pointer-CAD v1 sigmoid contrastive Pointer loss;
- singleton GT positives for ordinary pointers;
- remaining-GT-set positives for unordered multi-entity lists under teacher forcing;
- actual selected-candidate embedding feedback;
- dataset-level backward dependency pruning and removal of <res>;
- updated encoder, decoder, Action IR binding, supervision compiler, and training collator together.
Do not preserve old output syntax as a compatibility mode. Do not add extra positive mining, unknown labels, plane banks, snapping, masks, or additional heads.
Task C — reuse pipeline and regenerate a bounded pilot
Use a small but representative set of existing real records to exercise all changed interfaces together:
- Sketch with Profile and one or more <cref> steps;
- Sketch Plane via <pface> and via <cplane>;
- each typed Pointer bank used by representative operations;
- one unordered multi-edge selection showing {A,B,C,D} → {B,C,D} → {C,D} → {D} under teacher forcing;
- one ordered list/pair example that remains single-positive;
- NURBS degree token path;
- at least one record requiring result pruning and one record where pruning is a no-op;
- action-level encode → decode → bind → execute on the bounded samples.
Run a small Qwen forward/backward or micro-overfit smoke sufficient to verify both heads, contrastive loss, and selected-candidate feedback. Do not wait for full Mixed500K to do this.
Task D — prepare full derived-data run immediately after pilot
Once the bounded end-to-end path works:
1. Reuse existing record/action indexes to shard complete records; do not rescan the entire corpus merely to balance shards.
2. Prepare new derived Native transformations where required, pruned supervision, typed Pointer bindings, and per-prefix candidate snapshots.
3. Prepare ACP 64-CPU launch scripts and shard manifests. User manually launches ACP jobs.
4. Prepare an index merge/publish script for the new isolated AOSS derived namespace.
5. Do not run GPU production training or 4DDP in this task.
Time-box and decision rule
Target one working day for code integration, bounded pilot, and full-production job preparation. Do not spend the day on exhaustive tests or broad audits. If a rare CRS variant blocks implementation, record its exact unsupported reason and filter the whole record. If a core operation family is blocked, report the specific runtime/schema contradiction immediately; do not invent new tokens to work around it.
Final report
Return one concise report with:
- commit and changed modules;
- exact v1.1 grammar/token inventory changes;
- Pointer loss implementation and the multi-edge remaining-positive example;
- pruning behavior and bounded evidence;
- bounded real-record encode/decode/execute results;
- records/actions retained in the pilot and filtering reasons;
- prepared ACP shard count and manual launch commands;
- local H100 micro-overfit command/config;
- any genuine blocker.
Do not claim full Mixed500K production or AOSS publication until the corresponding user-launched jobs have actually completed.
8. Non-negotiable project constraints
1. Minimal Necessary Validation. Reuse already validated evidence. No blanket hashes, full manifest reloads, full OCC replay, full corpus revalidation, full compilation for audit purposes, or defensive machinery without a concrete correctness risk.
2. Never modify the active Integration Session or its worktree/outputs.
3. Never touch the other PhD's remote CCI/AFS or running 500K joint training process.
4. Never modify canonical CRS/source data or rebuild RGB/PointCloud assets.
5. Never start ACP jobs or 4DDP without the user's explicit manual action.
6. The goal is a working v1.1 training pipeline and actual experiment results within one day, not a generalized framework.