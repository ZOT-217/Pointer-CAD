# Unified CAD token v1

Contract: `unified-cad-10bit-v1-numeric-r2-vocab-r3`. Numerical mapping remains `unified-cad-10bit-v1-numeric-r2`. The authoritative vocabulary has **1172 classes: 148 non-BIN labels + 1024 BIN values**; see [complete inventory](VOCABULARY_FINAL.tsv), [non-BIN inventory](VOCABULARY_NON_BIN.tsv) and [pruning rationale](VOCABULARY_PRUNING.md). Original CRS 0.7 remains authoritative. This codec compiles the existing compact Pointer 0.3 operation IR, not the original CRS JSON fields. It emits a separate vocabulary and `(value_id, entity_reference_or_null)` stream. No old Numeric/Grammar checkpoint is a compatible continuation.

Each label, BIN, terminator, and integer digit occupies one model position. Every position has Label/Value CE. A `PTR_*` position additionally has single-target Pointer CE over its typed, execution-local Native bank. `null` is serialization metadata, never a learned -1 target. The prediction for position t uses h_t; the next input is `embedding(value_t) + feedback(entity_t)` only for an active pointer. Other positions use just the value embedding. GT feedback is shifted exactly once. There is no numeric encoder, regression loss, degree/count/knot head, or vocabulary mask. GNN-enriched candidate embeddings and the existing typed Pointer queries remain.

The current prefix Native state and eight image embeddings condition each action. No current/future-action Native state or target bounding box enters its forward. Action history is represented by committed prefix state, as in the existing trainer. The `unified-pointer-list-v1` selection observer masks prior CandidateKeys within Fillet/Chamfer EDGE lists and each Boolean BODY list. TwoDistances Chamfer selects EDGE then an exactly incident FACE, allowing FACE reuse across pairs. Training observes previous GT keys; inference observes previous predicted keys. Full typed banks retain their keys, rows and order. Label/Value logits and generated termination remain unmasked. See [POINTER_SELECTION.md](POINTER_SELECTION.md) for exact scopes, topology coverage and integration.

Selected-candidate feedback retains the same Native + owner + GNN representation used for Pointer scoring. A graph-loose EDGE has no invented GNN row; its existing Native and owner context remain. For paired selection, a missing graph incidence requires exact committed-prefix topology evidence. It never falls back to a same-owner or nearest FACE.

## Exact mapping table

Every ordinary continuous parameter below is **one** shared BIN_0…BIN_1023, including each coordinate delta. There is no extra mantissa, residual token, continuous target, numeric head or normalization of Native geometry.

For signed mappings, index 511 is exact zero; `u=(i-511)/511` for i<511 and `(i-511)/512` otherwise. Linear inverse is `bound*u`; asinh inverse is `scale*sinh(u*asinh(bound/scale))`. For log mappings inverse is `minimum*exp(i/1023*log(maximum/minimum))`. Encoding rounds in transformed space. The extreme grid values are returned exactly, avoiding inverse-formula floating point overshoot. Out-of-domain input is rejected, never clipped.

| Role | Mapping | Range / use |
|---|---|---|
| length | asinh, scale .005 m | ±4 m; world/frame coordinates, initial profile/standalone spline point, signed lengths and offsets |
| delta | asinh, scale 1e−9 m | ±8 m; subsequent local coordinate components |
| angle | linear | ±2π radians; implicit arc sweep and nonnegative fractional turn |
| direction | linear | ±1.000000000000001; accommodates observed ±1.0000000000000002 without clipping; frame axes are orthonormalized as before |
| positive | log | [1e−9,10] m; positive radii and chamfer/fillet lengths |
| bulge | log | [1e−12,1e12]; positive absolute `tan(signed_sweep/4)` |
| unit_gap | log | [1e−15,1]; normalized distinct-knot gaps |
| weight | signed log2, exact 1 at 511 | [2⁻¹⁶,2¹⁶] |
| scalar | asinh, scale 1 | ±1024 |
| knot | generic surface mapping | ±1e6 asinh(scale 1); compact curve NURBS use normalized unit_gap instead |
| integer | exact base-1024 UINT digits | Degree, count, multiplicity, complete turns; no 1024 count cap |

No Test ranges were used for parameter selection. The frozen codec hash and timestamp precede held-out evaluation. Full source-descriptor coverage includes a −70.25 m arc **center** that is not emitted: chord/sweep reconstructs that redundant field. It is not clipped or secretly loaded from source by the decoder.

## Coordinates, loop identity and causal decoding

`LOOP_DELTA orientation curve* LOOP_END` retains LINE_I, ARC_I, POLY_I and clamped NURBS_I. Each shared boundary point is generated once; final endpoints come from the first point. All loops within a profile share one coordinate anchor, preserving relative placement of holes. `<sp>` and `<es>` reset the anchor. Separate standalone general/periodic NURBS have their own coordinate chain; their explicit endpoint/pole semantics remain.

Let source first point be P0 and its decoded absolute position Q0. The encoder targets `T_i=Q0+(P_i-P0)`, emits a quantized delta `T_i-Q_(i-1)`, and locally simulates the decoder. The decoder only performs `Q_i=Q_(i-1)+decode(BIN_i)`. It knows neither P0 nor T_i. This is a single delta prediction, not an additional residual precision stage. Quantization error therefore does not accumulate as it does with raw differences `P_i-P_(i-1)`. Initial anchor translation error remains real and is measured in physical units.

Exact connected source curves can be reordered/reversed to form an ordered loop. Reversing a NURBS reverses poles/weights and reflects its knots, preserving source geometry and orientation semantics. Ambiguous/disconnected/general curves retain explicit productions. For line/polyline-only loops the encoder compares the original cyclic start with a start after the largest chord, selecting smaller maximum local displacement relative to incident segment length. This is a geometry-equivalent source permutation; no decoder correction or model grammar mask is added. Arc/spline loop cyclic starts are retained.

Conceptual stream (every `q_*` is a single BIN):

```
<sp> LOOP_DELTA CounterclockwiseLoopOrientation
  LINE_I q_abs_x0 q_abs_y0
  LINE_I q_delta_x1 q_delta_y1
  LINE_I q_delta_x2 q_delta_y2
LOOP_END
LOOP_DELTA ClockwiseLoopOrientation   # hole: same profile coordinate chain
  LINE_I q_delta_to_hole_x q_delta_to_hole_y ...
LOOP_END
```

Open reference/path geometry is not passed through the closed-loop production. No learned vertex pointers or target bounding-box conditioning is introduced. The diagnostic normalization comparison is not available to production encoding or inference.

## Angles and Arc fallback

Ordinary operation angles generate `ANGLE_TURNS POSITIVE|NEGATIVE UINT(n) q_fraction`, decoding to `sign*(2π*n+fraction)`. This conservatively preserves complete revolutions even for ordinary rotations and always for Twist/Revolve extent/taper parameters. There is no modulo loss of turns. Integer turns are exact; fractional radians remain 10-bit. For 60 complete turns: `ANGLE_TURNS POSITIVE UINT BIN_60 UINT_END BIN_511`.

An implicit Arc normally emits start + signed sweep. If the sweep would quantize to zero or ±2π, the encoder emits `ARC_BULGE_I start_x start_y CCW|CW q_positive_bulge`. From shared endpoints A/B and signed bulge b, the decoder computes the center as `(A+B)/2 + perp(B-A)*(1-b²)/(4b)`. This retains small and almost-full arcs without clamping the sweep or breaking loop endpoint identity. Degenerate generated geometry is still rejected.

## NURBS

Degree, pole count, integer multiplicities and periodicity remain exact. Weights retain UNIT_WEIGHTS only for exact source units; otherwise positive 10-bit weights are generated. Clamped endpoint omission is used only when the knot/pole structure proves interpolation.

Knot domains are affine-normalized to [0,1], a geometry-preserving reparameterization. Uniform clamped knots use `KNOT_UNIT_CLAMPED` without numeric domain parameters. Custom structures use `KNOT_UNIT_GAPS UINT(distinct_count) UINT(first_multiplicity) (q_positive_normalized_gap UINT(multiplicity))*`. The decoder sums strictly positive gaps and divides all cumulative knots by the final sum. It rejects floating-point order loss and invalid count/multiplicity relations. There is no cap of 1024 distinct knots. Unit tests cover 2046 distinct knots, 2051 poles, degree 6 and 2058 expanded knots. Domain normalization changes the source parameter units; geometry and normalized corresponding-parameter errors are reported separately.

## Operations and decoding

The following are compact inherited operation productions. Numerical leaves now use BIN codecs; all references use active `PTR_*` tokens. Fields not listed as derived remain explicit, including optional/advanced modes.

| Family / token | Independent generated content |
|---|---|
| Sketch `<ss>` | reference plane; transform; ordered profiles/loops; open reference geometry, roles and provenance modes |
| Extrude `<se>` | profiles; operation/participants; start definition; extent type and each distance/entity/through-all extent; taper; direction; cleanup |
| Revolve `<sr>` | profiles; axis selection; operation/participants; extent type/angles; cleanup |
| Sweep `<sw>` | profiles; ordered path references and opposition flags; orientation/transition; operation/participants; cleanup |
| Loft `<sloft>` | ordered profiles; interpolation; operation/participants; cleanup |
| Mirror `<sm>` | body selections; mirror plane |
| Shell `<sh>` | body/face selections; inward/outward thickness and junction |
| Fillet `<sf>` | edge selections; radius; propagation |
| Chamfer `<sc>` | equal/two-distance mode; edges or ordered edge/side-face pairs; distances; propagation |
| Boolean `<sbool>` | operation; target/tool bodies; keep-tools; cleanup; optional tolerance |
| Transform `<st>` | bodies; translation or rotation axis/angle |
| Split `<ssplit>` | input body; plane; keep-top/keep-bottom |

`<es>` ends an action. The final action explicitly generates `<result_bodies> <iv> UINT(ordinal)* <results_end> <es> <em>` using the retained per-ordinal `<iv>` marker. The parser checks result membership after execution. List and field markers remain generated labels, including those with only one legal value.

The decoder expands a completed token sequence into executable Pointer 0.3 atoms and remaps active pointer positions. The existing deterministic parser builds Action IR; the worker lowers it to CRS and executes on committed state. Body output IDs, lineage, final bounding boxes, feature names/IDs, profile IDs, loop IDs and implicit endpoints are derived. Split's required `Plane3D` type tag is restored deterministically in the new adapter. A model's wrong choice is rejected; source numbers, future selections and GT field restoration are absent from inference.

`unified_v1_worker.py` exposes initialize/commit/export and exact committed-prefix adjacent_faces lookup. It supplies prefix Native snapshots, never legal-token sets or grammar head routing. The parser's `<em>` envelope for an intermediate completed action is an API wrapper; the action's own `<es>` must already have been generated.


## Pointer selection

`TokenSelection` observes consumed v1 labels and selected canonical CandidateKeys.
The same observer runs in `action_loss` and `generate_action`. Each action gets a
new state. A non-pointer field label closes its active list; Boolean `<list_sep>`
starts a separate tool list. `<es>`/`<em>` clear action history. Scope contains
action identity, list identity, component and kind. Candidate indices are only
used to gather embeddings; membership is always by CandidateKey. Banks are never
filtered, reordered or truncated: illegal logits become negative infinity.

## Operation and field rules

| Generated operation / field | No-repeat | Topology rule |
|---|---|---|
| Fillet `<sf>` / `edges` | EDGE keys distinct until radius field | None |
| EqualDistance Chamfer / `input_entities.edges` | EDGE keys distinct until distance field | No FACE required |
| TwoDistances Chamfer / `input_entities.edge_sides[i].edge` | EDGE keys distinct across this list | Next pointer must be FACE |
| TwoDistances / `edge_sides[i].distance_one_face` | FACE can repeat for different EDGE units | Exactly incident to this unit's selected EDGE; two distinct incident faces required by CRS manifold contract |
| Boolean / `target_bodies` | BODY keys distinct in target list | None |
| Boolean / `tool_bodies` | BODY keys distinct in tool list | Independent of targets, even if a key appeared there |
| Ordinary single pointers; ordered profiles, sections, paths, axes, references | No new uniqueness rule | Existing behavior |
| Other BODY/FACE list fields (Mirror, Shell, Transform, participants) | No inferred uniqueness rule | Not added to this repair's allowlist |

The EDGE rules follow CRS Fillet/Chamfer duplicate-seed validation. The Boolean
rule retains the prior Pointer A contract; CRS `body_ref_list` itself only checks
type/reference validity. It is intentionally list-local. Other body lists are not
silently assigned new set semantics. The complete reused cohort has no legitimate
GT target removed by these rules.

Source contract inspected:
`cadquery2crs-b3-v06-crs-byte-identity-20261021/src/cadquery2crs/representation/parser_v03.py`
(`typed_list`, `chamfer`), inherited `parser_v02.py` (`fillet`, `boolean_action`),
and CRS `features/chamfer.py` (`_validate_edge_sides`,
`_require_incident_manifold_pair`). The parser recognizes only EqualDistance and
TwoDistances Chamfer variants; they are not treated identically.

## Causality, termination and objective

Teacher masks are built before observing the current GT key. In generation,
the chosen key is observed after argmax over the legal bank. No future GT set,
owner, cardinality or FACE is passed to eligibility. Target positions are traversed
in token order, independently of their storage order in the source target array.

Label/Value prediction remains unchanged. No-repeat never emits or masks a list
terminator. If the model chooses another Pointer after exhausting a unique bank,
generation raises an explicit error instead of repeating, truncating or forcing
termination. The old and new logits for non-pointer labels are unaffected by the
legal-set mask. A different entity prediction can naturally change later hidden
states through the existing causal feedback.

Pointer loss remains single-target categorical CE. Defaults are no-repeat ON,
remaining-set OFF, random-order OFF, GNN ON at scale 0.1, enriched feedback ON.
No new heads, parameters, GNN architecture, numerical representation or backbone
are introduced. `pointer_no_repeat` records this required v1 behavior; toggling
legacy A/A+ switches is not an alternative v1 selection policy.

## Exact EDGE–FACE incidence

Known Native adjacency maps `PreparedBRep.edge_keys` to `face_keys` via stored
`face_adjacency`, never by unrelated CandidateBank row indices. FACE eligibility
is computed from the already observed EDGE in the same pair. Both incident keys
must exist in the conditional FACE bank. Empty, missing, nonmanifold or mismatched
topology fails explicitly. Known adjacency is never widened.

The Native producer deduplicates graph edges by adjacent FACE pair. A second
manifold edge sharing that pair can therefore have a loose row. It is incorrect
to infer that every loose row is nonmanifold, or to allow every same-owner FACE.

For unknown incidence, `topology_resolver(selected_edge_key)` may return exact
committed-prefix FACE keys. Both training and generation call it with only the
previously selected EDGE. `scripts/unified_v1_topology.py` uses the selected runtime
candidate's OCC kernel entity, its owner body, `ancestors(..., 'Face')`, and unique
`isSame` joins to source FACE CandidateKeys. No distance, embedding similarity,
future selection or nearest-FACE fallback is involved. Results are cached within
the action. Boundary/nonmanifold edges remain explicit failures.

Live inference wires this callback to the CAD worker's `adjacent_faces` request;
the worker verifies the action index. Training accepts a read-only exact-incidence
receipt bound to the source execution ID, action, record identity and Native pack
hash. The receipt builder reconstructs only the requested prefix, verifies full
EDGE/FACE key-to-geometry equality with the certified source, and queries its loose
edges. It does not regenerate Native arrays or modify existing assets. The
sample-08257/action15 receipt resolves the legitimate missing GT edge; 11 other
loose edges in that prefix are nonmanifold and remain unavailable for pairing.

## Scoring and feedback

Existing `candidate_view` adds GNN context to Native/owner embeddings. For v1,
`feedback_for` projects that same scoring embedding, preserving owner contribution
that the previous raw-feedback compatibility path stripped. Old non-v1 callers
retain their historical behavior. EDGE and FACE share the existing typed feedback
projections; training shifts feedback once to the next input and inference uses
the same method. Loose rows retain Native/owner feedback without a fabricated
graph contribution. CPU tests establish GNN gradients through scoring and feedback;
they do not establish a learning benefit.


## Initialization and compatibility

Every compiler, data loader, model and checkpoint entrypoint uses `token_v1.VERSION` and the numeric-r2 vocabulary. Initialize from the verified Qwen3.5-2B fresh step-0 shared weights with fresh Value Head and Value Embedding. Old numeric/grammar checkpoints and old v1 compiled streams are incompatible. Eight-view conditioning, Native banks, executor and four-GPU DDP remain unchanged.

## Final vocabulary contract

Only NUM_LENGTH, NUM_DIRECTION, NUM_SCALAR, NUM_POSITIVE, NUM_WEIGHT and NUM_KNOT are explicit role labels. Delta, angle, bulge and unit_gap quantizers are implicit in their structural productions. No old absolute-loop, unnormalized-curve-knot or lower-case Pointer trigger belongs to the model vocabulary. Expanded executable IR may contain `<nurbs>`, `<cp>` and lower-case pointer atoms; they are produced by decoding and are never neural classes. TEXT is retained for open Sketch reference modes, even though all three final splits contain zero text targets. BOS is input-only. All 113 retained inherited grammar labels are explicitly listed in VOCABULARY_PRUNING.md.
