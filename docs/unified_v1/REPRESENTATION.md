> Historical baseline specification. The repair branch uses [numeric-r2](../numeric_repair/SPECIFICATION.md); its mapping and Sketch/NURBS sections supersede those below.

# Unified CAD token v1

Contract: `unified-cad-10bit-v1`. Original CRS 0.7 remains authoritative. This codec compiles the existing compact Pointer 0.3 operation IR, not the original CRS JSON fields. It emits a separate vocabulary and `(value_id, entity_reference_or_null)` stream. No old Numeric/Grammar checkpoint is a compatible continuation.

Each label, BIN, terminator, and integer digit occupies one model position. Every position has Label/Value CE. A `PTR_*` position additionally has single-target Pointer CE over its typed, execution-local Native bank. `null` is serialization metadata, never a learned -1 target. The prediction for position t uses h_t; the next input is `embedding(value_t) + feedback(entity_t)` only for an active pointer. Other positions use just the value embedding. GT feedback is shifted exactly once. There is no numeric encoder, regression loss, degree/count/knot head, or vocabulary mask. GNN-enriched candidate embeddings and the existing typed Pointer queries remain.

The current prefix Native state and eight image embeddings condition each action. No current/future-action Native state or target bounding box enters its forward. Action history is represented by committed prefix state, as in the existing trainer. SelectionState remains available in the repository; the new default uses the full typed bank without role masks, identically in training and inference. Semantic duplicate/selection errors are rejected at execution.

## Numeric meanings

All continuous values occupy exactly one `BIN_0` … `BIN_1023`. Outside compact productions, `NUM_<ROLE>` specifies the inverse. Compact productions determine the role from the field. Numbers remain in physical metres/radians and source knot units. No solid normalization or Native reconstruction occurs.

Signed roles have index 511 at exact zero. Let u=(i−511)/511 for i<511, otherwise (i−511)/512. Linear inverse is bound*u; asinh inverse is scale*sinh(u*asinh(bound/scale)). Encoding rounds to the nearest transformed grid point. No clipping occurs.

| Role | Mapping | Domain |
|---|---|---|
| Coordinates, signed lengths, distances, offsets | asinh(scale=.005 m) | [−1,1] m |
| Angles, including implicit arc signed sweep | linear | [−2π,2π] rad |
| Direction components | linear | [−1,1] |
| General scalars | asinh(scale=1) | [−1024,1024] |
| Positive radii/chamfer/fillet lengths | logarithmic | [1e−8,10] m |
| Initial knot | asinh(scale=1) | [−1e6,1e6] |
| Positive knot gaps/span | logarithmic | [1e−12,1e6] |
| Positive weights | signed log2; exact unit at 511 | [2⁻¹⁶,2¹⁶] |

These are bounded initial mappings, not universal ranges. Production attempts explicitly identify out-of-range sources and quantization degeneracies. Such records prevent a complete release; they are not clipped or omitted.

Integers use `UINT BIN_<most significant digit> … BIN_<least significant digit> UINT_END`, base 1024, without a 1024-point or uint16 cap. For example 2051=`UINT BIN_2 BIN_3 UINT_END`; 2058=`UINT BIN_2 BIN_10 UINT_END`. Counts/degrees/result-body ordinals remain exact. Arbitrary existing MODE text uses explicit UTF-8 byte BIN tokens under the same Value head. Deterministic reference declarations use `AUTO_REFERENCE`, allocated from committed reference count; declaration IDs are not model floating-point predictions.

## Sketch and NURBS

`LOOP <orientation> curve* LOOP_END` is used only when source adjacent endpoints and closure agree within 1e−12 m. Curve i ends at the start of curve i+1; the last ends at the first. There are no local vertex-reference predictions.

* `LINE_I x y`: start only.
* `ARC_I x y signed_sweep`: start and sweep; the chord to the next start determines center and radius. Zero/full-circle sweep or collapsed chord is rejected. Whole circles retain center/radius productions.
* `POLY_I UINT(count) point[0:count−1]`: omit only the repeated final boundary point.
* `NURBS_I`: omit the last control point only when nonperiodic clamped knots guarantee interpolation; it comes from the next curve start.
* `NURBS_2` / `NURBS_3`: explicit local/world control points for general and periodic splines. No endpoint interpolation assumption.

NURBS: exact degree, exact pole count, coordinate BINs, knot production, weights, periodicity. Uniform clamped knots use `KNOT_UNIFORM_CLAMPED initial span` only when the source matches that template. Other knots use `KNOT_CUSTOM UINT(distinct_count) initial UINT(multiplicity) [positive_gap UINT(multiplicity)]*`. Equality classes and integer multiplicities are retained. `UNIT_WEIGHTS` is allowed only if every source weight is exactly 1; otherwise `WEIGHTS` plus one positive BIN per pole. The decoder checks degree/pole consistency, total knot count, ordering, multiplicity, positive weights, and the CRS/OCC periodic convention. The existing exact-knot OCC constructor avoids tolerance-based knot merging in the new worker.

A mixed loop that cannot use implicit endpoints retains explicit general geometry. Circles, ellipses and elliptical arcs retain their existing compact analytic parameters. Open references and paths stay explicit/open. Outer-loop/hole ordering and orientation remain the existing CRS semantics. `FRAME_XY` stores origin and two axes for source orthonormal frames; Gram–Schmidt defines the reconstructed orthonormal frame and derives z. Nonorthonormal source frames remain explicit. This is a declared parameterization, not a repair of an executor failure.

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

`unified_v1_worker.py` exposes initialize/commit/export only. It supplies prefix Native snapshots, never legal-token sets or grammar head routing. The parser's `<em>` envelope for an intermediate completed action is an API wrapper; the action's own `<es>` must already have been generated.

## Small concrete stream

A unit in this example is a metre. A closed square with vertices (0,0),(.01,0),(.01,.01),(0,.01) uses the fixed asinh map (quantized .01≈.009952):

```
LOOP CounterclockwiseLoopOrientation
  LINE_I BIN_511 BIN_511
  LINE_I BIN_634 BIN_511
  LINE_I BIN_634 BIN_634
  LINE_I BIN_511 BIN_634
LOOP_END
```

An edge selection is one logical item `(id(PTR_EDGE), {kind: EDGE, owner: body_000001, local_index: 0})`. The four coordinate BIN positions above have null pointer components. The selected edge is scored at the `PTR_EDGE` prediction position, not at an extra position after the marker.
