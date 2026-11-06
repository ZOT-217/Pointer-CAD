# Executable v1.1 grammar

The [reconciled contract](REPRESENTATION_SPEC.md) includes the latest explicit amendments; see the [resolved WorldDatum frame mapping](WORLD_DATUM_FRAME.md); `pcad_extended/grammar.py::REGISTRY` is the single executable registry used by encoder, parser, generator and tests. This expansion is rendered from that registry. Earlier v1 documents are historical and are not an active output mode.

`Q[slot]` emits one of the shared 1024 bins. Field names are metadata, not tokens. `Seq*`/`Seq+` terminate with their own `<end>` and require zero/one or more items. `Unordered` uses identical list syntax but remaining-GT-set supervision. `PointerEvent` occupies the typed token's aligned sidecar position; it is not an extra token. The exact literal `NA` is sidecar-only. `Dir6` is `<xp>|<xn>|<yp>|<yn>|<zp>|<zn>`.

Program ::= Action* `<em>`. Each Action ends with `<es>`. Execution must leave the derived result Body set live. No final result pointer or generated CAD IDs.

96 labels + 1024 bins = 1120 classes. Label IDs 0–95; BIN_q ID 96+q.

```text
<ss> <se> <sr> <sw> <slo> <sm> <sh> <sf> <sc> <sb> <st> <spl> <sp> <sl> <cref> <end> <es> <em> <pedge> <pface> <pbody> <pprof> <pref> <ln> <arc> <cir> <ell> <ear> <nu> <pl> <pt> <caxis> <cplane> <kn> <uw> <w> <xp> <xn> <yp> <yn> <zp> <zn> <cw> <ccw> <new> <join> <cut> <int> <yes> <no> <raw> <base> <offset> <from> <one> <two> <sym> <dist> <thru> <to> <pos> <neg> <both> <tap> <tw> <ang> <ch> <eq> <td> <tol> <glue> <move> <rot> <perp> <para> <right> <round> <trf> <ruled> <smooth> <rev> <sharp> <rounded> <top> <bottom> <all> <con> <fi> <proj> <deg1> <deg2> <deg3> <deg4> <deg5> <deg6> <deg7>
```

## Sketch

```text
<ss> plane:PlaneChoice direction:(<xp> | <xn> | <yp> | <yn> | <zp> | <zn>) origin:Q[sketch_cs_origin_a] Q[sketch_cs_origin_b] rotation:Q[sketch_cs_rotation] scale:Q[sketch_local_scale] profiles:Seq*(Profile) references:Seq*(CreateReferenceStep) <es>
```

## ExtrudeFeature

```text
<se> profiles:Seq+((<pprof> PointerEvent)) combine:Combine start:Start extents:ExtrudeExtents twist:[<tw> Q[twist_angle]] raw:[<raw>] <es>
```

## RevolveFeature

```text
<sr> profiles:Seq+((<pprof> PointerEvent)) axis:AxisChoice combine:Combine extents:RevolveExtents raw:[<raw>] <es>
```

## SweepFeature

```text
<sw> profiles:Seq+((<pprof> PointerEvent)) path:Seq+(entity:(<pedge> PointerEvent | <pref> PointerEvent) reverse:[<rev>]) orientation:(<perp> | <para>) transition:(<right> | <round> | <trf>) combine:Combine raw:[<raw>] <es>
```

## LoftFeature

```text
<slo> profiles:Seq+((<pprof> PointerEvent)) interpolation:(<smooth> | <ruled>) combine:Combine raw:[<raw>] <es>
```

## MirrorFeature

```text
<sm> bodies:Seq+((<pbody> PointerEvent)) plane:PlaneChoice combine:(<yes> | <no>) <es>
```

## ShellFeature

```text
<sh> bodies:Seq*((<pbody> PointerEvent)) faces:Seq*((<pface> PointerEvent)) inside:Q[shell_inside_thickness] outside:Q[shell_outside_thickness] style:(<sharp> | <rounded>) <es>
```

## FilletFeature

```text
<sf> radius:Q[fillet_radius] edges:Unordered+((<pedge> PointerEvent)) <es>
```

## ChamferFeature

```text
<sc> (<eq> distance:Q[chamfer_distance] edges:Unordered+((<pedge> PointerEvent)) | <td> distance_one:Q[chamfer_distance_one] distance_two:Q[chamfer_distance_two] pairs:Seq+(edge:(<pedge> PointerEvent) face:(<pface> PointerEvent))) <es>
```

## BooleanFeature

```text
<sb> operation:(<join> | <cut> | <int>) targets:BodyTargets(operation) tools:BodyTools(operation, targets) tolerance:[<tol> Q[boolean_tolerance]] glue:[<glue>] raw:[<raw>] <es>
```

For `<join>`, targets may be empty; when targets are empty, tools must contain at least one Body. With nonempty targets, tools may be empty. `<cut>` and `<int>` keep their existing nonempty-target grammar; original CRS operation/tool validation remains authoritative. Both lists use source-order singleton positives and their existing `<end>` terminators. No token or head is added.

## TransformFeature

```text
<st> bodies:Seq+((<pbody> PointerEvent)) transform:(<move> vector:Q[transform_translation_x] Q[transform_translation_y] Q[transform_translation_z] | <rot> axis:AxisChoice angle:Q[transform_rotation_angle]) <es>
```

## SplitFeature

```text
<spl> body:(<pbody> PointerEvent) plane:PlaneChoice keep:(<top> | <bottom> | <all>) <es>
```

## Shared productions

```text
PlaneChoice ::= (<pface> PointerEvent | <pref> PointerEvent | <cplane> origin:Q[plane_origin_x] Q[plane_origin_y] Q[plane_origin_z] normal:Q[plane_normal_x] Q[plane_normal_y] Q[plane_normal_z] x_axis:Q[plane_x_axis_x] Q[plane_x_axis_y] Q[plane_x_axis_z])
```

```text
AxisChoice ::= (<pedge> PointerEvent | <pref> PointerEvent | <caxis> origin:Q[axis_origin_x] Q[axis_origin_y] Q[axis_origin_z] direction:Q[axis_direction_x] Q[axis_direction_y] Q[axis_direction_z] | Dir6)
```

```text
EntityChoice ::= (<pface> PointerEvent | <pref> PointerEvent | <cplane> origin:Q[plane_origin_x] Q[plane_origin_y] Q[plane_origin_z] normal:Q[plane_normal_x] Q[plane_normal_y] Q[plane_normal_z] x_axis:Q[plane_x_axis_x] Q[plane_x_axis_y] Q[plane_x_axis_z])
```

```text
Profile ::= (<sp> loops:Seq+((<sl> curves:Seq+((<ln> start:Q[sketch_uv_u] Q[sketch_uv_v] | <arc> start:Q[sketch_uv_u] Q[sketch_uv_v] sweep:Q[arc_sweep_angle] winding:(<cw> | <ccw>) | <cir> center:Q[sketch_uv_u] Q[sketch_uv_v] radius:Q[curve_radius] | <ell> center:Q[sketch_uv_u] Q[sketch_uv_v] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] | <ear> center:Q[sketch_uv_u] Q[sketch_uv_v] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] start_angle:Q[ellipse_start_angle] sweep:Q[arc_sweep_angle] | <nu> degree:(<deg1> | <deg2> | <deg3> | <deg4> | <deg5> | <deg6> | <deg7>) poles:Seq+(Q[sketch_uv_u] Q[sketch_uv_v]) knots:<kn> values:Seq+(Q[nurbs_knot_value]) weights:(<uw> | <w> values:Seq+(Q[nurbs_weight])) | <pl> points:Seq+(Q[sketch_uv_u] Q[sketch_uv_v]))))))
```

```text
CreateReferenceStep ::= (<cref> geometry:(<ln> start:Q[position_x] Q[position_y] Q[position_z] end:Q[position_x] Q[position_y] Q[position_z] | <arc> start:Q[position_x] Q[position_y] Q[position_z] mid:Q[position_x] Q[position_y] Q[position_z] end:Q[position_x] Q[position_y] Q[position_z] | <cir> center:Q[position_x] Q[position_y] Q[position_z] normal:Q[curve_normal_x] Q[curve_normal_y] Q[curve_normal_z] radius:Q[curve_radius] | <ell> center:Q[position_x] Q[position_y] Q[position_z] normal:Q[curve_normal_x] Q[curve_normal_y] Q[curve_normal_z] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] Q[ellipse_major_axis_z] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] | <ear> center:Q[position_x] Q[position_y] Q[position_z] normal:Q[curve_normal_x] Q[curve_normal_y] Q[curve_normal_z] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] Q[ellipse_major_axis_z] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] start_angle:Q[ellipse_start_angle] sweep:Q[arc_sweep_angle] | <nu> degree:(<deg1> | <deg2> | <deg3> | <deg4> | <deg5> | <deg6> | <deg7>) poles:Seq+(Q[position_x] Q[position_y] Q[position_z]) knots:<kn> values:Seq+(Q[nurbs_knot_value]) weights:(<uw> | <w> values:Seq+(Q[nurbs_weight])) | <pl> points:Seq+(Q[position_x] Q[position_y] Q[position_z]) | <cplane> origin:Q[plane_origin_x] Q[plane_origin_y] Q[plane_origin_z] normal:Q[plane_normal_x] Q[plane_normal_y] Q[plane_normal_z] x_axis:Q[plane_x_axis_x] Q[plane_x_axis_y] Q[plane_x_axis_z] | <caxis> origin:Q[axis_origin_x] Q[axis_origin_y] Q[axis_origin_z] direction:Q[axis_direction_x] Q[axis_direction_y] Q[axis_direction_z] | <pt> point:Q[position_x] Q[position_y] Q[position_z]) roles:Role+ (canonical order <con>, <fi>, <proj>; no duplicates) projection:IF <proj> role: (<pedge> | <pface> | <pref>) PointerEvent Q[projection_direction_x] Q[projection_direction_y] Q[projection_direction_z] <end>)
```

```text
Combine ::= (<new> | <join> bodies:Seq+((<pbody> PointerEvent)) | <cut> bodies:Seq+((<pbody> PointerEvent)) | <int> bodies:Seq+((<pbody> PointerEvent)))
```

```text
Start ::= (<base> | <offset> value:Q[extent_offset])
```

```text
ExtrudeSide ::= (<dist> distance:Q[extrude_distance] taper:[<tap> Q[extrude_taper_angle]] direction:[<pos> | <neg>] | <thru> direction:(<pos> | <neg> | <both>) taper:[<tap> Q[extrude_taper_angle]])
```

```text
RevolveSide ::= (<ang> angle:Q[revolve_angle])
```

```text
ExtrudeExtents ::= (<one> first:ExtrudeSide | <two> first:ExtrudeSide second:ExtrudeSide | <sym> <dist> distance:Q[extrude_distance] taper:[<tap> Q[extrude_taper_angle]])
```

```text
RevolveExtents ::= (<one> first:RevolveSide | <two> first:RevolveSide second:RevolveSide | <sym> <ang> angle:Q[revolve_angle])
```

```text
End ::= <em>
```

```text
Curve2D ::= (<ln> start:Q[sketch_uv_u] Q[sketch_uv_v] | <arc> start:Q[sketch_uv_u] Q[sketch_uv_v] sweep:Q[arc_sweep_angle] winding:(<cw> | <ccw>) | <cir> center:Q[sketch_uv_u] Q[sketch_uv_v] radius:Q[curve_radius] | <ell> center:Q[sketch_uv_u] Q[sketch_uv_v] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] | <ear> center:Q[sketch_uv_u] Q[sketch_uv_v] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] start_angle:Q[ellipse_start_angle] sweep:Q[arc_sweep_angle] | <nu> degree:(<deg1> | <deg2> | <deg3> | <deg4> | <deg5> | <deg6> | <deg7>) poles:Seq+(Q[sketch_uv_u] Q[sketch_uv_v]) knots:<kn> values:Seq+(Q[nurbs_knot_value]) weights:(<uw> | <w> values:Seq+(Q[nurbs_weight])) | <pl> points:Seq+(Q[sketch_uv_u] Q[sketch_uv_v]))
```

```text
Curve3D ::= (<ln> start:Q[position_x] Q[position_y] Q[position_z] end:Q[position_x] Q[position_y] Q[position_z] | <arc> start:Q[position_x] Q[position_y] Q[position_z] mid:Q[position_x] Q[position_y] Q[position_z] end:Q[position_x] Q[position_y] Q[position_z] | <cir> center:Q[position_x] Q[position_y] Q[position_z] normal:Q[curve_normal_x] Q[curve_normal_y] Q[curve_normal_z] radius:Q[curve_radius] | <ell> center:Q[position_x] Q[position_y] Q[position_z] normal:Q[curve_normal_x] Q[curve_normal_y] Q[curve_normal_z] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] Q[ellipse_major_axis_z] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] | <ear> center:Q[position_x] Q[position_y] Q[position_z] normal:Q[curve_normal_x] Q[curve_normal_y] Q[curve_normal_z] major_axis:Q[ellipse_major_axis_x] Q[ellipse_major_axis_y] Q[ellipse_major_axis_z] major_radius:Q[ellipse_major_radius] minor_radius:Q[ellipse_minor_radius] start_angle:Q[ellipse_start_angle] sweep:Q[arc_sweep_angle] | <nu> degree:(<deg1> | <deg2> | <deg3> | <deg4> | <deg5> | <deg6> | <deg7>) poles:Seq+(Q[position_x] Q[position_y] Q[position_z]) knots:<kn> values:Seq+(Q[nurbs_knot_value]) weights:(<uw> | <w> values:Seq+(Q[nurbs_weight])) | <pl> points:Seq+(Q[position_x] Q[position_y] Q[position_z]))
```

## Runtime interpretation

- Typed tokens use five shared entity categories. In Sketch PlaneChoice only, `<pface>` selects planar B-Rep FACE plus three XY/YZ/XZ source datums transformed by the existing record frame, whose keys retain WORLD_DATUM. Ordinary FACE fields (including Shell and Chamfer) contain no datums. PlaneChoice `<pref>` selects committed Plane3D/PlaneSurface references with the `feature_input` role. Mirror/Split plane FACE views exclude datums. These are field-specific views over existing candidates, not new entity types, tokens, persistent geometry banks or Pointer heads. Historical committed Bodies remain selectable; no owner, repeat or incidence masks are applied.
- `<cref>` spans are stored as independent vector substeps inside the atomic Sketch action. Its final `<end>` is distinct from the enclosing reference-list `<end>`. References register only after successful Sketch commit. Ordinary profile points have no pointers. The first profile loop is external; later loops are internal.
- 2D line/arc endpoints are the next curve's start (cyclic within the loop). Coordinates are absolute local values. 3D reference lines and arcs carry their complete explicit geometry. Closed source connectivity is required before endpoint omission.
- Cleanup defaults to `UnifySameDomain`; `<raw>` selects `PreserveGeneratedTopology`. Fillet/Chamfer propagation is `TangentChain`; Shell tangent chaining is false; Boolean `keep_tools` is false. Optional taper/offset/glue/reversal use zero/false. Runtime assigns features, profiles, references, Bodies and bookkeeping.
- ToEntity extents and FromEntity starts are excluded from executable productions. Their source variants fail in Encoder with `unsupported_variant`; no runtime support was added. Existing `<to>/<from>/<ch>` label IDs remain reserved and unreachable in executable productions, preserving the existing 96-label inventory. Direct Sweep paths must be committed SketchReferences or B-Rep edges.
- `<cref><caxis>` creates a persistent Line3D from origin and unit direction (endpoint = origin + normalized direction). Outside `<cref>`, `<caxis>` is a one-shot direct axis. Source finite Line3D declarations continue using `<ln>` with both endpoints: the compiler does not infer an axis role from a line.
- Runtime constraints still apply: positive dimensions, valid Shell thickness combinations, Loft sections from different Sketches without holes, Boolean mode/tool validity, valid quantized frames/loops and NURBS. Unsupported variants filter whole records without repair.
- Remaining-positive groups are restricted to Fillet edges and equal-distance Chamfer edges. Every other list, including Combine participants, Extrude/Revolve/Sweep profiles, Mirror/Shell/Boolean/Transform bodies, Shell faces, Loft sections, Sweep paths and TwoDistance Chamfer pairs, uses singleton positives. Source order and actual next GT feedback are preserved.
