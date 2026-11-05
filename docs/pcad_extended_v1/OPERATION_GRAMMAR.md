# Executable operation grammar

The [representation specification](REPRESENTATION_SPEC.md) is authoritative. The productions below are rendered from `pcad_extended/grammar.py::REGISTRY`. Field names and Q/P/Seq notation are documentation, not output tokens. Every Seq ends with its own `<end>`. `P(K)` emits exactly `<pe>` and one selected CandidateKey; `<pd>` emits no pointer event.

There are 87 labels and 1024 shared values, for 1111 output classes. Labels occupy IDs 0–86; BIN_q has ID 87+q.

```text
<ss> <se> <sr> <sw> <slo> <sm> <sh> <sf> <sc> <sb> <st> <spl> <sp> <sl> <ref> <end> <es> <res> <em> <pe> <pd> <ln> <arc> <cir> <ell> <ear> <nu> <pl> <pt> <axis> <plane> <kn> <uw> <w> <xp> <xn> <yp> <yn> <zp> <zn> <cw> <ccw> <new> <join> <cut> <int> <yes> <no> <raw> <base> <offset> <from> <one> <two> <sym> <dist> <thru> <to> <pos> <neg> <both> <tap> <tw> <ang> <ch> <eq> <td> <tol> <glue> <move> <rot> <perp> <para> <right> <round> <trf> <ruled> <smooth> <rev> <sharp> <rounded> <top> <bottom> <all> <con> <fi> <proj>
```

## Sketch

```text
<ss> plane:PlaneChoice direction:(<xp> | <xn> | <yp> | <yn> | <zp> | <zn>) origin:Q2[cs_origin] rotation:Q[rot] scale:Q[scale] profiles:Seq*(Profile) references:Seq*(SketchReference) <es>
```

## ExtrudeFeature

```text
<se> profiles:Seq+(P(PROFILE)) combine:Combine start:Start extents:ExtrudeExtents twist:[<tw> Q[angle]] raw:[<raw>] <es>
```

## RevolveFeature

```text
<sr> profiles:Seq+(P(PROFILE)) axis:AxisChoice combine:Combine extents:RevolveExtents raw:[<raw>] <es>
```

## SweepFeature

```text
<sw> profiles:Seq+(P(PROFILE)) path:Seq+(entity:P(PATH) reverse:[<rev>]) orientation:(<perp> | <para>) transition:(<right> | <round> | <trf>) combine:Combine raw:[<raw>] <es>
```

## LoftFeature

```text
<slo> profiles:Seq+(P(PROFILE)) interpolation:(<smooth> | <ruled>) combine:Combine raw:[<raw>] <es>
```

## MirrorFeature

```text
<sm> bodies:Seq+(P(BODY)) plane:PlaneChoice combine:(<yes> | <no>) <es>
```

## ShellFeature

```text
<sh> bodies:Seq*(P(BODY)) faces:Seq*(P(FACE)) inside:Q[len] outside:Q[len] style:(<sharp> | <rounded>) <es>
```

## FilletFeature

```text
<sf> radius:Q[len] edges:Seq+(P(EDGE)) <es>
```

## ChamferFeature

```text
<sc> (<eq> distance:Q[len] edges:Seq+(P(EDGE)) | <td> distance_one:Q[len] distance_two:Q[len] pairs:Seq+(edge:P(EDGE) face:P(FACE))) <es>
```

## BooleanFeature

```text
<sb> operation:(<join> | <cut> | <int>) targets:Seq+(P(BODY)) tools:Seq*(P(BODY)) tolerance:[<tol> Q[len]] glue:[<glue>] raw:[<raw>] <es>
```

## TransformFeature

```text
<st> bodies:Seq+(P(BODY)) transform:(<move> vector:Q3[disp] | <rot> axis:AxisChoice angle:Q[angle]) <es>
```

## SplitFeature

```text
<spl> body:P(BODY) plane:PlaneChoice keep:(<top> | <bottom> | <all>) <es>
```

## Shared productions

```text
PlaneChoice ::= (P(PLANE) | <pd> (<plane> origin:Q3[pos] normal:Q3[dir] x_axis:Q3[dir]))
```

```text
AxisChoice ::= (P(AXIS) | <pd> (<axis> origin:Q3[pos] direction:Q3[dir]) | Dir6)
```

```text
EntityChoice ::= (P(ENTITY) | <pd> (<plane> origin:Q3[pos] normal:Q3[dir] x_axis:Q3[dir]))
```

```text
Profile ::= (<sp> loops:Seq+((<sl> curves:Seq+((<ln> start:Q2[uv] | <arc> start:Q2[uv] sweep:Q[sweep] winding:(<cw> | <ccw>) | <cir> center:Q2[uv] radius:Q[len] | <ell> center:Q2[uv] major_axis:Q2[dir] major_radius:Q[len] minor_radius:Q[len] | <ear> center:Q2[uv] major_axis:Q2[dir] major_radius:Q[len] minor_radius:Q[len] start_angle:Q[sweep] sweep:Q[sweep] | <nu> degree:Q[degree] poles:Seq+(Q2[uv]) knots:<kn> values:Seq+(Q[knot]) weights:(<uw> | <w> values:Seq+(Q[weight])) | <pl> points:Seq+(Q2[uv]))))))
```

```text
SketchReference ::= (<ref> geometry:(<ln> start:Q3[pos] end:Q3[pos] | <arc> start:Q3[pos] mid:Q3[pos] end:Q3[pos] | <cir> center:Q3[pos] normal:Q3[dir] radius:Q[len] | <ell> center:Q3[pos] normal:Q3[dir] major_axis:Q3[dir] major_radius:Q[len] minor_radius:Q[len] | <ear> center:Q3[pos] normal:Q3[dir] major_axis:Q3[dir] major_radius:Q[len] minor_radius:Q[len] start_angle:Q[sweep] sweep:Q[sweep] | <nu> degree:Q[degree] poles:Seq+(Q3[pos]) knots:<kn> values:Seq+(Q[knot]) weights:(<uw> | <w> values:Seq+(Q[weight])) | <pl> points:Seq+(Q3[pos]) | <plane> origin:Q3[pos] normal:Q3[dir] x_axis:Q3[dir] | <pt> point:Q3[pos]) roles:Seq+((<con> | <fi> | <proj>)) projection:IF roles contains <proj>: P(PROJECT_SOURCE) Q3[dir])
```

```text
Combine ::= (<new> | <join> bodies:Seq+(P(BODY)) | <cut> bodies:Seq+(P(BODY)) | <int> bodies:Seq+(P(BODY)))
```

```text
Start ::= (<base> | <offset> value:Q[disp] | <from> entity:EntityChoice offset:[<offset> Q[disp]])
```

```text
ExtrudeSide ::= (<dist> distance:Q[len] taper:[<tap> Q[taper]] direction:[<pos> | <neg>] | <thru> direction:(<pos> | <neg> | <both>) taper:[<tap> Q[taper]] | <to> entity:EntityChoice chained:[<ch>] offset:[<offset> Q[disp]])
```

```text
RevolveSide ::= (<ang> angle:Q[angle] | <to> entity:EntityChoice chained:[<ch>] offset:[<offset> Q[disp]])
```

```text
ExtrudeExtents ::= (<one> first:ExtrudeSide | <two> first:ExtrudeSide second:ExtrudeSide | <sym> <dist> distance:Q[len] taper:[<tap> Q[taper]])
```

```text
RevolveExtents ::= (<one> first:RevolveSide | <two> first:RevolveSide second:RevolveSide | <sym> <ang> angle:Q[angle])
```

```text
Terminal ::= (<res> bodies:Seq+(P(RESULT_BODY)) <em>)
```

```text
Curve2D ::= (<ln> start:Q2[uv] | <arc> start:Q2[uv] sweep:Q[sweep] winding:(<cw> | <ccw>) | <cir> center:Q2[uv] radius:Q[len] | <ell> center:Q2[uv] major_axis:Q2[dir] major_radius:Q[len] minor_radius:Q[len] | <ear> center:Q2[uv] major_axis:Q2[dir] major_radius:Q[len] minor_radius:Q[len] start_angle:Q[sweep] sweep:Q[sweep] | <nu> degree:Q[degree] poles:Seq+(Q2[uv]) knots:<kn> values:Seq+(Q[knot]) weights:(<uw> | <w> values:Seq+(Q[weight])) | <pl> points:Seq+(Q2[uv]))
```

```text
Curve3D ::= (<ln> start:Q3[pos] end:Q3[pos] | <arc> start:Q3[pos] mid:Q3[pos] end:Q3[pos] | <cir> center:Q3[pos] normal:Q3[dir] radius:Q[len] | <ell> center:Q3[pos] normal:Q3[dir] major_axis:Q3[dir] major_radius:Q[len] minor_radius:Q[len] | <ear> center:Q3[pos] normal:Q3[dir] major_axis:Q3[dir] major_radius:Q[len] minor_radius:Q[len] start_angle:Q[sweep] sweep:Q[sweep] | <nu> degree:Q[degree] poles:Seq+(Q3[pos]) knots:<kn> values:Seq+(Q[knot]) weights:(<uw> | <w> values:Seq+(Q[weight])) | <pl> points:Seq+(Q3[pos]))
```

## Runtime interpretation

- `stream()` drives both parsing and free generation. `parse()` derives slots from visible productions; it accepts only actual pointer keys, never target-slot hints. `Lowerer` supplies CRS fields/defaults; `execute()` binds from the committed state and executes one action. Failed execution returns no committed replacement state.
- Cleanup defaults to `UnifySameDomain`; `<raw>` selects `PreserveGeneratedTopology`. Fillet/Chamfer propagation is `TangentChain`; Shell tangent chaining is false; Boolean `keep_tools` is false. Optional taper/offset/glue/reversal default to zero/false.
- Profile IDs, reference IDs, feature IDs, Body IDs, predecessors, output counts and BBoxes are assigned internally. Terminal is `<res> P(RESULT_BODY)+ <end> <em>` and returns the explicitly chosen historical Body list; duplicate terminal selection fails.
- Runtime semantic validation enforces positive dimensions, valid Shell thickness combinations, Loft sections from different Sketches without holes, Boolean tools/modes, and valid selections. Candidate scoring applies only type-slot constraints: no incidence, owner, or no-repeat masks.
- Grammar retains the frozen `<to>`/`<from>` productions, but this CRS runtime does not execute ToEntity extents or Extrude FromEntity starts. Lowering rejects them with a named `unsupported_variant`. Direct Sweep paths must first be declared SketchReferences; arbitrary direct path escape syntax is absent.
- Additional whole-record filters include periodic/out-of-range/invalid NURBS, malformed quantized loops, invalid frames, noncanonical loop order, unrecognized reference roles/projection modes, unsupported direct selection geometry, and negative-normal 2D elliptical arcs. No geometry repair or codec fallback is applied.

## Equal-length pointer lane

User amendment: every encoded/generated action has `pointer_values` with exactly one entry per `value_ids` position. `<pe>` positions contain selected CandidateKeys; all other positions contain `<na>`. This placeholder is not a Label/Value token or a candidate and receives no pointer loss/feedback. `pointer_targets` remains sparse metadata. Training reads the aligned lane; slots are still parsed from visible grammar. See specification §12.
