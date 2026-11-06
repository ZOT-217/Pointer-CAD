# Numeric and normalization contract

Encoding absorbs only endpoint drift of at most four binary64 ULPs (`math.ulp(endpoint)`), rounding to that same endpoint before quantization. At zero this uses subnormal ULPs, not an absolute epsilon. Larger overflow and nonfinite values still reject the record. Domains, bins and inverse mappings are unchanged.

All domains below are fixed and dimensionless after normalization. CRS source lengths are metres. These slot names are compiler metadata, not tokens or heads. All slots share BIN_0…BIN_1023; degree uses `<deg1>`…`<deg7>` separately.

| Semantic slot | Minimum | Maximum |
|---|---:|---:|
| `sketch_uv_u` | 0 | 1 |
| `sketch_uv_v` | 0 | 1 |
| `nurbs_knot_value` | 0 | 1 |
| `nurbs_weight` | 0 | 1 |
| `sketch_cs_origin_a` | -1 | 1 |
| `sketch_cs_origin_b` | -1 | 1 |
| `position_x` | -1 | 1 |
| `position_y` | -1 | 1 |
| `position_z` | -1 | 1 |
| `plane_origin_x` | -1 | 1 |
| `plane_origin_y` | -1 | 1 |
| `plane_origin_z` | -1 | 1 |
| `plane_normal_x` | -1 | 1 |
| `plane_normal_y` | -1 | 1 |
| `plane_normal_z` | -1 | 1 |
| `plane_x_axis_x` | -1 | 1 |
| `plane_x_axis_y` | -1 | 1 |
| `plane_x_axis_z` | -1 | 1 |
| `axis_origin_x` | -1 | 1 |
| `axis_origin_y` | -1 | 1 |
| `axis_origin_z` | -1 | 1 |
| `axis_direction_x` | -1 | 1 |
| `axis_direction_y` | -1 | 1 |
| `axis_direction_z` | -1 | 1 |
| `direction_x` | -1 | 1 |
| `direction_y` | -1 | 1 |
| `direction_z` | -1 | 1 |
| `curve_normal_x` | -1 | 1 |
| `curve_normal_y` | -1 | 1 |
| `curve_normal_z` | -1 | 1 |
| `ellipse_major_axis_x` | -1 | 1 |
| `ellipse_major_axis_y` | -1 | 1 |
| `ellipse_major_axis_z` | -1 | 1 |
| `projection_direction_x` | -1 | 1 |
| `projection_direction_y` | -1 | 1 |
| `projection_direction_z` | -1 | 1 |
| `sketch_cs_rotation` | 0 | 6.2831853071796 |
| `arc_sweep_angle` | 0 | 6.2831853071796 |
| `ellipse_start_angle` | 0 | 6.2831853071796 |
| `sketch_local_scale` | 0 | 2 |
| `curve_radius` | 0 | 2 |
| `ellipse_major_radius` | 0 | 2 |
| `ellipse_minor_radius` | 0 | 2 |
| `extrude_distance` | 0 | 2 |
| `fillet_radius` | 0 | 2 |
| `chamfer_distance` | 0 | 2 |
| `chamfer_distance_one` | 0 | 2 |
| `chamfer_distance_two` | 0 | 2 |
| `shell_inside_thickness` | 0 | 2 |
| `shell_outside_thickness` | 0 | 2 |
| `boolean_tolerance` | 0 | 2 |
| `extent_offset` | -2 | 2 |
| `transform_translation_x` | -2 | 2 |
| `transform_translation_y` | -2 | 2 |
| `transform_translation_z` | -2 | 2 |
| `revolve_angle` | -6.2831853071796 | 6.2831853071796 |
| `transform_rotation_angle` | -6.2831853071796 | 6.2831853071796 |
| `twist_angle` | -6.2831853071796 | 6.2831853071796 |
| `extrude_taper_angle` | -1.5707963267949 | 1.5707963267949 |

For [a,b], q = round(1023(x−a)/(b−a)), inverse x̂ = a+(b−a)q/1023. For symmetric [−R,R], the fixed zero-preserving grid is q=512+round(512x/R) for x<0 and 512+round(511x/R) otherwise; inverse (q−512)R/512 for q≤512, (q−512)R/511 otherwise. Python rounding uses ties-to-even. Maximum scalar error is half a bin before geometric composition. NaN, Inf and any endpoint overflow reject the whole record; no clipping or nonlinear mapping.

The global frame uses the union of certified Body bounds in the retained dependency closure, including its historical versions: c=(min+max)/2, s=2/max(max−min). Store c,s once per derived program. p′=s(p−c), inverse p=p′/s+c; lengths/displacements multiply by s, areas by s², volumes by s³. Directions and angles retain their dimensions. No Body bounds or degenerate bounds filter the record.

Sketch enclosure uses profile endpoints/poles/polyline points and full supporting circles/ellipses. For lower corner l and largest span L, local coordinates are (u−l)/L, absolute in [0,1]; move the global Sketch origin by rotated s·l and encode sketch_local_scale=sL. Reference-only Sketches use local offset zero and source scale 1/s (thus global local scale one). Persistent reference geometry remains in global normalized coordinates.

The dominant normal selects Dir6. Positive X/Y/Z retain world coordinates (Y,Z)/(Z,X)/(X,Y); negative directions reverse these pairs. Solve the omitted coordinate from the chosen plane equation. Set the first retained axis component to one, solve n·U=0, normalize U, set V=n×U and apply in-plane rotation. Multiply profile coordinates by decoded local scale once. Plane x-axis hints are projected perpendicular to the normal and normalized; degenerate hints fail. Source WorldDatum identity is preserved through a Sketch-only `<pface>` event. Its model-side geometry is the canonical source datum transformed by p_model=s(p_source−c), so each datum origin is −s·c and its axes/normal are unchanged. Candidate snapshots, GeometryEncoder, teacher forcing, free inference and selected-candidate feedback all use this same model geometry. Encoder compares against the transformed expected datum. Source validation inverse-transforms the selected datum geometry with p_source=p_model/s+c and invokes the original CRS validator at its existing 1e−9 source-space tolerance. Both normal and tangential offsets are preserved; no canonical-origin substitution or ResolvedGeometry fallback occurs. The transform is carried across commits, provided explicitly to free rollout, and persisted beside generated normalized CRS. [Test08219 and focused evidence](WORLD_DATUM_FRAME.md).

NURBS: degree 1–7, absolute poles, no pole count. Affinely normalize expanded source knots to [0,1], including repetitions; predict their values directly. Unit weights use `<uw>`; otherwise divide weights by their maximum, emit `<w>` and quantized values. Require positive decoded weights, degree+pole/knot arity consistency, valid multiplicities and nonempty active knot domain. Periodic direct generation and invalid quantized records are filtered without repair.

Existing Native arrays retain their valid-cell mask. Recover the producer frame from active-prefix FACE locator bounds: midpoint per axis except axes spanning zero keep center zero; scale is inverse maximum absolute extent. With old c₀,s₀, XYZ′=(s/s₀)XYZ+(c₀−c)s. Normals/unit tangents are unchanged; Gaussian curvature divides by (s/s₀)²; nonlinear D1 multiplies by s/s₀. The source line sampler's kernel-mm D1 convention requires multiplication by s/1000. Reuse transformed arrays by owner; removed/uncommitted owners never enter the derived snapshot. Profile/reference curves reuse the curve encoder and preserve loop roles, Sketch frame and reference roles.

The current [regeneration path](REGENERATION.md) executes the derived pruned CRS and samples every required committed owner, including all final result Bodies. It uses the same affine Native transform and sampler; external terminal STEP is not required. The independent `<em>` sample keeps its post-final-action geometry context. `terminal` filenames/metric names denote this final Native block, not a terminal pointer grammar. RGB assets remain original locators; PointCloud is not rebuilt or required by this image-conditioned experiment.

Bounded v1.1 fidelity: validation 04342, 12 valid face points, maximum nearest decoded surface distance 0.00103663969962 normalized units; final live Body matches the derived root. See [evidence](evidence/native-frame.json). This spot check does not certify quantized topology across the corpus.
