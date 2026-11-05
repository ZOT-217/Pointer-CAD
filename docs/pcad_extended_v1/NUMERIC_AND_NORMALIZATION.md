# Numeric and normalization contract

The numerical domains below implement the frozen specification without clipping. All lengths in model/executed normalized state are dimensionless; original CRS values are metres. The reused CRS kernel adapter converts these numerical units to kernel millimetres internally.

| Slot | Domain | Inverse mapping |
|---|---|---|
| `uv` | [0, 1] | linear |
| `cs_origin` | [-1, 1] | signed, zero at 512 |
| `rot` | [0, 6.28318530718] | linear |
| `pos` | [-1, 1] | signed, zero at 512 |
| `dir` | [-1, 1] | signed, zero at 512 |
| `len` | [0, 2] | linear |
| `disp` | [-2, 2] | signed, zero at 512 |
| `scale` | [0, 2] | linear |
| `angle` | [-6.28318530718, 6.28318530718] | signed, zero at 512 |
| `sweep` | [0, 6.28318530718] | linear |
| `taper` | [-1.57079632679, 1.57079632679] | signed, zero at 512 |
| `knot` | [0, 1] | linear |
| `weight` | [0, 1] | linear |
| `degree` | integers 1–7 | q + 1; bins 7–1023 invalid |

For ordinary domains [a,b], q = round(1023·(x−a)/(b−a)), x̂ = a+(b−a)·q/1023. For [−R,R], q = 512+round(512·x/R) below zero, otherwise 512+round(511·x/R); inverse uses (q−512)·R/512 for q≤512 and (q−512)·R/511 otherwise. Maximum scalar error is half a bin, before composing geometry. Python round uses ties-to-even. NaN, Inf and any out-of-domain input—including floating values just outside an endpoint—reject the whole record.

## Global frame

Union the certified per-feature Body bounding boxes, including historical versions: c=(min+max)/2, s=2/max(max−min). Store c and s once. Transform positions p′=s(p−c), lengths and displacements by s, areas by s² and volumes by s³. Unit directions and angles retain their dimensions. Inverse physical positions are p=p′/s+c. A Sketch-only record without Body bounds is filtered. Reference geometry beyond these fixed ranges is filtered; the domain is not enlarged.

## Local Sketch frame

Use all Sketch profile curves to form a deterministic local XY enclosure: poles/points/endpoints plus the full support-circle or support-ellipse enclosure for arcs/ellipses. Let l be its lower corner and L its largest span. Local coordinates are (u−l)/L, absolute in [0,1]. Move the Sketch frame origin by its rotated s·l and encode `scale=s·L`. Sketches containing only reference declarations use offset zero and global scale one.

The six-direction CS uses the dominant normal axis. For +X/+Y/+Z the two retained world coordinates are (Y,Z)/(Z,X)/(X,Y); for negative directions they are reversed. Solve the omitted component from the selected plane equation. Build the v1 tangent basis by setting the first retained axis component to one and solving the omitted component so n·U=0, then normalize; V=n×U. Apply the predicted in-plane rotation. Profiles are multiplied by the decoded scale exactly once before CRS execution. Plane x hints are orthogonally projected and normalized; zero or parallel hints fail. A translated original WorldDatum plane becomes direct `<pd><plane>` when it no longer lies on the canonical datum.

## Slots and curves

`uv` applies to all 2D endpoints, centers, poles and polyline points. `cs_origin` is reserved for the two world-axis CS coordinates; `rot`/`scale` finish the CS. `pos` covers direct 3D points, origins, centers and poles; `dir` covers normals, axes, ellipse major-axis hints and projection directions. `len` covers radii, extrusion distances, edge treatments, Shell dimensions and Boolean tolerance. `disp` covers starts/offsets/translations. `angle` covers Revolve/Transform/Twist; `sweep` covers arc sweep and elliptical start/sweep; `taper` covers extrusion taper. The registry specifies every occurrence.

NURBS degree is 1–7. Control points are absolute. Affinely normalize the source expanded knot sequence to [0,1], retain repeated values, and quantize each knot. `<uw>` means all weights one; otherwise divide all weights by their maximum and quantize individually. Decoded weights must be positive, pole/knot arities and multiplicities valid, and active knot domain nonempty. Periodic curves fail; quantization does not trigger repair.

## Existing Native transformation

Reuse the original per-owner arrays. Recover their producer frame from the active-prefix FACE locator bounding boxes: midpoint per axis except axes straddling zero retain center zero; scale is inverse maximum absolute extent. For old center c₀ and scale s₀, apply XYZ′=(s/s₀)·XYZ+(c₀−c)·s. Normals and unit tangents remain unchanged. Gaussian curvature divides by (s/s₀)². Nonlinear-curve D1 multiplies by s/s₀. The existing line sampler stores D1 in kernel-mm parameter units, so line D1 multiplies by s/1000. Invalid UV cells remain masked by channel 7; fidelity checks use valid cells only.

Profiles/references use shared curve samples in the global frame, preserve outer/inner loops, frame, and reference roles. Missing terminal Native is sampled only for a single final result Body from certified STEP. Prefer the Native current-execution STEP; archived packs may use their already-certified source-reference STEP when it remains on the primary AFS. Missing assets or multiple unsampled terminal Bodies are explicit record filters. Free inference samples only newly executed owners, never reads source future geometry.

## Bounded fidelity evidence

Valid per-face samples compared to nearest decoded BRep faces: Zero2CAD validation 02118, 24 points, max distance 0.0002443793; validation 04342, 12 points, max distance 0.0010366397, both in normalized units. These are bounded spot checks, not corpus-wide certification. Exact JSON evidence is in `evidence/`.
