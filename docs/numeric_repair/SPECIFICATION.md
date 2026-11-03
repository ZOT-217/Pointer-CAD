# Numeric / Sketch repair contract

Baseline `274d22c2359741b179dbf8210605e107facaf4a5`; new format `unified-cad-10bit-v1-numeric-r2`. Original CRS remains authoritative. This replaces the numeric and Sketch sections of `docs/unified_v1/REPRESENTATION.md`. The two neural heads, same-step Pointer selection, causal feedback, and unmasked inference are unchanged. This is not compatible with old compiled tokens/checkpoints.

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
| knot / gap | retained legacy/generic mappings | ±1e6 asinh(scale 1), [1e−12,1e6] log; new compact NURBS use normalized gaps instead |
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
