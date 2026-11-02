# NURBS calibration recommendation

Status: unresolved learning/calibration, NOT Mixed500K-ready. Parsing and repaired GT closure do not demonstrate NURBS learning.

The primary role registry has explicit unresolved knot feedback/target and weight/integer targets. A required unresolved role raises ValueError. The diagnostic override (knot=10, weight/integer=1) exists only to exercise bounded interfaces; it is neither trained nor approved for production. Length feedback=.05m and target=.1m are the coordinate/contour pilot, not a global optimum; radius evidence is four samples. N0 is explicit; N2 is not selected.

Existing real NURBS evidence: knot/length loss 63.177/.0457 and encoder gradients .2055/.0126; fixed scale 1 is not acceptable by default. No new global scale sweep was performed.

Next bounded calibration must use train-only real NURBS with record-disjoint evaluation:

1. Inspect each knot vector's degree, control-point count, multiplicities, domain, periodic flag and any trimmed parameter interval. Affine domain normalization (u-a)/(b-a) is mathematically reversible only if a,b are retained and all parameter-dependent values are transformed consistently. Do not infer a,b from future GT during autoregressive inference. First establish whether CRS carries a causal domain field or whether two explicit predicted parameters are needed. No universal domain transform is implemented here.
2. Degree, control-point count and knot/weight counts currently use explicit integer regression then rounding. Invalid values are rejected by the parser without clamp. Compare a categorical head for bounded degree and an explicit discrete count mechanism, preserving arbitrary valid counts; this is a future representation/head decision, not a hidden integration change.
3. Rational weights must remain strictly positive for the supported interpretation. Evaluate a reversible log-weight target or an explicitly positive output parameterization using real varying weights; the observed all-one weights do not calibrate that decision. No clamp or exponentiation was silently added.
4. Periodic/unconfirmed-clamped curves retain the original compiler fallback. Nonperiodic clamped endpoints can share vertices only when the original degree/count/boundary multiplicity conditions hold. Verify nondecreasing knots, count=control_points+degree+1 and boundary multiplicities through grammar/Executor; never sort/clamp knots to manufacture valid geometry.
5. Keep original CRS/Native bytes, CandidateKeys, SI sidecars and profile/loop scope. Measure component-reduced role loss and encoder/LoRA gradients, physical errors, closed wires, valid faces and valid solids separately. Freeze role scales only after held-out execution evidence.
