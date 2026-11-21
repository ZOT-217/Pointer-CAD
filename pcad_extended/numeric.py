"""Shared 1024-bin grid with semantic slot names; no degree numeric slot."""

import math

RANGES = {}


def slots(names, lo, hi):
    for name in names.split():
        RANGES[name] = (lo, hi)


slots("sketch_uv_u sketch_uv_v nurbs_knot_value nurbs_weight", 0.0, 1.0)
slots("sketch_cs_origin_a sketch_cs_origin_b", -1.0, 1.0)
for prefix in (
    "position",
    "plane_origin",
    "plane_normal",
    "plane_x_axis",
    "axis_origin",
    "axis_direction",
    "direction",
    "curve_normal",
    "ellipse_major_axis",
    "projection_direction",
):
    slots(" ".join(prefix + "_" + a for a in "xyz"), -1.0, 1.0)
slots("sketch_cs_rotation arc_sweep_angle ellipse_start_angle", 0.0, 2 * math.pi)
slots(
    "sketch_local_scale curve_radius ellipse_major_radius ellipse_minor_radius extrude_distance fillet_radius chamfer_distance chamfer_distance_one chamfer_distance_two shell_inside_thickness shell_outside_thickness boolean_tolerance",
    0.0,
    2.0,
)
slots(
    "sketch_cs_offset extent_offset transform_translation_x transform_translation_y transform_translation_z",
    -2.0,
    2.0,
)
slots("revolve_angle transform_rotation_angle twist_angle", -2 * math.pi, 2 * math.pi)
slots("extrude_taper_angle", -math.pi / 2, math.pi / 2)


def quantize(x, slot):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("nonfinite:" + slot)
    a, b = RANGES[slot]
    # Absorb at most four binary64 endpoint ULPs, never geometric overflow.
    # At zero this is only four subnormal ULPs, not a broad absolute tolerance.
    if x < a and a - x <= 4 * math.ulp(a):
        x = a
    elif x > b and x - b <= 4 * math.ulp(b):
        x = b
    if not a <= x <= b:
        raise ValueError(f"out_of_range:{slot}:{x}")
    if a == -b:
        return 512 + round((512 if x < 0 else 511) * x / b)
    return round((x - a) * 1023 / (b - a))


def dequantize(q, slot):
    if type(q) is not int or not 0 <= q < 1024:
        raise ValueError("invalid_bin")
    a, b = RANGES[slot]
    if a == -b:
        return (q - 512) * b / (512 if q <= 512 else 511)
    return a + (b - a) * q / 1023
