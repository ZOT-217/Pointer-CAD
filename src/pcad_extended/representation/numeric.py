"""Shared 1024-bin grid with semantic slot names; no degree numeric slot."""

import math
from bisect import bisect_left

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


# Each angle table has 1023 ordered canonical values; bin 1023 aliases zero.
# Nearest-neighbour ties round away from zero (signed), toward pi (unsigned).
def _segments(boundaries, counts):
    values = [boundaries[0]]
    for lo, hi, count in zip(boundaries, boundaries[1:], counts):
        values.extend(lo + (hi - lo) * i / count for i in range(1, count))
        values.append(hi)
    return tuple(values)


_TURN_POSITIVE = _segments(
    (0, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi),
    (128, 128, 128, 127),
)
_TAPER_POSITIVE = _segments((0, math.pi / 4, math.pi / 2), (256, 255))
_HALF_TURN = _segments((0, math.pi / 2, math.pi), (256, 255))
SIGNED_ANGLE_SLOTS = frozenset(
    ("revolve_angle", "transform_rotation_angle", "twist_angle", "extrude_taper_angle")
)
UNSIGNED_ANGLE_SLOTS = frozenset(
    ("sketch_cs_rotation", "arc_sweep_angle", "ellipse_start_angle")
)
ANGLE_TABLES = {}
for _slot in SIGNED_ANGLE_SLOTS:
    _positive = _TAPER_POSITIVE if _slot == "extrude_taper_angle" else _TURN_POSITIVE
    ANGLE_TABLES[_slot] = tuple(-x for x in reversed(_positive[1:])) + _positive
for _slot in UNSIGNED_ANGLE_SLOTS:
    ANGLE_TABLES[_slot] = _HALF_TURN + tuple(
        2 * math.pi - x for x in reversed(_HALF_TURN[:-1])
    )


def _nearest(values, x):
    right = bisect_left(values, x)
    if right == 0:
        return 0
    if right == len(values):
        return right - 1
    return right if x >= (values[right - 1] + values[right]) / 2 else right - 1


def _angle_bin(x, slot):
    if slot in SIGNED_ANGLE_SLOTS:
        positive = _TAPER_POSITIVE if slot == "extrude_taper_angle" else _TURN_POSITIVE
        index = _nearest(positive, abs(x))
        return 511 - index if x < 0 else 511 + index
    # Reflect the upper half so complementary angles use the same rule.
    if x <= math.pi:
        return _nearest(_HALF_TURN, x)
    return 1022 - _nearest(_HALF_TURN, 2 * math.pi - x)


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
    if slot in ANGLE_TABLES:
        return _angle_bin(x, slot)
    if a == -b:
        return 512 + round((512 if x < 0 else 511) * x / b)
    return round((x - a) * 1023 / (b - a))


def dequantize(q, slot):
    if type(q) is not int or not 0 <= q < 1024:
        raise ValueError("invalid_bin")
    a, b = RANGES[slot]
    if slot in ANGLE_TABLES:
        return 0.0 if q == 1023 else ANGLE_TABLES[slot][q]
    if a == -b:
        return (q - 512) * b / (512 if q <= 512 else 511)
    return a + (b - a) * q / 1023
