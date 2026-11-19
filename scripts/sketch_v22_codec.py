"""Torch-free v2.2 fixed numeric payload codec (physical CRS boundary retained).

Logical subpositions within ONE causal numeric site: count [hi,lo] big endian;
knot [REPEAT|ADVANCE, delta] (delta absent for REPEAT); first knot [initial].
No extra grammar tokens, GT domain extrema, approximate equality, or clamps.
"""

import math

VERSION = "sketch-v2.2"
CONTRACT_VERSION = "sketch-v2.2-contract-20261103"
MAX_COUNT = 65535
MAX_DEGREE = 25  # OCP Geom_BSplineCurve.MaxDegree_s(), inspected in existing CAD env
ROLES = (
    "signed_length",
    "positive_length",
    "nonnegative_length",
    "angle",
    "dimensionless",
    "degree",
    "count",
    "knot_initial",
    "knot_step",
    "positive_weight",
    "direction",
)


def positive_encode(value, scale):
    x = float(value) / scale
    if not math.isfinite(x) or x <= 0:
        raise ValueError("positive target must be finite and >0")
    return x + math.log(-math.expm1(-x))


def positive_decode(z, scale):
    z = float(z)
    if not math.isfinite(z):
        raise ValueError("nonfinite positive prediction")
    x = scale * (max(z, 0.0) + math.log1p(math.exp(-abs(z))))
    if not math.isfinite(x) or x <= 0:
        raise ValueError("positive prediction underflow/overflow; no clamp")
    return x


def encode_count(n):
    if isinstance(n, bool) or int(n) != n or not 0 <= n <= MAX_COUNT:
        raise ValueError("count outside uint16")
    return [int(n) // 256, int(n) % 256]


def decode_count(payload, minimum=0):
    if len(payload) != 2 or any(type(v) != int or not 0 <= v < 256 for v in payload):
        raise ValueError("expected two uint8 big-endian subpositions")
    value = payload[0] * 256 + payload[1]
    if value < minimum:
        raise ValueError("count below causal minimum")
    return value


def encode_knots(values, scale=10.0):
    if not values or any(not math.isfinite(x) for x in values):
        raise ValueError("empty/nonfinite knot sequence")
    out = [{"kind": "INITIAL", "value": float(values[0])}]
    for previous, current in zip(values, values[1:]):
        if current < previous:
            raise ValueError("knots decreasing")
        out.append(
            {"kind": "REPEAT"}
            if current == previous
            else {
                "kind": "ADVANCE",
                "delta": positive_encode(current - previous, scale),
            }
        )
    return {
        "version": VERSION,
        "count": encode_count(len(values)),
        "scale": scale,
        "values": out,
    }


def decode_knots(payload):
    if payload.get("version") != VERSION:
        raise ValueError("wrong numeric schema")
    count = decode_count(payload["count"], 1)
    values = payload["values"]
    if len(values) != count or values[0]["kind"] != "INITIAL":
        raise ValueError("knot count/initial mismatch")
    out = [float(values[0]["value"])]
    if not math.isfinite(out[0]):
        raise ValueError("nonfinite initial knot")
    for v in values[1:]:
        if v["kind"] == "REPEAT":
            out.append(out[-1])
        elif v["kind"] == "ADVANCE":
            value = out[-1] + positive_decode(v["delta"], payload["scale"])
            if not math.isfinite(value) or value <= out[-1]:
                raise ValueError("advance lost at float64 precision")
            out.append(value)
        else:
            raise ValueError("unknown knot decision")
    return out


def operation_role(parameter_role):
    # CRS v0.7 validators: magnitude and direction are separate for extrude.
    if parameter_role in ("ChamferDistance", "FilletRadius"):
        return "positive_length"
    if parameter_role in (
        "ShellThickness",
        "AlongDistance",
        "AgainstDistance",
        "BooleanTolerance",
    ):
        return "nonnegative_length"
    return None


def nonnegative_encode(value, scale=0.1):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("nonnegative target must be finite and >=0")
    return math.sqrt(value / scale)


def nonnegative_decode(value, scale=0.1):
    value = float(value)
    result = scale * value * value
    if not math.isfinite(result):
        raise ValueError("nonnegative prediction overflow; no clamp")
    return result


def role_for(kind, path="", component=""):
    field = str(component or path.rsplit(".", 1)[-1])
    if kind == "INTEGER":
        return "degree" if field in ("degree", "u_degree", "v_degree") else "count"
    if kind == "LENGTH":
        # Radius labels are semantic fields, never point coordinates/axis vectors.
        return (
            "positive_length"
            if field
            in (
                "radius",
                "major_radius",
                "minor_radius",
                "major_axis_length",
                "minor_axis_length",
            )
            else "signed_length"
        )
    if kind == "ANGLE":
        return "angle"
    if "knots[" in path or "knots[" in field:
        return "knot_initial" if field.endswith("[0]") else "knot_step"
    if "weights[" in path or "weights[" in field:
        return "positive_weight"
    if any(
        x in path + "." + field
        for x in ("axis", "normal", "direction", "reference_vector")
    ):
        return "direction"
    return "dimensionless"


def validate_curve(curve):
    degree = curve["degree"]
    cp = curve["control_points"]
    knots = curve["knots"]
    weights = curve["weights"]
    if type(degree) != int or not 1 <= degree <= MAX_DEGREE:
        raise ValueError("degree unsupported by OCC")
    encode_count(len(cp))
    encode_count(len(knots))
    if len(cp) < degree + 1 or len(weights) != len(cp):
        raise ValueError("CP/Degree/Weight count mismatch")
    if len(knots) < 2 or any(a > b for a, b in zip(knots, knots[1:])):
        raise ValueError("invalid knots")
    if any(not math.isfinite(float(x)) for x in knots + weights) or any(
        x <= 0 for x in weights
    ):
        raise ValueError("nonfinite knots or nonpositive weights")
    if type(curve["is_periodic"]) != bool:
        raise ValueError("periodicity must be explicit boolean")
    # Do not apply nonperiodic knot-count equation to periodic curves; OCC owns
    # the remaining periodic/multiplicity construction checks.


def serialize_curve(curve):
    from copy import deepcopy

    validate_curve(curve)
    return {
        "schema": VERSION,
        "degree": curve["degree"],
        "cp_count": encode_count(len(curve["control_points"])),
        "control_points": deepcopy(curve["control_points"]),
        "knot_payload": encode_knots(curve["knots"]),
        "weight_count": encode_count(len(curve["weights"])),
        "weights": list(curve["weights"]),
        "is_periodic": curve["is_periodic"],
    }


def parse_curve(payload):
    if payload.get("schema") != VERSION:
        raise ValueError("v2.1/v2.2 schema mismatch")
    count = decode_count(payload["cp_count"], payload["degree"] + 1)
    if (
        len(payload["control_points"]) != count
        or decode_count(payload["weight_count"]) != count
    ):
        raise ValueError("array length mismatch")
    curve = {
        "type": "NurbsCurve3D",
        "degree": payload["degree"],
        "control_points": payload["control_points"],
        "knots": decode_knots(payload["knot_payload"]),
        "weights": payload["weights"],
        "is_periodic": payload["is_periodic"],
    }
    validate_curve(curve)
    return curve
