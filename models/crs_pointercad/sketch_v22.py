"""Opt-in v2.2 typed numeric payloads, with unchanged inherited atom/source map."""

from copy import deepcopy
from scripts.sketch_v22_codec import (
    VERSION,
    role_for,
    encode_count,
    positive_encode,
    MAX_DEGREE,
    operation_role,
    nonnegative_encode,
    CONTRACT_VERSION,
)
from .sketch_v2 import compile_sketch_v2


def compile_sketch_v22(record):
    r = compile_sketch_v2(record)
    r["sketch_version"] = VERSION
    knots = {}
    degrees = {}
    byposition = {}
    parameters = {t["position"]: t for t in r["parameter_targets"]}
    r["numeric_contract_version"] = CONTRACT_VERSION
    for site in r["numeric_sidecar"]:
        role = role_for(site["numeric_type"], site["json_path"], site["component"])
        value = site["value"]
        key = (site["action_index"], site["record_id"])
        parameter = parameters.get(site["position"], {})
        role = operation_role(parameter.get("role")) or role
        payload = {
            "contract": CONTRACT_VERSION,
            "parameter_role": parameter.get("role"),
            "schema": VERSION,
            "role": role,
            "subpositions": [],
            "minimum": 0,
        }
        if role == "degree":
            if not 1 <= value <= MAX_DEGREE:
                raise ValueError("degree outside OCC support")
            payload.update(subpositions=["degree"], target=int(value), minimum=1)
            degrees[key] = int(value)
        elif role == "count":
            minimum = (
                degrees[key] + 1
                if site["component"] == "control_points_count"
                else (
                    2
                    if site["component"] in ["knots_count", "points_count"]
                    else 1
                    if parameter.get("role") == "ResultBodyOrdinal"
                    else 0
                )
            )
            payload.update(
                subpositions=["hi", "lo"], target=encode_count(value), minimum=minimum
            )
            if value < minimum:
                raise ValueError("invalid count target")
        elif role in ["knot_initial", "knot_step"]:
            # Group by actual knot array path (supports independent arrays).
            array = site["json_path"].rsplit("[", 1)[0]
            if role == "knot_initial":
                knots[array] = value
                payload.update(subpositions=["initial"], target=value)
            else:
                previous = knots[array]
                delta = value - previous
                if delta < 0:
                    raise ValueError("nonmonotone GT")
                payload.update(
                    subpositions=["repeat_advance", "positive_delta"],
                    decision=0 if delta == 0 else 1,
                    previous=previous,
                    target=None if delta == 0 else positive_encode(delta, 10.0),
                )
                knots[array] = value
        elif role == "nonnegative_length":
            payload.update(
                subpositions=["sqrt_nonnegative"], target=nonnegative_encode(value)
            )
        elif role in ["positive_length", "positive_weight"]:
            payload.update(
                subpositions=["positive"],
                target=positive_encode(
                    value, 0.1 if role == "positive_length" else 1.0
                ),
            )
        site["v22"] = payload
        byposition[site["position"]] = payload
    for channel in ["parameter_targets", "geometry_scalar_targets"]:
        for t in r[channel]:
            t["v22"] = deepcopy(byposition[t["position"]])
    # Feedback retains physical values, with a separate semantic-role embedding.
    r["numeric_payload_schema"] = VERSION
    return r
