"""Record-frame datum geometry and a local, source-preserving CRS adapter."""

from copy import copy
from types import FunctionType
import numpy as np
from cadquery2crs.crs.geometry.selection import (
    world_datum_geometry,
    validate_selection_use,
)
from pcad_extended.representation.normalization import spatial


def identity_transform():
    return {"center": [0.0, 0.0, 0.0], "scale": 1.0}


def model_datum(name, transform):
    return spatial(
        world_datum_geometry(name), np.asarray(transform["center"]), transform["scale"]
    )


def source_geometry(geometry, transform):
    # spatial(p, -s*c, 1/s) = p/s + c. Direction components stay unchanged.
    s = transform["scale"]
    c = np.asarray(transform["center"])
    return spatial(geometry, -s * c, 1 / s)


def validate_feature(handler, feature, path, context, transform):
    """Run the original validator, adapting only datum source comparisons.

    The upstream Sketch validator imports validate_selection_use as a global
    and has no frame hook. Bind that one dependency in a local function copy;
    never monkeypatch the shared module or change the handler/feature/context.
    The original validator still checks every field and source identity.
    """
    if feature["type"] != "Sketch":
        return handler.validate(feature, path, context)

    def selection_in_frame(value, path, ctx, **kwargs):
        if value.get("source", {}).get("type") != "WorldDatum":
            return validate_selection_use(value, path, ctx, **kwargs)
        record = ctx.selections.get(value.get("selection"))
        if record is None:
            return validate_selection_use(value, path, ctx, **kwargs)
        view = copy(ctx)
        view.selections = {
            **ctx.selections,
            value["selection"]: {
                **record,
                "geometry": source_geometry(record["geometry"], transform),
            },
        }
        validate_selection_use(value, path, view, **kwargs)
        return record["geometry"]

    original = handler.validate
    local = FunctionType(
        original.__code__,
        {**original.__globals__, "validate_selection_use": selection_in_frame},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    return local(feature, path, context)
