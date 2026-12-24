"""Export executed model geometry in original CAD_WORLD_MM coordinates."""

import json
from pathlib import Path
import numpy as np


def export_bodies(state, bodies, output, *, partial=False):
    import cadquery as cq

    output = Path(output)
    scale = float(state.global_transform["scale"])
    center = np.asarray(state.global_transform["center"], dtype=float)
    if (
        scale <= 0
        or not np.isfinite(scale)
        or center.shape != (3,)
        or not np.isfinite(center).all()
    ):
        raise ValueError("invalid_inverse_transform")
    # The CRS executor already multiplied dimensionless model lengths by 1000.
    shapes = [
        state.context.bodies[b].scale(1.0 / scale).translate(tuple(center * 1000.0))
        for b in bodies
    ]
    if not shapes:
        raise ValueError("empty_export")
    compound = cq.Compound.makeCompound(shapes)
    stem = "partial-result" if partial else "result"
    cq.exporters.export(compound, str(output / f"{stem}.step"))
    cq.exporters.export(
        compound, str(output / f"{stem}.stl"), tolerance=0.1, angularTolerance=0.1
    )
    bbox = compound.BoundingBox()
    result = dict(
        partial=partial,
        bodies=list(bodies),
        units="CAD_WORLD_MM",
        inverse="source_mm = kernel_mm / scale + center_metres * 1000",
        valid_brep=all(s.isValid() for s in shapes),
        solids=len(compound.Solids()),
        volume_mm3=compound.Volume(),
        bbox_mm=[bbox.xmin, bbox.ymin, bbox.zmin, bbox.xmax, bbox.ymax, bbox.zmax],
        step=str(output / f"{stem}.step"),
        stl=str(output / f"{stem}.stl"),
    )
    (output / f"{stem}.json").write_text(json.dumps(result, indent=2))
    return result
