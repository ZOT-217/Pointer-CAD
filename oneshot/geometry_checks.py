"""Prepare the occupied geometry of a valid multi-solid result for scoring."""

import math


def scoring_shape(shape):
    """Union overlapping solids so internal/duplicate faces cannot cancel voxels.

    This changes only the scoring representation of the occupied set, never the
    generated program, execution status or saved prediction STEP. Disjoint
    assemblies pass through untouched, preserving their original tessellation.
    """
    solids = shape.Solids()
    info = {
        "input_solids": len(solids),
        "output_solids": len(solids),
        "overlap_union": False,
    }
    if len(solids) < 2:
        return shape, info
    boxes = [s.BoundingBox() for s in solids]
    volumes = [abs(s.Volume()) for s in solids]
    overlap = False
    for i in range(len(solids)):
        for j in range(i):
            a, b = boxes[i], boxes[j]
            if all(
                min(getattr(a, axis + "max"), getattr(b, axis + "max"))
                > max(getattr(a, axis + "min"), getattr(b, axis + "min"))
                for axis in ("x", "y", "z")
            ):
                intersection = solids[i].intersect(solids[j])
                volume = sum(s.Volume() for s in intersection.Solids())
                if volume > max(volumes[i], volumes[j]) * 1e-7:
                    overlap = True
                    break
        if overlap:
            break
    if not overlap:
        return shape, info
    merged = solids[0].fuse(*solids[1:]).clean()
    volume = merged.Volume()
    tolerance = max(sum(volumes), 1e-12) * 1e-6
    if (
        not merged.isValid()
        or not merged.Solids()
        or not math.isfinite(volume)
        or volume <= 0
        or volume < max(volumes) - tolerance
        or volume > sum(volumes) + tolerance
    ):
        raise ValueError("Cannot construct a valid occupied union for scoring")
    info.update(
        output_solids=len(merged.Solids()),
        overlap_union=True,
        component_volume_sum=sum(volumes),
        union_volume=volume,
    )
    return merged, info
