"""Compare a predicted STEP model with a reference STEP model."""

from pathlib import Path
import runpy


def shape_of(obj):
    import cadquery as cq

    if isinstance(obj, cq.Workplane):
        shapes = [v for v in obj.vals() if isinstance(v, cq.Shape)]
        if not shapes:
            raise ValueError("result contains no shapes")
        return shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    if isinstance(obj, cq.Shape):
        return obj
    raise ValueError("result is not a CadQuery Workplane or Shape")


def sample_surface(shape, n=4096, seed=20261103):
    import numpy as np

    vertices, faces = shape.tessellate(0.05, 0.1)
    xyz = np.array([v.toTuple() for v in vertices])
    tri = xyz[np.array(faces, dtype=int)]
    areas = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    rng = np.random.default_rng(seed)
    chosen = tri[rng.choice(len(tri), n, p=areas / areas.sum())]
    u = np.sqrt(rng.random((n, 1)))
    v = rng.random((n, 1))
    return (1 - u) * chosen[:, 0] + u * (1 - v) * chosen[:, 1] + u * v * chosen[:, 2]


def normalize_shape(shape, mode):
    """Independent isotropic size normalization; no rotation or axis stretching."""
    import numpy as np
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    # Avoid cached tessellation changing the bounding box and normalization.
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    bounds = box.Get()
    low, high = np.array(bounds[:3]), np.array(bounds[3:])
    extent = high - low
    center = (high + low) / 2
    size = float(max(extent) if mode == "bbox-longest" else np.linalg.norm(extent))
    if mode not in ("bbox-longest", "bbox-diagonal"):
        raise ValueError("unknown normalization mode")
    if not np.isfinite(size) or size <= 0:
        raise ValueError("normalization requires a finite positive bounding-box size")
    transformed = shape.translate(tuple(-center)).scale(1 / size)
    return transformed, {
        "center": center.tolist(),
        "original_extent": extent.tolist(),
        "scale": 1 / size,
        "normalized_diagonal_squared": float((extent @ extent) / size**2),
    }


def compare_voxel_rotations(
    p, r, publish, *, resolution=64, rotation_step=45, points=10000, tolerance=1.0
):
    import numpy as np

    api = runpy.run_path(str(Path(__file__).with_name("voxel_geometry.py")))
    preparation = runpy.run_path(str(Path(__file__).with_name("geometry_checks.py")))
    p, pred_preparation = preparation["scoring_shape"](p)
    r, ref_preparation = preparation["scoring_shape"](r)

    def mesh(shape):
        vertices, faces = shape.tessellate(tolerance)
        return api["Mesh"](
            np.asarray([v.toTuple() for v in vertices], dtype=np.float32),
            np.asarray(faces, dtype=np.int64),
        )

    prediction, reference = mesh(p), mesh(r)
    publish({"stage": "rotation_search", "normalization": "radial"})
    diagnostics = []
    iou, angle, angles, rotated, normalized_reference = api["search"](
        prediction,
        reference,
        resolution=resolution,
        rotation_step=rotation_step,
        diagnostics=diagnostics,
    )
    result = {
        "stage": "chamfer",
        "iou": iou,
        "max_voxel_iou": iou,
        "geometry_preparation": {
            "prediction": pred_preparation,
            "reference": ref_preparation,
        },
        "best_rotation_degrees": angle,
        "rotation_iou": angles,
        "zero_rotation_voxel_iou": angles[0],
        "normalization": "radial",
        "voxelization_diagnostics": diagnostics,
        "alignment": "independent bbox centering; max(XY radial diameter, Z extent) scaling; best Z rotation by voxel IoU",
        "voxel_resolution": resolution,
        "rotation_step_degrees": rotation_step,
        "tessellation_tolerance": tolerance,
        "chamfer_points": points,
        "chamfer_definition": "sum of two directional mean squared distances; seed=0 for both",
        "chamfer_squared_normalized": None,
    }
    empty_reference = diagnostics[0]["occupied"] == 0
    empty_prediction = not any(d["occupied"] for d in diagnostics[1:])
    if empty_reference or empty_prediction:
        # A positive-volume solid with no occupied grid samples is unresolved,
        # not evidence of a geometric mismatch. No winning pose is measurable.
        role = "reference" if empty_reference else "prediction"
        result.update(
            stage="underresolved",
            metric_status="underresolved_voxels",
            iou=None,
            max_voxel_iou=None,
            zero_rotation_voxel_iou=None,
            best_rotation_degrees=None,
            rotation_iou={a: None for a in angles},
            iou_error=f"Empty {role} voxel mask at resolution {resolution}",
            chamfer_squared=None,
            chamfer_distance=None,
        )
        publish(result)
        result["unaligned_chamfer_squared"] = api["chamfer"](
            api["normalize"](prediction), normalized_reference, count=points
        )
        result["chamfer_rotation_degrees"] = 0
        return result
    result["metric_status"] = "scored"
    publish(result)
    cd = api["chamfer"](rotated, normalized_reference, count=points)
    result.update(stage="complete", chamfer_distance=cd, chamfer_squared=cd)
    return result


def compare(
    pred_path,
    ref_path,
    publish=None,
    normalization="none",
    geometry_metric="solid",
    **geometry_options,
):
    import cadquery as cq
    import numpy as np
    from scipy.spatial import cKDTree

    publish = publish or (lambda result: None)
    publish({"stage": "import_step"})
    p = shape_of(cq.importers.importStep(str(pred_path)))
    r = shape_of(cq.importers.importStep(str(ref_path)))
    if geometry_metric == "voxel":
        if normalization != "radial":
            raise ValueError("Voxel rotation search requires radial normalization")
        return compare_voxel_rotations(p, r, publish, **geometry_options)
    publish({"stage": "chamfer"})
    a = sample_surface(p)
    b = sample_surface(r, seed=20261104)
    box = r.BoundingBox()
    diag2 = box.xlen**2 + box.ylen**2 + box.zlen**2
    transforms = None
    if normalization != "none":
        p, pt = normalize_shape(p, normalization)
        r, rt = normalize_shape(r, normalization)
        # Preserve baseline tessellation, sample count and seeds. Transform the
        # sampled surfaces exactly as the solids used for Boolean IoU.
        a = (a - np.array(pt["center"])) * pt["scale"]
        b = (b - np.array(rt["center"])) * rt["scale"]
        diag2 = rt["normalized_diagonal_squared"]
        transforms = {"prediction": pt, "reference": rt}
    cd = float(
        ((cKDTree(b).query(a)[0] ** 2).mean() + (cKDTree(a).query(b)[0] ** 2).mean())
        / 2
    )
    result = {
        "chamfer_squared": cd,
        "chamfer_squared_normalized": cd / max(diag2, 1e-12),
        "chamfer_points": 4096,
        "normalization": normalization,
        "alignment": (
            "none; original coordinate frame"
            if normalization == "none"
            else "independent bounding-box centering and isotropic scaling; no rotation"
        ),
        "normalization_transforms": transforms,
    }
    result["stage"] = "iou"
    publish(result)
    try:
        intersection = p.intersect(r).Volume()
        union = p.Volume() + r.Volume() - intersection
        result["iou"] = (
            float(max(0, min(1, intersection / union))) if union > 0 else None
        )
    except Exception as e:
        result["iou"] = None
        result["iou_error"] = repr(e)
    result["stage"] = "complete"
    return result
