"""Centered mesh normalization, voxel rotation search and surface distances."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray


def normalize(mesh):
    low, high = mesh.vertices.min(0), mesh.vertices.max(0)
    xyz = mesh.vertices - (low + high) * 0.5
    diameter = 2 * np.sqrt(np.square(xyz[:, :2]).sum(1)).max()
    size = max(float(diameter), float(high[2] - low[2]), 1e-12)
    return Mesh((xyz / size).astype(np.float32), mesh.faces)


def rotate(mesh, degrees):
    if degrees == 0:
        return mesh
    theta = np.deg2rad(degrees)
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    return Mesh(mesh.vertices @ matrix.T, mesh.faces)


def voxelize(mesh, resolution=64, diagnostics=None):
    import vtk
    from vtk.util.numpy_support import (
        numpy_to_vtk,
        numpy_to_vtkIdTypeArray,
        vtk_to_numpy,
    )

    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
    vtk.vtkMultiThreader.SetGlobalDefaultNumberOfThreads(1)
    if len(mesh.faces) == 0:
        raise ValueError("No mesh triangles")
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(mesh.vertices.astype(np.float32), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(
            np.arange(len(mesh.faces) + 1, dtype=np.int64) * 3, deep=True
        ),
        numpy_to_vtkIdTypeArray(mesh.faces.astype(np.int64).reshape(-1), deep=True),
    )
    surface = vtk.vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(cells)
    image = vtk.vtkImageData()
    image.SetDimensions(resolution, resolution, resolution)
    image.SetOrigin(-0.5, -0.5, -0.5)
    spacing = 1 / (resolution - 1)
    image.SetSpacing(spacing, spacing, spacing)
    image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    vtk_to_numpy(image.GetPointData().GetScalars())[:] = 1
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(surface)
    stencil.SetOutputOrigin(image.GetOrigin())
    stencil.SetOutputSpacing(image.GetSpacing())
    stencil.SetOutputWholeExtent(image.GetExtent())
    stencil.Update()
    apply = vtk.vtkImageStencil()
    apply.SetInputData(image)
    apply.SetStencilConnection(stencil.GetOutputPort())
    apply.ReverseStencilOff()
    apply.SetBackgroundValue(0)
    apply.Update()
    mask = vtk_to_numpy(apply.GetOutput().GetPointData().GetScalars()).astype(bool)
    if mask.any():
        if diagnostics is not None:
            diagnostics.append({"method": "stencil", "occupied": int(mask.sum())})
        return mask
    # Fall back to point containment when the stencil contains no occupied voxels.
    axis = np.linspace(-0.5, 0.5, resolution, dtype=np.float32)
    # VTK flattens image scalars with X fastest. Construct query points in that
    # same order; an ij (X,Y,Z) grid would flatten with Z fastest instead.
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    query_points = vtk.vtkPoints()
    query_points.SetData(numpy_to_vtk(grid, deep=True))
    query = vtk.vtkPolyData()
    query.SetPoints(query_points)
    enclosed = vtk.vtkSelectEnclosedPoints()
    enclosed.SetInputData(query)
    enclosed.SetSurfaceData(surface)
    enclosed.SetTolerance(1e-6)
    enclosed.Update()
    mask = vtk_to_numpy(
        enclosed.GetOutput().GetPointData().GetArray("SelectedPoints")
    ).astype(bool)
    if diagnostics is not None:
        diagnostics.append({"method": "containment", "occupied": int(mask.sum())})
    return mask


def search(prediction, reference, resolution=64, rotation_step=45, diagnostics=None):
    pred, ref = normalize(prediction), normalize(reference)
    truth = voxelize(ref, resolution, diagnostics)
    scores = {}
    for angle in range(0, 360, rotation_step):
        occupied = voxelize(rotate(pred, angle), resolution, diagnostics)
        union = np.count_nonzero(occupied | truth)
        scores[angle] = (
            float(np.count_nonzero(occupied & truth) / union) if union else 0.0
        )
    # Insertion order selects the first angle when scores tie, starting at zero.
    best = max(scores, key=scores.get)
    return scores[best], best, scores, rotate(pred, best), ref


def sample(mesh, count=10000):
    triangles = mesh.vertices[mesh.faces]
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    area = np.linalg.norm(np.cross(edge1, edge2), axis=1) * 0.5
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("Invalid surface area")
    rng = np.random.default_rng(0)
    selected = triangles[rng.choice(len(triangles), count, p=area / area.sum())]
    u, v = rng.random(count), rng.random(count)
    outside = u + v > 1
    u[outside], v[outside] = 1 - u[outside], 1 - v[outside]
    return (
        selected[:, 0]
        + u[:, None] * (selected[:, 1] - selected[:, 0])
        + v[:, None] * (selected[:, 2] - selected[:, 0])
    )


def chamfer(prediction, reference, count=10000):
    a, b = sample(prediction, count), sample(reference, count)
    ab = cKDTree(b).query(a)[0]
    ba = cKDTree(a).query(b)[0]
    return float(np.mean(ab**2) + np.mean(ba**2))
