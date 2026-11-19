"""v2.2 scoped OCC constructor: only exactly equal knots share multiplicity."""


def _make_nurbs_edge(curve, point_transform):
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

    control_points = [point_transform(point) for point in curve["control_points"]]
    poles = TColgp_Array1OfPnt(1, len(control_points))
    weights = TColStd_Array1OfReal(1, len(control_points))
    for index, (point, weight) in enumerate(
        zip(control_points, curve["weights"]), start=1
    ):
        poles.SetValue(index, gp_Pnt(point.x, point.y, point.z))
        weights.SetValue(index, float(weight))

    distinct_knots = []
    multiplicities = []
    for value in curve["knots"]:
        knot = float(value)
        if not distinct_knots or knot != distinct_knots[-1]:
            distinct_knots.append(knot)
            multiplicities.append(1)
        else:
            multiplicities[-1] += 1

    knots = TColStd_Array1OfReal(1, len(distinct_knots))
    mults = TColStd_Array1OfInteger(1, len(distinct_knots))
    for index, (knot, multiplicity) in enumerate(
        zip(distinct_knots, multiplicities), start=1
    ):
        knots.SetValue(index, knot)
        mults.SetValue(index, multiplicity)

    spline = Geom_BSplineCurve(
        poles,
        weights,
        knots,
        mults,
        int(curve["degree"]),
        bool(curve["is_periodic"]),
    )
    return cq.Edge(BRepBuilderAPI_MakeEdge(spline).Edge())


def install_exact_knot_constructor():
    from cadquery2crs.crs.geometry import curves

    curves._make_nurbs_edge = _make_nurbs_edge
