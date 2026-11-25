"""Regressions from bounded failed ACP records; no production inputs required."""

from copy import deepcopy
import unittest
import numpy as np
from pcad_extended.representation.geometry_codec import point, tagged, xyz
from pcad_extended.representation.normalization import spatial
from pcad_extended.candidates.native import FrozenState
from pcad_extended.execution.lowering import Lowerer
from pcad_extended.execution.state import candidate_snapshot
from pcad_extended.representation.grammar import BANK_KINDS
from pcad_extended.representation.encoder import Encoder


class ProductionTests(unittest.TestCase):
    def test_surface_control_net_transform_preserves_rational_geometry(self):
        source = dict(
            type="NurbsSurface",
            u_degree=1,
            v_degree=1,
            control_points=[
                [point([0, 0, 1]), point([0, 2, 2])],
                [point([3, 0, 2]), point([3, 2, 4])],
            ],
            weights=[[1.0, 0.5], [0.75, 1.0]],
            u_knots=[0.0, 0.0, 1.0, 1.0],
            v_knots=[0.0, 0.0, 1.0, 1.0],
            is_u_periodic=False,
            is_v_periodic=False,
        )
        original = deepcopy(source)
        center = np.array([0.25, -0.5, 2.0])
        scale = 3.5
        transformed = spatial(source, center, scale)
        for field in set(source) - {"control_points"}:
            self.assertEqual(transformed[field], source[field])
        poles = np.array([[xyz(p) for p in row] for row in source["control_points"]])
        moved = np.array(
            [[xyz(p) for p in row] for row in transformed["control_points"]]
        )
        self.assertEqual(moved.shape, (2, 2, 3))
        # Rational evaluation commutes with the existing affine transform.
        for u, v in [(0, 0), (0.2, 0.7), (1, 1)]:
            weights = np.outer([1 - u, u], [1 - v, v]) * source["weights"]
            evaluate = (
                lambda p: (p * weights[..., None]).sum(axis=(0, 1)) / weights.sum()
            )
            np.testing.assert_allclose(
                evaluate(moved), (evaluate(poles) - center) * scale, atol=1e-12
            )
        restored = spatial(transformed, -scale * center, 1 / scale)
        np.testing.assert_allclose(
            [[xyz(p) for p in row] for row in restored["control_points"]],
            poles,
            atol=1e-12,
        )
        self.assertEqual(source, original)
        # One-dimensional curve control points keep their existing behavior.
        curve = dict(type="NurbsCurve3D", control_points=source["control_points"][0])
        np.testing.assert_allclose(
            [xyz(p) for p in spatial(curve, center, scale)["control_points"]], moved[0]
        )
        key = dict(kind="FACE", owner="body_000001", local_index=0)
        state = FrozenState(
            dict(
                step_index=0,
                candidates={"FACE": [dict(key=key, geometry=source, metadata={})]},
            ),
            dict(sequence=[], features={}),
            {"global": dict(center=center.tolist(), scale=scale)},
        )
        banks, _ = candidate_snapshot(state)
        self.assertEqual(banks["FACE"], [key])
        self.assertEqual(set(banks), set(BANK_KINDS))
        face = state.bind("FACE", key, ("<ss>", "plane"))
        with self.assertRaisesRegex(ValueError, "selected_face_is_not_planar"):
            Lowerer(state).action(tagged("ss", plane={"tag": "<pface>", "value": face}))

    def test_nonplanar_sketch_reference_is_named_filter(self):
        for typ in ("CylinderSurface", "ConeSurface", "NurbsSurface"):
            with self.subTest(typ=typ):
                doc = dict(
                    features={
                        "sketch_000001": dict(
                            type="Sketch", reference_plane={"selection": "s"}
                        )
                    },
                    selections={"s": {"geometry": {"type": typ}}},
                )
                with self.assertRaisesRegex(
                    ValueError, "unsupported_variant:Sketch.nonplanar_reference:" + typ
                ):
                    Encoder(doc, {}, {}).action("sketch_000001")


if __name__ == "__main__":
    unittest.main()
