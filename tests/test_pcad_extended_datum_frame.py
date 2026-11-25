"""WorldDatum source validation in a per-record model coordinate frame."""

import unittest
from copy import deepcopy
import numpy as np
from cadquery2crs.crs.contexts import ValidationContext
from cadquery2crs.crs.geometry.selection import (
    world_datum_geometry,
    geometry_equivalent,
    LENGTH_GRID,
)
from pcad_extended.execution.datum_frame import (
    identity_transform,
    model_datum,
    source_geometry,
    validate_feature,
)
from pcad_extended.execution.state import State, candidate_snapshot, key_dict
from pcad_extended.execution.lowering import Lowerer
from cadquery2crs.crs.features import REGISTRY as HANDLERS
from pcad_extended.candidates.native import FrozenState
from pcad_extended.representation.grammar import encode, parse, tokens_from_ids
from tests.test_pcad_extended_planes import sketch, FIELD

FRAME = {"center": [0.125, -0.25, 0.004], "scale": 44.44444444444444}


class DatumFrameTests(unittest.TestCase):
    def test_all_datums_transform_and_inverse(self):
        for name in ("XY", "YZ", "XZ"):
            with self.subTest(name=name):
                source = world_datum_geometry(name)
                model = model_datum(name, FRAME)
                np.testing.assert_allclose(
                    list(model["origin"].values()),
                    -FRAME["scale"] * np.asarray(FRAME["center"]),
                    atol=LENGTH_GRID,
                )
                for field in ("normal", "x_axis", "y_axis"):
                    self.assertEqual(model[field], source[field])
                self.assertTrue(
                    geometry_equivalent(source_geometry(model, FRAME), source)
                )
                self.assertEqual(model_datum(name, identity_transform()), source)
                # Zero-centered scaling leaves the original datum unchanged.
                self.assertEqual(
                    model_datum(name, {"center": [0, 0, 0], "scale": 19.0}), source
                )

    def test_frozen_live_banks_do_not_contain_frame_geometry(self):
        live = State(global_transform=deepcopy(FRAME))
        frozen = FrozenState(
            {"step_index": 0, "candidates": {}},
            {"sequence": [], "features": {}},
            {"global": deepcopy(FRAME)},
        )
        self.assertEqual(candidate_snapshot(frozen), candidate_snapshot(live))
        self.assertEqual(candidate_snapshot(live)[1], [])
        self.assertTrue(all(not bank for bank in candidate_snapshot(live)[0].values()))

    def test_original_validation_retained_and_bad_source_rejected(self):
        # The source-data adapter remains unchanged, but WorldDatum is no longer
        # a generated pointer. Construct a source validator fixture directly.
        state = State(global_transform=deepcopy(FRAME))
        from pcad_extended.representation.geometry_codec import tagged as T

        payload, _ = encode(
            sketch(T("cplane", origin=[0, 0, 0], normal=[0, 0, 1], x_axis=[1, 0, 0]))
        )
        tree, _ = parse(tokens_from_ids(payload["value_ids"]), {}, bind=state.bind)
        lower = Lowerer(state)
        feature = {"name": "Sketch 1", **lower.action(tree)}
        use = feature["reference_plane"]
        use["source"] = {"type": "WorldDatum", "name": "XY"}
        lower.selections[use["selection"]]["geometry"] = model_datum("XY", FRAME)
        selections = deepcopy(lower.selections)
        handler = HANDLERS["Sketch"]
        before = deepcopy((feature, selections))
        upstream_hook = handler.validate.__globals__["validate_selection_use"]
        # Upstream validator still rejects normalized geometry without the adapter.
        with self.assertRaisesRegex(Exception, "selection_source_mismatch"):
            handler.validate(
                feature, "$.action", ValidationContext(selections=selections)
            )
        validate_feature(
            handler,
            feature,
            "$.action",
            ValidationContext(selections=selections),
            FRAME,
        )
        self.assertEqual((feature, selections), before)
        self.assertIs(
            handler.validate.__globals__["validate_selection_use"], upstream_hook
        )
        # Wrong frame, corrupted offset, and forged identity all remain failures.
        with self.assertRaisesRegex(Exception, "selection_source_mismatch"):
            validate_feature(
                handler,
                feature,
                "$.action",
                ValidationContext(selections=selections),
                identity_transform(),
            )
        bad = deepcopy(selections)
        bad[feature["reference_plane"]["selection"]]["geometry"]["origin"]["z"] += 0.1
        with self.assertRaisesRegex(Exception, "selection_source_mismatch"):
            validate_feature(
                handler, feature, "$.action", ValidationContext(selections=bad), FRAME
            )
        bad_feature = deepcopy(feature)
        bad_feature["reference_plane"]["source"]["name"] = "YZ"
        with self.assertRaisesRegex(Exception, "selection_source_mismatch"):
            validate_feature(
                handler,
                bad_feature,
                "$.action",
                ValidationContext(selections=selections),
                FRAME,
            )
        identity_selections = deepcopy(selections)
        identity_selections[use["selection"]]["geometry"] = world_datum_geometry("XY")
        handler.validate(
            feature, "$.action", ValidationContext(selections=identity_selections)
        )


if __name__ == "__main__":
    unittest.main()
