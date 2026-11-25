"""Reuse the Image+PC causal conditioning check with PCAD output losses."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from pcad_extended.networks.model import PCADModel
from pcad_extended.conditioning.pointcloud import PointCloud, PointCloudConditioner
from pcad_extended.conditioning.assets import ordered_rgb
from pcad_extended.conditioning.inputs import matched_record
from pcad_extended.representation.grammar import encode
from pcad_extended.representation.geometry_codec import tagged as T
from tests.test_pcad_extended_feedback import Backbone, Geometry, KEYS


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, cloud):
        return cloud.coord * self.scale, cloud.coord


class PointInputTests(unittest.TestCase):
    def test_points_influence_output_and_only_projectors_receive_gradients(self):
        torch.manual_seed(5)
        model = PCADModel(Backbone())
        model.geometry = Geometry()
        model.point_conditioner = PointCloudConditioner(
            Encoder(), 3, hidden_size=4, token_count=2
        )
        model.train()
        self.assertFalse(model.point_conditioner.encoder.training)
        payload, _ = encode(
            T("st", bodies=[KEYS[0]], transform=T("move", vector=[0, 0, 0]))
        )
        payload["operation"] = "TransformFeature"
        inputs = {
            "input_ids": torch.tensor([[0, 1, 1, 0]]),
            "point_start": 1,
            "point_count": 2,
            "point_cloud": PointCloud(torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0]])),
        }
        snapshot = {"candidate_banks": {"BODY": KEYS}}

        def language(backbone, embeddings, mask, positions):
            return SimpleNamespace(last_hidden_state=embeddings.cumsum(1))

        target = "pcad_extended.networks.qwen35."
        with (
            patch(target + "position_ids", return_value=None),
            patch(target + "language_forward", side_effect=language),
        ):
            loss, _ = model.action_loss(inputs, payload, snapshot, ".")
            loss.backward()
            for group in (
                model.point_conditioner.feature_projector,
                model.point_conditioner.coordinate_projector,
            ):
                self.assertGreater(
                    sum(float(p.grad.square().sum()) for p in group.parameters()), 0
                )
            self.assertTrue(
                all(
                    p.grad is None for p in model.point_conditioner.encoder.parameters()
                )
            )
            with torch.no_grad():
                changed = {
                    **inputs,
                    "point_cloud": PointCloud(inputs["point_cloud"].coord + 4),
                }
                other, _ = model.action_loss(changed, payload, snapshot, ".")
                self.assertGreater(abs(float(loss - other)), 1e-5)

    def test_association_and_input_asset_boundary(self):
        refs = [{"view_index": i, "path": f"view_{i:02d}.png"} for i in range(8)]
        record = {
            "source": "s",
            "record_key": "sample",
            "identity": ["s", "sample", "000", "v000"],
            "split": "train",
            "assets": {"rgb": refs},
        }
        canonical = {
            **record,
            "variant_id": "000-v000",
            "assets": {
                "rgb": list(reversed(refs)),
                "pointcloud_surface": {"path": "points.npz"},
                "crs": {"path": "gt.json"},
            },
        }
        joined = matched_record(record, canonical)
        self.assertEqual(set(joined["assets"]), {"rgb", "pointcloud_surface"})
        self.assertEqual(ordered_rgb(joined["assets"]["rgb"]), refs)
        matched_record({**record, "split": "val"}, {**canonical, "split": "validation"})
        with self.assertRaisesRegex(ValueError, "identity"):
            matched_record(record, {**canonical, "record_key": "different"})


if __name__ == "__main__":
    unittest.main()
