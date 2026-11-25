"""Strict five-bank/Sketch-plane contract, without CAD execution."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from pcad_extended.representation.grammar import (
    encode,
    tokens_from_ids,
    pointer_selections,
    TOKEN_ID,
    VOCABULARY,
    BANK_KINDS,
)
from pcad_extended.representation.geometry_codec import tagged as T
from pcad_extended.execution.state import State, key_dict, candidate_snapshot
from pcad_extended.candidates.native import FrozenState
from pcad_extended.networks.model import PCADModel
from pcad_extended.networks.geometry_encoder import GeometryEncoder
from pcad_extended.candidates.native_inputs import key_string
from pcad_extended.execution.datum_frame import model_datum, identity_transform
from pcad_extended.representation.encoder import Encoder
from cadquery2crs.crs.geometry.selection import world_datum_geometry
from tests.test_pcad_extended_feedback import Backbone

FIELD = ("<ss>", "plane")
PLANE = T("cplane", origin=[0, 0, 0], normal=[0, 0, 1], x_axis=[1, 0, 0])


def sketch(plane=PLANE, refs=None):
    return T(
        "ss",
        plane=plane,
        placement=(
            dict(direction="<zp>", origin=[0, 0], offset=0, rotation=0)
            if plane["tag"] == "<pface>"
            else {}
        ),
        scale=1,
        profiles=[],
        references=refs or [],
    )


class PlaneTests(unittest.TestCase):
    def test_only_five_banks_and_no_datum_or_reference_plane_pointer(self):
        state = State()
        banks, parameters = candidate_snapshot(state)
        self.assertEqual(set(banks), set(BANK_KINDS))
        self.assertEqual(parameters, [])
        self.assertTrue(all(not bank for bank in banks.values()))
        for kind, tag in [("WORLD_DATUM", "<pface>"), ("SKETCH_REFERENCE", "<pref>")]:
            with self.assertRaises(ValueError):
                encode(
                    sketch(
                        {
                            "tag": tag,
                            "value": dict(kind=kind, owner="XY", local_index=0),
                        }
                    )
                )
        payload, _ = encode(sketch())
        self.assertEqual(tokens_from_ids(payload["value_ids"])[1], "<cplane>")
        self.assertFalse(payload["pointer_targets"])
        self.assertTrue(all(v == "NA" for v in payload["pointer_values"]))

    def test_reference_creation_is_still_post_commit(self):
        reference = {"geometry": world_datum_geometry("XY"), "roles": ["feature_input"]}
        feature = {
            "type": "Sketch",
            "transform": {},
            "profiles": {},
            "references": {"reference_000001": reference},
        }
        document = {
            "features": {"sketch_000001": feature},
            "sequence": [{"feature": "sketch_000001"}],
        }
        norm = {"global": identity_transform()}
        before = FrozenState({"step_index": 0, "candidates": {}}, document, norm)
        key = dict(kind="SKETCH_REFERENCE", owner="reference_000001", local_index=0)
        raw = {
            "step_index": 1,
            "candidates": {
                "SKETCH_REFERENCE": [dict(key=key, geometry={}, metadata={})]
            },
        }
        after = FrozenState(raw, document, norm)
        self.assertFalse(before.reference_data)
        self.assertEqual(before.bank("SKETCH_REFERENCE"), ())
        self.assertEqual(key_dict(after.bank("SKETCH_REFERENCE")[0]), key)
        with self.assertRaises(ValueError):
            before.bind("SKETCH_REFERENCE", key)
        refs = [T("cref", geometry=PLANE, roles=["<fi>"], projection=None)]
        payload, _ = encode(sketch(refs=refs))
        self.assertEqual(
            tokens_from_ids(payload["value_ids"])[-3:], ["<end>", "<end>", "<es>"]
        )
        self.assertEqual(
            payload["vector_substeps"][0]["available_after"], "SketchCommit"
        )
        body = dict(kind="BODY", owner="body_000001", local_index=0)
        # A subsequent operation can still select a persistent reference.
        payload, _ = encode(
            T(
                "st",
                bodies=[body],
                transform=T("rot", axis={"tag": "<pref>", "value": key}, angle=1.0),
            )
        )
        self.assertEqual(payload["pointer_targets"][1]["slot"], "SKETCH_REFERENCE")

    def test_world_and_reference_planes_encode_directly(self):
        transform = {"center": [0.2, 0.3, 0.4], "scale": 2.0}
        datum = model_datum("XY", transform)
        doc = {"selections": {"s": {"geometry": datum}}}
        encoder = Encoder(doc, {"global": transform}, {})
        for source in (
            {"type": "WorldDatum", "name": "XY"},
            {"type": "SketchReference", "reference": "reference_000001"},
        ):
            use = {"selection": "s", "source": source}
            plane = encoder.reference(
                use, "$.features.sketch_000001.reference_plane", "PLANE"
            )
            self.assertEqual(plane["tag"], "<cplane>")
            self.assertEqual(plane["value"]["origin"], [-0.4, -0.6, -0.8])
        datum["origin"]["z"] += 0.25
        with self.assertRaisesRegex(ValueError, "WorldDatum_geometry_mismatch"):
            encoder.reference(
                {"selection": "s", "source": {"type": "WorldDatum", "name": "XY"}},
                "$.features.sketch_000001.reference_plane",
                "PLANE",
            )

    def test_empty_context_has_no_frame_dependence_and_old_snapshots_fail(self):
        geometry = GeometryEncoder().eval()
        model = PCADModel(Backbone())
        inputs = {"input_ids": torch.tensor([[0]])}
        prefixes = []
        for transform in (
            identity_transform(),
            {"center": [0.2, -0.3, 0.4], "scale": 2.0},
        ):
            banks, parameters = candidate_snapshot(State(global_transform=transform))
            snapshot = dict(
                owners=[],
                profiles={},
                references={},
                parameter_candidates=parameters,
                candidate_banks=banks,
                step_index=0,
                global_transform=transform,
            )
            features = geometry(".", snapshot)
            self.assertEqual(features, {})
            prefixes.append(model.prefix(inputs, features))
        torch.testing.assert_close(*prefixes, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "legacy_datum"):
            geometry(
                ".",
                dict(snapshot, parameter_candidates=[{"key": {"kind": "WORLD_DATUM"}}]),
            )

    def test_training_and_free_generation_use_same_face_bank(self):
        keys = [dict(kind="FACE", owner="body_000001", local_index=i) for i in range(2)]
        features = {key_string(key): torch.eye(128)[i] for i, key in enumerate(keys)}

        class Geometry(nn.Module):
            def forward(self, *args):
                return features

        model = PCADModel(Backbone())
        model.geometry = Geometry()
        inputs = {"input_ids": torch.tensor([[0]])}
        payload, _ = encode(sketch({"tag": "<pface>", "value": keys[0]}))
        payload["operation"] = "Sketch"
        snapshot = {"candidate_banks": {"FACE": keys}}
        seen = []

        def forward(backbone, embeddings, *args):
            return SimpleNamespace(last_hidden_state=embeddings)

        def score(h, bank, **kwargs):
            seen.append(bank.detach().clone())
            return torch.arange(len(bank), 0, -1, dtype=bank.dtype)

        with (
            patch("pcad_extended.networks.qwen35.position_ids", return_value=None),
            patch(
                "pcad_extended.networks.qwen35.language_forward",
                side_effect=forward,
            ),
            patch.object(model, "score", side_effect=score),
        ):
            loss, details = model.action_loss(
                inputs, payload, snapshot, ".", return_details=True
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            expected = model.value_embedding.weight[
                TOKEN_ID["<pface>"]
            ] + model.feedback(features[key_string(keys[0])])
            torch.testing.assert_close(details["inputs"][2], expected)
            plan = iter(payload["value_ids"])
            model.eval()

            class Head(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = nn.Parameter(torch.zeros(1))

                def forward(self, h):
                    logits = torch.full((len(VOCABULARY),), -100.0)
                    logits[next(plan)] = 100.0
                    return logits

            model.value_head = Head()
            ids, lane, _ = model.generate(inputs, snapshot, ".", use_cache=False)
        self.assertEqual(pointer_selections(ids, lane)[1], keys[0])
        self.assertEqual(len(seen), 2)
        torch.testing.assert_close(seen[0], seen[1])
        self.assertEqual(seen[0].shape, (2, 128))


if __name__ == "__main__":
    unittest.main()
