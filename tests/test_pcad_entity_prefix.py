"""Round four: rollout, shared image framing, and current-vs-historical keys."""

import json
import math
import torch
from PIL import Image, ImageDraw
from pcad_extended.conditioning.inputs import crop_views
from pcad_extended.conditioning.history import committed, attach_prefix, ROLES
from pcad_extended.inference.rollout import rollout
from pcad_extended.networks.spatial import body_attributes, curve_attributes
from pcad_extended.representation.grammar import encode, BANK_KINDS
from pcad_extended.representation.geometry_codec import tagged as T
from test_pcad_inference_pipeline import GeneratedFixture, record


def test_common_crop_keeps_relative_scale_and_off_centre_feature():
    views = [Image.new("RGB", (256, 256), "gray") for _ in range(8)]
    for i, im in enumerate(views):
        ImageDraw.Draw(im).rectangle((100, 100, 150 if i else 210, 150), fill="white")
    out = crop_views(views)
    assert all(im.size == (256, 256) for im in out)
    bounds = [
        im.convert("L").point(lambda x: 255 if x > 200 else 0).getbbox() for im in out
    ]
    assert bounds[0][0] == bounds[1][0] < 100 and 210 < bounds[0][2] < 256
    assert bounds[0][1:4:2] == bounds[1][1:4:2]


def test_trim_and_closed_curve_stats():
    raw = torch.zeros(1, 2, 2, 8)
    raw[..., 7] = 1
    raw[0, 0, 0, 7] = 0
    raw[0, 0, 0, :3] = 999
    face, _, body = body_attributes(raw, [], [])
    assert face[0, 0] == body[0, 0] == 0 and face[0, -1] == 0.75
    pts = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]]])
    attrs = curve_attributes(pts)[0]
    assert attrs.tolist() == [0.5, 0.5, 0, 1, 1, 0, 0, 0, 0, 4, 1]


def test_boolean_selection_order_survives_consumption():
    keys = [dict(kind="BODY", owner=b, local_index=0) for b in "ABCD"]
    a, _ = encode(
        T(
            "sb",
            operation="<cut>",
            targets=keys[:1],
            tools=keys[1:3],
            raw=False,
            glue=False,
            tolerance=None,
        )
    )
    h = committed(a["value_ids"], a["pointer_values"], 1)
    assert [ROLES[r] for r, k in h.objects] == ["targets", "tools", "tools"]
    banks = {k: [] for k in BANK_KINDS}
    banks["BODY"] = keys
    snap = dict(step_index=1, active_bodies=["D"], candidate_banks=banks)
    attach_prefix(snap, [h])
    assert snap["current_keys"] == [("BODY", "D", 0)]
    assert snap["extra_tokens"] == 5 and len(snap["candidate_banks"]["BODY"]) == 4


def test_committed_rollout_matches_training_prefix(tmp_path):
    seen = []

    class Live(GeneratedFixture):
        entity_prefix = True

        def generate(self, inputs, snapshot, root, **kwargs):
            seen.append(snapshot)
            return super().generate(inputs, snapshot, root, **kwargs)

    rollout(
        Live(),
        {},
        tmp_path / "live",
        global_transform=record()["normalization"]["global"],
        max_actions=2,
        export=False,
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "live/events.jsonl").read_text().splitlines()
    ]
    history = []
    for i, snap in enumerate(seen):
        assert tuple(history) == snap["committed"]
        if i < 2:
            history.append(
                committed(events[i]["value_ids"], events[i]["pointer_values"], i)
            )
    assert history[-1].attributes[-3] == math.log(2)
    assert seen[1]["current_keys"][0][0] == "PROFILE"
    assert {key[0] for key in seen[2]["current_keys"]} == {"BODY", "FACE", "EDGE"}
