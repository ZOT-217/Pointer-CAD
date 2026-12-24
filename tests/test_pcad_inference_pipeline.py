"""Bounded actual CAD execution/export and shard/resume/checkpoint contracts."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from pcad_extended.inference.generation import (
    put,
    sanitize,
    run_records,
    checkpoint_identity,
    load_checkpoint,
)
from pcad_extended import CONTRACT
from pcad_extended.inference.rollout import rollout
from pcad_extended.representation.grammar import encode
from pcad_extended.representation.geometry_codec import tagged as T
from pcad_extended.inference.parallel import prepare, merge


def record(i=0):
    return dict(
        contract=CONTRACT,
        source="fixture",
        record_key=str(i),
        identity=["fixture", "train", "000", "v000"],
        split="val",
        assets={
            "rgb": [
                dict(path=f"view_{j}.png", view_index=j) for j in reversed(range(8))
            ]
        },
        normalization={"global": {"center": [0.01, 0.02, 0.03], "scale": 100.0}},
        actions=[{"secret": "must not reach inference"}],
        native="forbidden",
    )


class GeneratedFixture:
    """Deterministic predictions use ONLY the current generated bank."""

    def eval(self):
        return self

    def encode_conditioning(self, inputs):
        return inputs

    def generate(self, inputs, snapshot, root, **kwargs):
        banks = snapshot["candidate_banks"]
        assert set(banks) == {"EDGE", "FACE", "BODY", "PROFILE", "SKETCH_REFERENCE"}
        if snapshot["step_index"] == 0:
            assert not any(banks.values())
            tree = T(
                "ss",
                plane=T("cplane", origin=[0, 0, 0], normal=[0, 0, 1], x_axis=[1, 0, 0]),
                placement={},
                scale=1,
                profiles=[
                    T(
                        "sp",
                        loops=[
                            T(
                                "sl",
                                curves=[
                                    T("ln", start=p)
                                    for p in ([0, 0], [1, 0], [1, 1], [0, 1])
                                ],
                            )
                        ],
                    )
                ],
                references=[],
            )
            payload, _ = encode(tree)
        elif snapshot["step_index"] == 1:
            assert len(banks["PROFILE"]) == 1 and not banks["FACE"]
            payload, _ = encode(
                T(
                    "se",
                    profiles=[banks["PROFILE"][0]],
                    combine=T("new"),
                    start=T("base"),
                    extents=T("one", first=T("dist", distance=1)),
                )
            )
        else:
            assert banks["FACE"] and banks["EDGE"] and banks["BODY"]
            payload, _ = encode(terminal=True)
        return payload["value_ids"], payload["pointer_values"], None


def test_live_rollout_exports_step_stl_in_source_mm(tmp_path):
    import cadquery as cq

    transform = record()["normalization"]["global"]
    state, bodies = rollout(
        GeneratedFixture(),
        {},
        tmp_path / "generated",
        global_transform=transform,
        max_actions=2,
    )
    assert state.step_index == 2
    data = json.loads((tmp_path / "generated/result.json").read_text())
    assert (
        data["units"] == "CAD_WORLD_MM" and data["valid_brep"] and data["solids"] == 1
    )
    loaded = cq.importers.importStep(data["step"]).val()
    expected = state.context.bodies[bodies[0]].BoundingBox()
    actual = loaded.BoundingBox()
    assert actual.xmin == pytest.approx(expected.xmin / 100 + 10, abs=1e-5)
    assert actual.ymin == pytest.approx(expected.ymin / 100 + 20, abs=1e-5)
    assert actual.zmin == pytest.approx(expected.zmin / 100 + 30, abs=1e-5)
    assert actual.xlen == pytest.approx(expected.xlen / 100, abs=1e-5)
    assert Path(data["stl"]).stat().st_size > 100
    assert len((tmp_path / "generated/events.jsonl").read_text().splitlines()) == 3


def test_failure_preserves_partial_geometry_and_never_counts_as_completion(tmp_path):
    class Fail(GeneratedFixture):
        def generate(self, inputs, snapshot, root, **kw):
            if snapshot["step_index"] == 2:
                raise ValueError("generated_invalid_grammar:test")
            return super().generate(inputs, snapshot, root, **kw)

    with pytest.raises(ValueError, match="invalid_grammar"):
        rollout(
            Fail(),
            {},
            tmp_path / "failed",
            global_transform=record()["normalization"]["global"],
        )
    failure = json.loads((tmp_path / "failed/failure.json").read_text())
    assert failure["committed_actions"] == 2 and failure["completed"] is False
    assert Path(failure["partial_export"]["step"]).exists()
    assert not (tmp_path / "failed/result.step").exists()


def test_current_checkpoint_roundtrip_does_not_add_modality(tmp_path):
    from pcad_extended.networks.checkpoint import inference_payload
    from test_pcad_inference_cache import setup_model

    model, _, _ = setup_model()
    config = dict(
        model="pretrained",
        point_weights=None,
        max_action_tokens=20992,
        native_bf16=False,
        require_fast_path=False,
    )
    saved = inference_payload(model, config, 31481)
    saved["optimizer"] = {"never_load_to_GPU": torch.ones(5)}
    saved["training"] = {"rank_states": [{"rng": ("python", torch.ones(3))}]}
    path = tmp_path / "step-00031481.pt"
    torch.save(saved, path)
    cfg = dict(checkpoint=checkpoint_identity(path), max_context=20992)
    restored, _, _ = setup_model()
    with (
        patch(
            "pcad_extended.networks.model.build_model", return_value=restored
        ) as build,
        patch(
            "cad_backbones.qwen35.load_processor",
            return_value=object(),
        ),
    ):
        loaded, _, meta = load_checkpoint(cfg, "cpu")
        assert meta["global_step"] == 31481 and meta["modality"] == "image"
        assert build.call_args.kwargs["gradient_checkpointing"] is False
        assert meta["bn_policy"] == "current_geometry_statistics"
        assert not loaded.training
        for name, v in saved["model"].items():
            torch.testing.assert_close(loaded.state_dict()[name], v)
        with pytest.raises(ValueError, match="cannot_add_point"):
            load_checkpoint(dict(cfg, point_weights="unwanted.pth"), "cpu")


def test_sharding_resume_keeps_failures_and_sanitizes_inputs(tmp_path):
    records = [sanitize(record(i)) for i in range(3)]
    assert all("actions" not in r and "native" not in r for r in records)
    assert [r["view_index"] for r in records[0]["assets"]["rgb"]] == list(range(8))
    cfg = dict(
        checkpoint={"path": "fixture.pt"},
        max_actions=734,
        max_tokens=14770,
        max_context=20992,
    )
    keys = prepare(records, tmp_path, cfg, 2)

    def loader(*args):
        return GeneratedFixture(), None, dict(point_weights=None)

    def fake_rollout(model, inputs, target, **kwargs):
        target.mkdir(parents=True)
        if inputs["bad"]:
            put(target / "failure.json", dict(stage="generation", committed_actions=0))
            raise ValueError("bad prediction")
        put(target / "result.json", dict(valid_brep=True))
        return SimpleNamespace(step_index=2), ["body_1"]

    def inputs(processor, rec, device, **kwargs):
        assert "actions" not in rec
        return {"bad": rec["record_key"] == "1"}

    with (
        patch(
            "pcad_extended.conditioning.inputs.multimodal_inputs", side_effect=inputs
        ),
        patch("pcad_extended.inference.rollout.rollout", side_effect=fake_rollout),
    ):
        for rank in range(2):
            run_records(
                records[rank::2],
                tmp_path / f"shard-{rank}",
                cfg,
                device="cpu",
                loader=loader,
            )
        ledger = tmp_path / "shard-0/generations.jsonl"
        before = ledger.read_bytes()
        with ledger.open("ab") as f:
            f.write(b'{"interrupted":')

        def forbidden(*args):
            raise AssertionError("completed resume loaded model")

        run_records(
            records[::2],
            tmp_path / "shard-0",
            cfg,
            device="cpu",
            resume=True,
            loader=forbidden,
        )
        assert ledger.read_bytes() == before
    summary = merge(tmp_path, keys, 2)
    assert (
        summary["denominator"] == 3
        and summary["completed"] == 2
        and summary["attempted"] == 3
    )
    assert [
        r["key"]
        for r in map(
            json.loads, (tmp_path / "generations.jsonl").read_text().splitlines()
        )
    ] == keys
    with pytest.raises(ValueError, match="frozen configuration"):
        prepare(records, tmp_path, dict(cfg, max_actions=1), 2)


def test_idle_shards_and_changed_resume_selection(tmp_path):
    records = [sanitize(record(0))]
    cfg = dict(checkpoint={"path": "fixture.pt"})
    keys = prepare(records, tmp_path, cfg, 4)
    for rank in range(1, 4):

        def forbidden(*args):
            raise AssertionError("idle rank loaded model")

        summary = run_records(
            [], tmp_path / f"shard-{rank}", cfg, device="cpu", loader=forbidden
        )
        assert summary["attempted"] == 0
    shard = tmp_path / "shard-0"
    shard.mkdir()
    put(shard / "summary.json", {"all_records_attempted": True})
    row = {"key": keys[0], "completed": False, "valid_brep": False}
    (shard / "generations.jsonl").write_text(json.dumps(row) + "\n")
    assert merge(tmp_path, keys, 4)["denominator"] == 1
    with pytest.raises(ValueError, match="frozen configuration"):
        run_records(
            [],
            tmp_path / "shard-1",
            dict(cfg, max_tokens=1),
            device="cpu",
            resume=True,
            loader=forbidden,
        )


def test_live_native_matches_offline_for_lines_and_circles(tmp_path):
    import cadquery as cq
    import numpy as np
    from pcad_extended.candidates.brep_sampling import sample_owner
    from pcad_extended.execution.state import State
    from pcad_extended.inference.rollout import write_live_snapshot

    shape = cq.Workplane("XY").box(24, 16, 8).faces(">Z").workplane().hole(6).val()
    body = "body_000001"
    transform = {"center": [0.003, 0.001, -0.002], "scale": 20.0}
    sample_owner(shape, body, transform, tmp_path / "offline")
    state = State(global_transform=transform, active_bodies=(body,))
    state.context.bodies[body] = shape.translate((-3, -1, 2)).scale(20)
    state.body_graph[body] = ("terminal", ())
    snap = write_live_snapshot(state, tmp_path)
    block = snap["owners"][0]["block"]
    with (
        np.load(tmp_path / "offline.npz") as a,
        np.load(tmp_path / f"{block}.npz") as b,
    ):
        for name in ("face_features", "edge_features", "loose_edge_features"):
            np.testing.assert_allclose(a[name], b[name], atol=1e-5, rtol=1e-5)
        assert len(a["edge_features"]) and len(a["loose_edge_features"])
