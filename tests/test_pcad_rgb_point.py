"""Point influence, checkpoint completeness, and canonical association regressions."""

import json
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from torch import nn
from pcad_extended.model import PCADModel
from pcad_extended.grammar import encode, VOCABULARY
from pcad_extended.geometry import tagged as T
from pcad_extended.pointcloud import PointCloud, PointCloudConditioner
from pcad_extended.checkpoint import inference_payload, load_model_state
from pcad_extended.training_data import ordered_rgb, matched_record, FinalRelease
from pcad_extended.sampling import action_blocks


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(3, 4)
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=4), image_token_id=2
        )

    def get_input_embeddings(self):
        return self.embedding


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, cloud):
        return cloud.coord * self.scale, cloud.coord


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(128))

    def forward(self, *args):
        return {("BODY", "body_000001", 0): self.vector}


def tiny_model():
    model = PCADModel(Backbone())
    model.geometry = Geometry()
    model.point_conditioner = PointCloudConditioner(
        Encoder(), 3, hidden_size=4, token_count=2
    )
    return model


def test_point_branch_influences_language_and_receives_updates():
    torch.manual_seed(5)
    model = tiny_model()
    model.train()
    assert not model.point_conditioner.encoder.training
    key = {"kind": "BODY", "owner": "body_000001", "local_index": 0}
    payload, _ = encode(T("st", bodies=[key], transform=T("move", vector=[0, 0, 0])))
    payload["operation"] = "TransformFeature"
    inputs = {
        "input_ids": torch.tensor([[0, 1, 1, 0]]),
        "point_start": 1,
        "point_count": 2,
        "point_cloud": PointCloud(torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0]])),
    }
    snapshot = {"candidate_banks": {"BODY": [key]}}
    target = "models.crs_pointercad.backbone_qwen35."

    # Causal mixer makes the actual model's point prefix visible to target states.
    def language(backbone, embeddings, mask, positions):
        assert mask.eq(1).all()
        return SimpleNamespace(last_hidden_state=embeddings.cumsum(1))

    with (
        patch(target + "position_ids", return_value=None),
        patch(target + "language_forward", side_effect=language),
    ):
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=0.001
        )
        loss, _ = model(inputs, payload, snapshot, ".")
        loss.backward()
        before = {
            n: p.detach().clone() for n, p in model.point_conditioner.named_parameters()
        }
        for group in (
            model.point_conditioner.feature_projector,
            model.point_conditioner.coordinate_projector,
        ):
            assert sum(float(p.grad.square().sum()) for p in group.parameters()) > 0
        assert all(p.grad is None for p in model.point_conditioner.encoder.parameters())
        with torch.no_grad():
            changed = {
                **inputs,
                "point_cloud": PointCloud(inputs["point_cloud"].coord + 4),
            }
            other, _ = model(changed, payload, snapshot, ".")
            assert abs(float(loss - other)) > 1e-5
        optimizer.step()
        for n, p in model.point_conditioner.named_parameters():
            assert (
                torch.equal(before[n], p)
                if n.startswith("encoder.")
                else not torch.equal(before[n], p)
            )


def test_checkpoint_requires_every_trainable_tensor_and_vocabulary():
    model = tiny_model()
    saved = inference_payload(model, {"point_weights": "pretrained.pth"}, 5)
    assert not any(k.startswith("point_conditioner.encoder.") for k in saved["model"])
    restored = tiny_model()
    load_model_state(restored, saved)
    for n, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p, dict(restored.named_parameters())[n])
    del saved["model"]["point_conditioner.coordinate_projector.0.weight"]
    with pytest.raises(ValueError, match="trainable_state"):
        load_model_state(restored, saved)
    saved = inference_payload(model, {"point_weights": "pretrained.pth"}, 5)
    saved["vocabulary"] = list(reversed(VOCABULARY))
    with pytest.raises(ValueError, match="vocabulary"):
        load_model_state(restored, saved)


def test_rgb_archive_order_and_wrong_association():
    refs = [
        {
            "archive": "a.tar",
            "member": f"00000{i}-view_{i:02d}.png",
            "offset": i,
            "size": 1,
        }
        for i in range(8)
    ]
    assert ordered_rgb(list(reversed(refs))) == refs
    row = {
        "source": "cadquarry",
        "record_key": "x",
        "split": "train",
        "identity": ["s", "x", "000", "v000"],
        "assets": {"rgb": refs},
    }
    canonical = {
        **row,
        "variant_id": "000-v000",
        "assets": {"rgb": refs, "pointcloud_surface": {"path": "x.npz"}},
    }
    assert matched_record(row, canonical)["assets"] == canonical["assets"]
    with pytest.raises(ValueError, match="identity"):
        matched_record(row, {**canonical, "record_key": "other"})
    with pytest.raises(ValueError, match="views"):
        ordered_rgb(refs[:-1] + [refs[0]])


def test_partial_release_cannot_be_training_data(tmp_path):
    (tmp_path / "TRANSFER_REPORT.json").write_text(json.dumps({"status": "incomplete"}))
    (tmp_path / "report.json").write_text(json.dumps({"format": "pcad-extended-v1.1"}))
    with pytest.raises(ValueError, match="completed_strict_overlay"):
        FinalRelease(tmp_path, tmp_path)


def test_tail_and_resume_never_duplicate_actions():
    actions = list(range(35))
    blocks = list(action_blocks(actions, 16, 4))
    assert [x for block, _, _ in blocks for x in block] == actions
    assert [
        x for block, _, _ in action_blocks(actions, 16, 4, 16) for x in block
    ] == actions[16:]
    assert sum(map(len, blocks[-1][1])) == 3
    assert sum(not local for local in blocks[-1][1]) == 1
    with pytest.raises(ValueError, match="boundary"):
        list(action_blocks(actions, 16, 4, 7))


def test_final_release_counts_end_and_normalizes_validation_label(tmp_path):
    derived = tmp_path / "outputs/data/builds"
    canonical = tmp_path / "canonical"
    derived.mkdir()
    canonical.mkdir()
    counts = {}
    retained = {}
    for i, split in enumerate(("train", "val", "test")):
        rgb = [{"path": f"view_{v:02d}.png", "view_index": v} for v in range(8)]
        row = {
            "source": "s",
            "record_key": split,
            "identity": ["s", split, "000", "v000"],
            "variant_id": "000-v000",
            "split": "validation" if split == "val" else split,
            "action_count": i + 1,
            "assets": {"rgb": rgb, "pointcloud_surface": {"path": split + ".npz"}},
        }
        (canonical / f"{split}_records.jsonl").write_text(json.dumps(row) + "\n")
        entry = {
            "source": "s",
            "record_key": split,
            "split": split,
            "status": "retained",
            "actions": i + 1,
            "action_lengths": [4] * (i + 1) + [1],
            "path": split + "/supervision.json",
        }
        (derived / f"{split}_records.jsonl").write_text(json.dumps(entry) + "\n")
        counts[split] = {"records": 1, "actions": i + 1}
        retained[split] = counts[split]
    (derived / "complete.json").write_text(
        json.dumps(
            {"format": "pcad-extended-v1.1", "shards": 8, "records": 3, "retained": 3}
        )
    )
    (derived / "report.json").write_text(
        json.dumps(
            {"format": "pcad-extended-v1.1", "input": counts, "retained": retained}
        )
    )
    release = FinalRelease(derived, canonical)
    assert release.counts["train"] == {
        "records": 1,
        "construction_actions": 1,
        "supervised_actions": 2,
    }
    assert release.canonical["val"][("s", "val")]["split"] == "val"
    assert "test" not in release.canonical


def test_current_sequence_guard_accepts_old_20748_plus_point_tokens(tmp_path):
    from pcad_extended.training_data import Actions

    (tmp_path / "snapshot.json").write_text("{}")
    payload = {"value_ids": [1] * 20000, "snapshot": "snapshot.json"}
    row = {"record_key": "sample-54578", "actions": 1, "action_lengths": [20000, 1]}
    corpus = Actions.__new__(Actions)
    corpus.max_length = 20992
    corpus.rows = [row]
    corpus.cached = (
        0,
        tmp_path,
        {"record_key": "sample-54578", "actions": [payload], "end": {}},
        {"input_ids": torch.zeros((1, 876), dtype=torch.long)},
    )
    _, length = corpus.item(0, 0)
    assert length == 20876
    corpus.cached[3]["input_ids"] = torch.zeros((1, 993), dtype=torch.long)
    with pytest.raises(ValueError, match="positions=20993"):
        corpus.item(0, 0)


def test_checkpoint_rejects_pre_strict_contract():
    model = tiny_model()
    saved = inference_payload(model, {"point_weights": "test"}, 0)
    saved.pop("contract")
    with pytest.raises(ValueError, match="checkpoint_vocabulary_or_architecture"):
        load_model_state(model, saved)
