"""Small CPU checks for the B4-E2 owner Body scoring context."""

import io
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models.crs_pointercad.brep_bridge import FrozenCandidateKey
from models.crs_pointercad.candidates import CandidateBank, CandidateView
from models.crs_pointercad.contracts import (
    BodyRecord,
    BodyVersionRegistry,
    CandidateEntry,
    ExecutionState,
    ExternalKey,
    PointerType,
)
from models.crs_pointercad.model import CRSExpandedPointerCAD


class Snapshot:
    def __init__(self, rows):
        self.rows = rows

    def candidates(self, kind, *, include_historical=False):
        label = str(getattr(kind, "value", kind))
        rows = self.rows.get(label, ())
        return (
            rows
            if include_historical
            else tuple(row for row in rows if not row.metadata.get("historical"))
        )


def _state():
    body_keys = [
        FrozenCandidateKey("BODY", owner, 0) for owner in ("body_new", "body_old")
    ]
    edge_keys = [
        FrozenCandidateKey("EDGE", owner, 4) for owner in ("body_new", "body_old")
    ]
    rows = {
        "BODY": tuple(
            SimpleNamespace(key=key, metadata={}, geometry=None) for key in body_keys
        ),
        "EDGE": tuple(
            SimpleNamespace(key=key, metadata={"historical": i == 1}, geometry=None)
            for i, key in enumerate(edge_keys)
        ),
    }
    geometry = {"faces": [{"center": [0, 0, 0], "area": 1.0}]}
    new = BodyRecord(
        ExternalKey("body_new"), 4, "BooleanFeature", active=True, geometry=geometry
    )
    old = BodyRecord(
        ExternalKey("body_old"), 1, "ExtrudeFeature", active=False, geometry=geometry
    )
    face = torch.linspace(0, 1, 128)
    edge = torch.linspace(1, 2, 128)
    return ExecutionState(
        action_index=5,
        body_version_registry=BodyVersionRegistry({new.key: new, old.key: old}),
        certified_snapshot=Snapshot(rows),
        native_body_face_embeddings={"body_new": (face,), "body_old": (face.clone(),)},
        native_edge_embeddings={key: edge.clone() for key in edge_keys},
    )


def _model(treatment):
    return CRSExpandedPointerCAD(
        hidden_dim=16,
        grammar_vocab_size=32,
        use_native_brep=True,
        numeric_profile="v05",
        edge_owner_context=treatment,
    )


def test_zero_initialization_shared_parameter_parity_and_edge_gradient():
    torch.manual_seed(20261016)
    baseline = _model(False)
    torch.manual_seed(20261016)
    treatment = _model(True)
    common = dict(baseline.named_parameters())
    assert all(
        torch.equal(parameter, common[name])
        for name, parameter in treatment.named_parameters()
        if name in common
    )
    assert treatment.edge_owner_context.projection.weight.shape == (128, 128)
    assert torch.count_nonzero(treatment.edge_owner_context.projection.weight) == 0
    assert (
        treatment.training_config()["trainable_groups"]["edge_owner_context"] == 16384
    )

    state = _state()
    base_bank = baseline.candidate_view(state, PointerType.EDGE)
    treated_bank = treatment.candidate_view(state, PointerType.EDGE)
    hidden = torch.linspace(-1, 1, treatment.hidden_dim)
    assert torch.equal(base_bank.embeddings(), treated_bank.embeddings())
    assert torch.equal(
        baseline.query_heads.score(hidden, base_bank, PointerType.EDGE),
        treatment.query_heads.score(hidden, treated_bank, PointerType.EDGE),
    )
    optimizer = torch.optim.AdamW(
        (p for p in treatment.parameters() if p.requires_grad), lr=1e-4
    )
    assert any(
        treatment.edge_owner_context.projection.weight is p
        for group in optimizer.param_groups
        for p in group["params"]
    )
    logits = treatment.query_heads.score(hidden, treated_bank, PointerType.EDGE)
    F.cross_entropy(logits.unsqueeze(0), torch.tensor([0])).backward()
    assert torch.count_nonzero(treatment.edge_owner_context.projection.weight.grad) > 0


def test_owner_context_aligns_cross_body_peers_and_keeps_native_feedback():
    state = _state()
    model = _model(True)
    base_bank = CandidateView(
        state,
        encoders={
            PointerType.EDGE: model.encoders[PointerType.EDGE.value],
            PointerType.BODY: model.encoders[PointerType.BODY.value],
        },
    ).bank(PointerType.EDGE)
    body_bank = CandidateView(
        state,
        encoders={
            PointerType.BODY: model.encoders[PointerType.BODY.value],
        },
    ).bank(PointerType.BODY)
    with torch.no_grad():
        model.edge_owner_context.projection.weight.copy_(torch.eye(128))
    contextual = model.edge_owner_context(state, base_bank, body_bank)
    assert [entry.external_key for entry in contextual] == [
        entry.external_key for entry in base_bank
    ]
    assert torch.equal(base_bank.embeddings()[0], base_bank.embeddings()[1])
    assert not torch.equal(contextual.embeddings()[0], contextual.embeddings()[1])
    for i in range(2):
        assert torch.equal(
            model.feedback_for(PointerType.EDGE, contextual, i),
            model.feedback(PointerType.EDGE, base_bank.entries[i].embedding),
        )
    reversed_bank = model.edge_owner_context(
        state, base_bank.permute_storage([1, 0]), body_bank
    )
    assert torch.equal(reversed_bank.embeddings(), contextual.embeddings().flip(0))
    state.certified_provenance = {
        "verified_pointer_targets": {"poison": "body_old"},
        "target_candidate": "body_new",
    }
    assert torch.equal(
        model.edge_owner_context(state, base_bank, body_bank).embeddings(),
        contextual.embeddings(),
    )

    same_body = CandidateBank.build(
        PointerType.EDGE,
        [
            base_bank.entries[0],
            CandidateEntry(
                FrozenCandidateKey("EDGE", "body_new", 5),
                None,
                base_bank.entries[0].embedding,
                {"historical": False},
            ),
        ],
    )
    same_context = model.edge_owner_context(state, same_body, body_bank)
    assert torch.equal(same_context.embeddings()[0], same_context.embeddings()[1])


def test_missing_owner_schema_and_body_lookup_are_distinct():
    state = _state()
    model = _model(True)
    view = CandidateView(
        state,
        encoders={
            PointerType.EDGE: model.encoders[PointerType.EDGE.value],
            PointerType.BODY: model.encoders[PointerType.BODY.value],
        },
    )
    edges, bodies = view.bank(PointerType.EDGE), view.bank(PointerType.BODY)
    old = state.body_version_registry.records.pop(ExternalKey("body_old"))
    with pytest.raises(ValueError, match="pre-action Body registry"):
        model.edge_owner_context(state, edges, bodies)
    state.body_version_registry.records[old.key] = old
    state.certified_snapshot.rows["BODY"] = state.certified_snapshot.rows["BODY"][:1]
    with pytest.raises(ValueError, match="certified EDGE owner"):
        model.edge_owner_context(state, edges, bodies)
    state = _state()
    with pytest.raises(ValueError, match="encoded BODY candidate lookup"):
        model.edge_owner_context(
            state, edges, CandidateBank.build(PointerType.BODY, bodies.entries[:1])
        )

    opaque = CandidateBank.build(
        PointerType.EDGE,
        [
            CandidateEntry(
                "edge_opaque",
                None,
                edges.entries[0].embedding,
                {"owner": "body_new", "historical": False},
            )
        ],
    )
    assert len(model.edge_owner_context(state, opaque, bodies)) == 1
    conflicting = CandidateBank.build(
        PointerType.EDGE,
        [
            CandidateEntry(
                edges.entries[0].external_key,
                None,
                edges.entries[0].embedding,
                {"owner": "body_old", "historical": False},
            )
        ],
    )
    with pytest.raises(ValueError, match="CandidateKey owner disagrees"):
        model.edge_owner_context(state, conflicting, bodies)


def test_noncertified_inference_state_and_ragged_action_alignment():
    state = _state()
    state.active_brep_state = state.certified_snapshot
    state.certified_snapshot = None
    state.native_body_face_embeddings = {
        ExternalKey(key): rows
        for key, rows in state.native_body_face_embeddings.items()
    }
    model = _model(True)
    model.eval()
    bank = model.candidate_view(state, PointerType.EDGE)
    assert [entry.external_key.owner for entry in bank] == ["body_new", "body_old"]
    assert len(bank) == 2

    first = _state()
    second = _state()
    second.certified_snapshot.rows["EDGE"] = tuple(
        reversed(second.certified_snapshot.rows["EDGE"])
    )
    ids = torch.tensor([[2, 3, 4, 5], [2, 3, 4, 5]])
    output = model.forward_ragged(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=(first, second),
        pointer_specs=(
            ((1, PointerType.EDGE), (2, PointerType.EDGE)),
            ((1, PointerType.EDGE),),
        ),
    )
    assert [
        [entry.external_key.owner for entry in bank]
        for row in output.candidate_banks_by_example
        for bank in row
    ] == [["body_new", "body_old"], ["body_new", "body_old"], ["body_old", "body_new"]]
    for logits, hidden, bank in zip(
        output.pointer_logits,
        (h for row in output.pointer_hidden_by_example for h in row),
        output.candidate_banks,
    ):
        assert torch.equal(
            logits, model.query_heads.score(hidden, bank, PointerType.EDGE)
        )


def test_two_saved_cross_body_duplicate_states_have_owner_body_rows():
    root = Path(
        "/mnt/afs/L202500475/cadquery2crs-native-v2-certified-9k/outputs/native-v2-certified-9k-v3/records"
    )
    cases = (
        (
            "abc11a2dad0dd8775384",
            17,
            ("body_000010", 14),
            (("body_000001", 14), ("body_000003", 14), ("body_000007", 14)),
        ),
        (
            "a30eabde9f1dae8c36bf",
            23,
            ("body_000012", 32),
            (("body_000001", 8), ("body_000002", 8), ("body_000003", 8)),
        ),
    )
    if not all((root / record / "record.pack").is_file() for record, *_ in cases):
        pytest.skip("saved Native V2 examples are unavailable")
    for record, step, current, peers in cases:
        with ZipFile(root / record / "record.pack") as pack:
            prefix = f"step-{step:06d}/"
            data = json.loads(pack.read(prefix + "state.json"))
            view = json.loads(pack.read(prefix + "view.json"))
            body_owners = {row["key"]["owner"] for row in data["candidates"]["BODY"]}
            edge_owners = {row["key"]["owner"] for row in data["candidates"]["EDGE"]}
            node_owners = {row["body_id"] for row in data["body_nodes"]}
            assert edge_owners <= body_owners <= node_owners
            assert all(
                row["creation_action_index"] < step
                for row in data["body_nodes"]
                if row["body_id"] in edge_owners
            )
            edge_rows = {
                (row["key"]["owner"], row["key"]["local_index"]): row
                for row in data["candidates"]["EDGE"]
            }
            assert {owner for owner, _ in (current, *peers)} <= body_owners
            assert current[0] in data["active_bodies"]
            assert all(owner in data["historical_bodies"] for owner, _ in peers)
            assert not edge_rows[current]["metadata"]["historical"]
            assert all(edge_rows[peer]["metadata"]["historical"] for peer in peers)

            blocks = {row["owner"]: row["block"] for row in view["owners"]}

            def raw_edge(pair):
                owner, local_index = pair
                block = blocks[owner]
                meta = json.loads(pack.read(f"payloads/{block}.json"))
                with np.load(
                    io.BytesIO(pack.read(f"payloads/{block}.npz")), allow_pickle=False
                ) as arrays:
                    index = next(
                        i
                        for i, key in enumerate(meta["keys"][1])
                        if key["owner"] == owner and key["local_index"] == local_index
                    )
                    return arrays["edge_features"][index].copy()

            target = raw_edge(current)
            assert all(np.array_equal(target, raw_edge(peer)) for peer in peers)


LAUNCHER = (
    Path(__file__).resolve().parents[1]
    / "config/pointer_v05_owner_state_context_acp.sh"
)


def test_launcher_uses_own_latest_checkpoint_including_completed_step(tmp_path):
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    output = tmp_path / "experiment"
    fake_python = tmp_path / "fake-python"
    fake_python.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "with open(os.environ['B4_TEST_CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    fake_python.chmod(0o755)
    source = LAUNCHER.read_text()
    script = root / "config" / LAUNCHER.name
    script.write_text(
        source.replace(
            "PYTHON_BIN=/root/miniconda/envs/PointerCAD/bin/python",
            f"PYTHON_BIN={fake_python}",
        ).replace(
            "OUTPUT=/mnt/afs/L202500475/experiment/pointer-v05-b4-scaleup-20261016/pilot128-owner-state-context",
            f"OUTPUT={output}",
        )
    )
    calls = tmp_path / "calls.jsonl"
    env = {**os.environ, "B4_TEST_CALLS": str(calls)}
    first = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=10
    )
    assert first.returncode == 0, first.stderr
    argv = [json.loads(line) for line in calls.read_text().splitlines()]
    trainer = next(
        args for args in argv if "scripts/train_pointer_v05_scaleup.py" in args
    )
    assert "--owner-state-context" in trainer and "--resume" not in trainer
    assert trainer[trainer.index("--max-steps") + 1] == "622"
    (output / "metrics.jsonl").write_text("existing metrics\n")
    for step in (0, 346, 622):
        (output / f"step-{step:08d}.pt").write_bytes(b"published checkpoint")
        result = subprocess.run(
            ["bash", str(script)], env=env, capture_output=True, text=True, timeout=10
        )
        assert result.returncode == 0, result.stderr
        argv = [json.loads(line) for line in calls.read_text().splitlines()]
        trainer = [
            args for args in argv if "scripts/train_pointer_v05_scaleup.py" in args
        ][-1]
        assert trainer[trainer.index("--resume") + 1] == str(
            output / f"step-{step:08d}.pt"
        )
