import pytest
from types import SimpleNamespace
from models.crs_pointercad.selection import (
    SelectionState,
    selection_role,
    teacher_masks,
)
from models.crs_pointercad.brep_bridge import FrozenCandidateKey as Key


class Bank:
    def __init__(self, keys):
        self.keys = keys

    def __len__(self):
        return len(self.keys)

    def __iter__(self):
        return iter([SimpleNamespace(external_key=k) for k in self.keys])

    def index_to_external(self, i):
        return self.keys[i]

    def external_to_index(self, k):
        return self.keys.index(k)

    def positive_mask(self, keys):
        import torch

        return torch.tensor([k in keys for k in self.keys])


def roles(i):
    return (
        selection_role(
            "ChamferFeature", f"input_entities.edge_sides[{i}].edge", "EDGE"
        ),
        selection_role(
            "ChamferFeature",
            f"input_entities.edge_sides[{i}].distance_one_face",
            "FACE",
        ),
    )


def test_incident_reuse_loose_and_identity_permutation():
    e = [Key("EDGE", "body_000001", i) for i in range(3)]
    f = [Key("FACE", "body_000001", i) for i in range(2)] + [
        Key("FACE", "body_000002", 0)
    ]
    brep = SimpleNamespace(
        edge_keys=e[:2],
        face_keys=f,
        face_adjacency=[(0,), (0, 1)],
        loose_edge_keys=e[2:],
    )
    s = SelectionState.with_topology(brep)
    eb = Bank(e)
    fb = Bank(f[::-1])
    for i in range(3):
        er, fr = roles(i)
        s.observe(eb, er, i, enforce=True)
        mask = s.valid_mask(fb, fr)
        expected = {f[0]} if i == 0 else {f[0], f[1]}
        assert {k for k, v in zip(fb.keys, mask) if v} == expected
        s.observe(fb, fr, fb.external_to_index(f[0]), enforce=True)
        assert s.valid_mask(fb, fr)[fb.external_to_index(f[0])]
    assert not s.valid_mask(eb, roles(3)[0]).any()
    other = selection_role("BooleanFeature", "target_bodies[0]", "BODY")
    assert s.valid_mask(Bank([Key("BODY", "body_000002", 0)]), other).all()


def test_known_incidence_never_widened_for_gt():
    e = Key("EDGE", "body_000001", 0)
    f0 = Key("FACE", "body_000001", 0)
    f1 = Key("FACE", "body_000001", 1)
    er, fr = roles(0)
    b = SimpleNamespace(
        edge_keys=[e], face_keys=[f0, f1], face_adjacency=[(0,)], loose_edge_keys=[]
    )
    with pytest.raises(ValueError):
        teacher_masks(
            [
                dict(selection_role=er, target_index=0),
                dict(selection_role=fr, target_index=1),
            ],
            [Bank([e]), Bank([f0, f1])],
            no_repeat=True,
            breps=b,
            topology=True,
        )


def test_paired_edge_owner_is_prefix_scoped_not_active_only():
    # First choice can use either current or historical body. Later units
    # share that first owner, while a separate action starts unconstrained.
    e = [
        Key("EDGE", "body_000001", 0),
        Key("EDGE", "body_000002", 0),
        Key("EDGE", "body_000001", 1),
    ]
    b = Bank(e)
    s = SelectionState(topology={})
    assert s.valid_mask(b, roles(0)[0]).all()
    s.observe(b, roles(0)[0], 0, enforce=True)
    assert s.valid_mask(b, roles(1)[0]).tolist() == [False, False, True]
    other = selection_role(
        "ChamferFeature", "input_entities.edge_sides[0].edge", "EDGE", action_id=1
    )
    assert s.valid_mask(b, other).all()


def test_plain_fillet_chamfer_seed_list_owner_scope_keeps_historical_first():
    b = Bank(
        [
            Key("EDGE", "body_000001", 0),
            Key("EDGE", "body_000002", 0),
            Key("EDGE", "body_000001", 1),
        ]
    )
    for operation in ["FilletFeature", "ChamferFeature"]:
        s = SelectionState(topology={})
        r0 = selection_role(operation, "input_entities.edges[0]", "EDGE")
        r1 = selection_role(operation, "input_entities.edges[1]", "EDGE")
        assert s.valid_mask(b, r0).all()
        s.observe(b, r0, 0, enforce=True)
        assert s.valid_mask(b, r1).tolist() == [False, False, True]
