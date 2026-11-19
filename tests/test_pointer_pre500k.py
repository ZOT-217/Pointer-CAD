import pytest
import torch
from models.crs_pointercad.selection import remaining_set_loss, configure_pointer
from tests.test_pointer_selection import tiny, specs
from models.crs_pointercad.contracts import ExecutionState


@pytest.mark.parametrize("n", [4, 10476, 20445])
def test_softmax_probability_mass_and_extreme_shift(n):
    x = torch.linspace(-4, 4, n, requires_grad=True)
    pos = torch.arange(n) < 3
    valid = torch.arange(n) != 0
    pos = pos & valid
    loss, _ = remaining_set_loss([x], [pos], [valid], [True], objective="softmax")
    expected = -torch.log(torch.softmax(x[valid], 0)[pos[valid]].sum())
    torch.testing.assert_close(loss, expected)
    shifted, _ = remaining_set_loss(
        [x + 10000], [pos], [valid], [True], objective="softmax"
    )
    torch.testing.assert_close(loss, shifted, atol=0.002, rtol=0.001)
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad[0] == 0
    assert x.grad[pos].sum() < 0 and x.grad[valid & ~pos].sum() > 0


def test_softmax_all_positive_zero_and_single_ce():
    x = torch.tensor([1000.0, -1000.0, 2.0], requires_grad=True)
    valid = torch.ones(3, dtype=torch.bool)
    loss, _ = remaining_set_loss([x], [valid], [valid], [True], objective="softmax")
    loss.backward()
    assert loss == 0 and not x.grad.any()
    pos = torch.tensor([False, True, False])
    a, _ = remaining_set_loss([x], [pos], [valid], [False], objective="softmax")
    b, _ = remaining_set_loss([x], [pos], [valid], [False], objective="bce")
    assert a == b


def test_actual_training_softmax_and_random_rng_independence():
    model = tiny().train()
    configure_pointer(model, "P3", random_order=True, objective="softmax")
    model.pointer_order_generator = torch.Generator().manual_seed(9)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    out = model.forward_ragged(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        states=[ExecutionState()],
        pointer_specs=[specs()],
    )
    loss, _ = model.training_loss(
        out, grammar_targets=torch.zeros((1, 9), dtype=torch.long)
    )
    loss.backward()
    assert (
        torch.isfinite(loss)
        and model.query_heads.queries["PTR_EDGE"].weight.grad.abs().sum() > 0
    )


def test_eligibility_is_role_local_and_prefix_causal():
    from types import SimpleNamespace
    from models.crs_pointercad.eligibility import operation_local_mask
    from models.crs_pointercad.brep_bridge import FrozenCandidateKey
    from models.crs_pointercad.candidates import CandidateBank
    from models.crs_pointercad.contracts import CandidateEntry, PointerType
    from models.crs_pointercad.selection import selection_role, SelectionState

    b = CandidateBank.build(
        PointerType.EDGE,
        [
            CandidateEntry(FrozenCandidateKey("EDGE", o, i), {}, None, {})
            for i, o in enumerate(["a", "a", "b", "old"])
        ],
    )
    state = SimpleNamespace(
        body_version_registry=SimpleNamespace(
            get=lambda o: SimpleNamespace(active=o != "old")
        )
    )
    role = selection_role("Fillet", "edges[0]", "EDGE")
    sel = SelectionState()
    assert operation_local_mask(
        b, role, state, sel, mode="active_counterfactual"
    ).tolist() == [1, 1, 1, 0]
    assert operation_local_mask(b, role, state, sel, mode="owner").all()
    sel.observe(b, role, 0)
    assert operation_local_mask(b, role, state, sel, mode="owner").tolist() == [
        1,
        1,
        0,
        0,
    ]
    other = selection_role("Sweep", "path[0]", "EDGE")
    assert operation_local_mask(b, other, state, sel, mode="owner").all()


def test_owner_filter_keeps_legal_historical_owner():
    from types import SimpleNamespace
    from models.crs_pointercad.eligibility import operation_local_mask
    from models.crs_pointercad.brep_bridge import FrozenCandidateKey
    from models.crs_pointercad.candidates import CandidateBank
    from models.crs_pointercad.contracts import CandidateEntry, PointerType
    from models.crs_pointercad.selection import selection_role, SelectionState

    bank = CandidateBank.build(
        PointerType.EDGE,
        [
            CandidateEntry(FrozenCandidateKey("EDGE", o, i), {}, None, {})
            for i, o in enumerate(["old", "old", "active"])
        ],
    )
    state = SimpleNamespace(
        body_version_registry=SimpleNamespace(
            get=lambda o: SimpleNamespace(active=o == "active")
        )
    )
    role = selection_role("Chamfer", "input_entities.edges[0]", "EDGE")
    prefix = SelectionState()
    prefix.observe(bank, role, 0)
    assert operation_local_mask(bank, role, state, prefix, mode="owner").tolist() == [
        True,
        True,
        False,
    ]
    assert operation_local_mask(
        bank, role, state, prefix, mode="active_counterfactual"
    ).tolist() == [False, False, True]


def test_softmax_masked_negative_infinity_has_zero_gradient():
    raw = torch.tensor([4.0, 1.0, 2.0, -3.0], requires_grad=True)
    valid = torch.tensor([False, True, True, True])
    pos = torch.tensor([False, True, True, False])
    loss, _ = remaining_set_loss(
        [raw.masked_fill(~valid, -torch.inf)],
        [pos],
        [valid],
        [True],
        objective="softmax",
    )
    loss.backward()
    assert torch.isfinite(raw.grad).all() and raw.grad[0] == 0
