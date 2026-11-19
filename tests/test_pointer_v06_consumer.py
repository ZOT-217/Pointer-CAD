"""Focused B4 checks against canonical B3 pointer/0.3 supervision.

The compressed fixture contains only the B3 supervision for archived sample
03000 (17 actions, 61 pointers); it contains no Native pack or image assets.
The optional Native check reads the separately prepared small real selection.
"""

from __future__ import annotations

from copy import deepcopy
from functools import partial
import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from models.crs_pointercad import (
    CRSExpandedPointerCAD,
    Stage2QwenCollator,
    training_action_loss,
)
from models.crs_pointercad.native_v05 import V06_POINTER_MARKERS, validate_v06_targets
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from models.crs_pointercad.sequence import frozen_grammar_vocabulary
from models.crs_pointercad import training_v05
from models.crs_pointercad.training_v05 import (
    action_inputs_v05,
    training_action_loss_v06,
)
from scripts.pointer_v05_ddp import ActionLossModule


FIXTURE = Path(__file__).with_name("fixtures") / "pointer_v06_b3_17_action.json.gz"
SMOKE_SELECTION = Path(
    os.environ.get(
        "POINTER_V06_SMOKE_SELECTION",
        "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/data-smoke/selection.json",
    )
)
POINTER_IDENTITY_SHA256 = (
    "4f80a2b32f046188a6919ed2ba316fd100fa1d97b1999c910d5237ebc5f779bf"
)


class SplitTokenizer:
    """Split every marker into subtokens so offset tests cannot pass by chance."""

    def apply_chat_template(self, messages, **kwargs):
        return "fixed image/text conditioning"

    def __call__(self, value, **kwargs):
        return {"input_ids": [10 + ord(character) % 120 for character in value]}


def fixture_supervision():
    record = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    return {
        **record,
        "conditioning": {
            "text": "Construct the CAD model.",
            "source": "expanded9k_fixed_constant",
        },
    }


def collate(record):
    return Stage2QwenCollator(
        SplitTokenizer(),
        grammar_vocabulary=frozen_grammar_vocabulary([record]),
        stage2_conditioning="text_only",
    )(record)


def test_real_b3_fixture_has_causal_typed_sites_and_final_root():
    record = fixture_supervision()
    counts = validate_v06_targets(record)
    sequence = collate(record)
    assert len(record["grammar_vocabulary"]) == 121
    assert len(sequence.action_boundaries) == 17
    assert counts["pointer_targets"] == len(sequence.pointer_positions) == 61
    assert len(sequence.grammar_positions) == counts["grammar_targets"]
    assert (
        len(sequence.scalar_positions)
        == counts["parameter_targets"] + counts["geometry_scalar_targets"]
    )
    assert record["result_bodies"] == ["body_000030"]

    # This ordered (kind, bank index, external key) digest was measured from
    # the original archived v0.5 overlay and the B3 v0.6 output; both match.
    identity = [
        (item["kind"], item["target_index"], item["target_candidate"])
        for item in record["pointer_targets"]
    ]
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == POINTER_IDENTITY_SHA256
    grammar_by_atom = {
        item.command_position: item for item in sequence.grammar_positions
    }
    for pointer, feedback in zip(
        sequence.pointer_positions, sequence.feedback_positions
    ):
        source = record["pointer_targets"][pointer.source_index]
        span = sequence.token_spans[pointer.command_position]
        assert span.token == V06_POINTER_MARKERS[source["kind"]]
        assert (
            grammar_by_atom[pointer.command_position].model_position == span.start - 1
        )
        assert pointer.model_position == span.end - 1
        assert feedback == span.end
        assert (
            source["target_candidate"]
            == record["candidate_banks"][source["candidate_bank"]]["candidates"][
                source["target_index"]
            ]["key"]
        )

    roots = [
        (target, sequence.scalar_sources[index], sequence.scalar_targets[index])
        for index, target in enumerate(sequence.scalar_positions)
        if sequence.scalar_sources[index].get("role") == "ResultBodyOrdinal"
    ]
    assert len(roots) == 1
    target, source, value = roots[0]
    assert source["kind"] == "INTEGER" and source["unit"] == "integer" and value == 30
    assert target.action_index == 16
    assert sequence.token_spans[target.command_position - 1].token == "<iv>"
    assert (
        target.model_position == sequence.token_spans[target.command_position].start - 1
    )
    terminal = [
        target
        for target in sequence.grammar_positions
        if sequence.token_spans[target.command_position].token == "<em>"
    ]
    assert len(terminal) == 1 and terminal[0].action_index == 16
    ids, _, local = action_inputs_v05(sequence, 16)
    assert int(ids[0, local(terminal[0].model_position) + 1]) == int(
        sequence.input_ids[sequence.token_spans[terminal[0].command_position].start]
    )


def test_v06_rejects_kind_or_final_root_target_drift():
    record = fixture_supervision()
    wrong_kind = deepcopy(record)
    wrong_kind["pointer_targets"][0]["kind"] = "EDGE"
    with pytest.raises(ValueError):
        validate_v06_targets(wrong_kind)
    missing_root = deepcopy(record)
    missing_root["parameter_targets"] = [
        item
        for item in missing_root["parameter_targets"]
        if item.get("role") != "ResultBodyOrdinal"
    ]
    with pytest.raises(ValueError):
        validate_v06_targets(missing_root)


def test_real_native_actions_have_finite_v06_loss_and_trainable_gradients():
    if not SMOKE_SELECTION.is_file():
        pytest.skip("small certified v0.6 smoke selection is not installed")
    torch.manual_seed(20261021)
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    corpus = None
    try:
        selection = load_v06_selection(SMOKE_SELECTION)
        corpus = CertifiedPointerV06Corpus(selection, split="train")
        grammar = frozen_grammar_vocabulary(
            [next(iter(corpus.records.values())).supervision]
        )
        model = CRSExpandedPointerCAD(
            hidden_dim=16,
            grammar_vocab_size=121,
            numeric_profile="v05",
            vocab_size=256,
            use_native_brep=True,
            registry_context_mode="TYPE_POOLED",
            edge_owner_context=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        # The short record's final action owns PROFILE, BODY and a root ordinal.
        final_key = tuple(selection["records"][0]["identity"])
        # Another real record supplies repeated EDGE selection and Owner context.
        edge_key = tuple(selection["records"][1]["identity"])
        for key, action in ((final_key, 3), (edge_key, 2)):
            record = corpus.records[key].supervision
            sequence = collate(record)
            state, brep = corpus.state_for(key, action)
            optimizer.zero_grad(set_to_none=True)
            before = model.grammar_head.weight.detach().clone()
            loss, metrics, details = training_action_loss(
                model, sequence, record, action, state, brep, return_details=True
            )
            assert bool(torch.isfinite(loss))
            loss.backward()
            assert bool(torch.count_nonzero(model.grammar_head.weight.grad))
            assert any(
                parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
                for parameter in model.query_heads.parameters()
            )
            assert any(
                parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
                for parameter in model.brep.parameters()
            )
            if action == 3:
                assert metrics["final_root_stats"]["components"] == 1
                assert bool(torch.count_nonzero(model.numeric_heads.scalar.weight.grad))
                scalar_indices = [
                    index
                    for index, site in enumerate(sequence.scalar_positions)
                    if site.action_index == action
                ]
                targets = torch.tensor(
                    [sequence.scalar_targets[index] for index in scalar_indices]
                )
                root_mask = torch.tensor(
                    [
                        sequence.scalar_sources[index].get("role")
                        == "ResultBodyOrdinal"
                        for index in scalar_indices
                    ]
                )
                predictions = details["scalar"]
                expected = torch.where(
                    root_mask,
                    torch.nn.functional.smooth_l1_loss(
                        predictions, targets, beta=1.0, reduction="none"
                    ),
                    torch.nn.functional.mse_loss(
                        predictions, targets, reduction="none"
                    ),
                ).mean()
                torch.testing.assert_close(metrics["scalar"].detach().cpu(), expected)
            else:
                assert metrics["accounting"]["pointer"] == 4
                assert bool(
                    torch.count_nonzero(model.edge_owner_context.projection.weight.grad)
                )
            optimizer.step()
            assert not torch.equal(before, model.grammar_head.weight)
    finally:
        if corpus is not None:
            corpus.close()
        torch.set_num_threads(prior_threads)


def test_loss_only_training_preserves_loss_gradients_and_native_buffers(monkeypatch):
    """Exercise real certified targets while ruling out diagnostic GPU syncs."""
    if not SMOKE_SELECTION.is_file():
        pytest.skip("small certified v0.6 smoke selection is not installed")
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    corpus = None
    try:
        torch.manual_seed(20261025)
        selection = load_v06_selection(SMOKE_SELECTION)
        corpus = CertifiedPointerV06Corpus(selection, split="train")
        grammar = frozen_grammar_vocabulary(
            [next(iter(corpus.records.values())).supervision]
        )
        model = CRSExpandedPointerCAD(
            hidden_dim=16,
            grammar_vocab_size=121,
            numeric_profile="v05",
            vocab_size=256,
            use_native_brep=True,
            registry_context_mode="TYPE_POOLED",
            edge_owner_context=True,
        )
        wrapper = ActionLossModule(
            model, loss_fn=partial(training_action_loss_v06, collect_metrics=False)
        )
        initial = deepcopy(model.state_dict())
        seen = {"scalar": 0, "record": 0, "pointer": 0, "final_root": 0}
        for row, action in ((0, 0), (0, 3), (1, 2)):
            key = tuple(selection["records"][row]["identity"])
            record = corpus.records[key].supervision
            sequence = collate(record)
            state, brep = corpus.state_for(key, action)
            model.load_state_dict(initial)
            model.zero_grad(set_to_none=True)
            rng = torch.get_rng_state()
            full, metrics = training_action_loss_v06(
                model, sequence, record, action, state, brep
            )
            full.backward()
            gradients = {
                name: p.grad.clone() if p.grad is not None else None
                for name, p in model.named_parameters()
            }
            buffers = {name: b.clone() for name, b in model.named_buffers()}
            seen["scalar"] += metrics["scalar_stats"]["components"]
            seen["record"] += metrics["accounting"]["record_components"]
            seen["pointer"] += metrics["accounting"]["pointer"]
            seen["final_root"] += metrics["final_root_stats"]["components"]
            model.load_state_dict(initial)
            model.zero_grad(set_to_none=True)
            torch.set_rng_state(rng)

            def unexpected_diagnostic(*args, **kwargs):
                raise AssertionError("loss-only training computed unused diagnostics")

            with monkeypatch.context() as patch:
                patch.setattr(
                    training_v05, "pointer_ranking_stats", unexpected_diagnostic
                )
                patch.setattr(training_v05, "_regression_stats", unexpected_diagnostic)
                fast = wrapper(sequence, record, action, state, brep)
                fast.backward()
            torch.testing.assert_close(fast, full, rtol=0, atol=0)
            for name, parameter in model.named_parameters():
                expected = gradients[name]
                if expected is None:
                    assert parameter.grad is None, name
                else:
                    torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)
            for name, buffer in model.named_buffers():
                torch.testing.assert_close(buffer, buffers[name], rtol=0, atol=0)
        assert all(seen.values()), seen
    finally:
        if corpus is not None:
            corpus.close()
        torch.set_num_threads(prior_threads)
