"""Mocked neural decisions through the real Python 3.11 CAD execution loop."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.crs_pointercad import CRSExpandedPointerCAD
from models.crs_pointercad.brep_bridge import FrozenCandidateKey, load_prepared_state
from models.crs_pointercad.contracts import PointerType
from models.crs_pointercad.inference_v06 import (
    CadWorkerClient,
    GenerationFailure,
    ModelPredictorV06,
    continue_from_state,
    image_to_cad,
)
from models.crs_pointercad.native_v06 import (
    CertifiedPointerV06Corpus,
    load_v06_selection,
)
from scripts.train_pointer_v05_scaleup import uvnet_bn_batch_stats


ROOT = Path(__file__).resolve().parents[1]
B3 = Path(
    os.environ.get(
        "POINTER_V06_B3_SOURCE",
        "/mnt/afs/L202500475/outputs/data/legacy/worktree-artifacts/cadquery2crs-b3-v06-crs-byte-identity-20261021",
    )
)
CAD_PYTHON = Path(
    os.environ.get(
        "POINTER_V06_CAD_PYTHON", "/root/miniconda/envs/cadquery2crs/bin/python"
    )
)
CRS = Path(
    os.environ.get(
        "POINTER_V06_ARCHIVED_CRS",
        "/mnt/aoss/cad-e2e-sample-smoke-20261017/dataset/train/"
        "ADSKAILab-Zero-To-CAD-100k__acacc66f794b478f__arrow-row__train__03000__"
        "e86febc6-b98b-9354-b445-084b62c011b5/variants/000-v000/representations/crs.json",
    )
)
FIXTURE = ROOT / "tests/fixtures/pointer_v06_b3_17_action.json.gz"
SMOKE_SELECTION = Path(
    os.environ.get(
        "POINTER_V06_SMOKE_SELECTION",
        "/mnt/afs/L202500475/experiment/pointer-v06-b4-train2k-20261021/data-smoke/selection.json",
    )
)
FRAME3 = [0.25, -0.5, 0.75, 1, 0, 0, 0, 1, 0, 0, 0, 1]


class ScriptedPredictor:
    """A model-output fixture; it never consults a future CAD state."""

    def __init__(self, streams, pointer_targets):
        self.streams = streams
        self.pointer_targets = pointer_targets
        self.current = None
        self.offset = 0
        self.pointer_offset = 0
        self.decisions = []

    def prepare(self, images):
        assert len(images) == 8

    def start_action(self, _snapshot, summary):
        index = summary["action_index"]
        self.current = self.streams[index]
        self.offset = 0
        self.pointer_offset = 0

    def _take(self):
        result = self.current[self.offset]
        self.offset += 1
        return result

    def grammar_atom(self, choices):
        atom = self._take()
        assert atom in choices, (atom, choices, self.offset)
        self.decisions.append(("grammar", atom))
        return atom

    def deterministic_atom(self, atom):
        assert self._take() == atom
        self.decisions.append(("deterministic", atom))

    def numeric_atom(self, kind):
        atom = self._take()
        float(atom)
        self.decisions.append((kind, atom))
        return atom

    def text_atom(self):
        atom = self._take()
        assert isinstance(json.loads(atom), str)
        return atom

    def pointer(self, kind, role):
        action_index = next(
            index for index, stream in self.streams.items() if stream is self.current
        )
        target = self.pointer_targets[action_index][self.pointer_offset]
        self.pointer_offset += 1
        assert target["kind"] == kind
        self.decisions.append(("pointer", kind, role, target["target_candidate"]))
        return {"index": target["target_index"], "key": target["target_candidate"]}

    def forced_atoms(self, atoms):
        for atom in atoms:
            assert self._take() == atom
        self.decisions.append(("inline_geometry", len(atoms)))


def _fixture(root_ordinal="1"):
    supervision = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    tokens = supervision["command"]["tokens"]
    boundaries = supervision["command"]["action_boundaries"]
    first = tuple(tokens[boundaries[0]["start"] : boundaries[0]["end"]])
    second = tuple(tokens[boundaries[1]["start"] : boundaries[1]["end"]])
    assert first[-1] == second[-1] == "<es>"
    second = (
        *second[:-1],
        "<result_bodies>",
        "<iv>",
        root_ordinal,
        "<results_end>",
        "<es>",
        "<em>",
    )
    pointers = {
        index: [
            row
            for row in supervision["pointer_targets"]
            if row["action_index"] == index
        ]
        for index in (0, 1)
    }
    return {0: first, 1: second}, pointers


@pytest.mark.skipif(
    not CRS.is_file() or not CAD_PYTHON.is_file(),
    reason="small archived CAD fixture unavailable",
)
def test_image_to_cad_and_continuation_share_scripted_decoder_and_execute_real_cad(
    tmp_path,
):
    streams, pointers = _fixture()
    images = ["mock-image"] * 8
    full = image_to_cad(
        images,
        tmp_path / "from-images",
        predictor=ScriptedPredictor(streams, pointers),
        cad_python=CAD_PYTHON,
        b3_source=B3,
        max_actions=3,
        grammar_runtime="cached",
    )
    assert full.success, full.failure
    assert full.last_committed_state["action_index"] == 2
    assert full.result_bodies == ("body_000001",)
    assert Path(full.step_path).is_file() and Path(full.step_path).stat().st_size > 0
    generated = json.loads(Path(full.crs_path).read_text())
    assert [item["type"] for item in generated["sequence"]] == [
        "Sketch",
        "RevolveFeature",
    ]
    assert generated["result_bodies"] == [{"body": "body_000001"}]
    assert len(full.actions[1]["pointers"]) == 2
    assert full.actions[1]["pointers"][0]["role"] == "profiles[0]"

    continuation = continue_from_state(
        images,
        CRS,
        tmp_path / "continue",
        prefix_actions=1,
        predictor=ScriptedPredictor({1: streams[1]}, {1: pointers[1]}),
        cad_python=CAD_PYTHON,
        b3_source=B3,
        max_actions=2,
        grammar_runtime="cached",
    )
    assert continuation.success, continuation.failure
    assert continuation.last_committed_state["action_index"] == 2
    assert continuation.result_bodies == full.result_bodies
    resumed = json.loads(Path(continuation.crs_path).read_text())
    assert [item["type"] for item in resumed["sequence"]] == [
        "Sketch",
        "RevolveFeature",
    ]
    assert Path(continuation.step_path).is_file()


@pytest.mark.skipif(
    not CRS.is_file() or not CAD_PYTHON.is_file(),
    reason="small archived CAD fixture unavailable",
)
def test_invalid_predicted_final_root_returns_last_committed_sketch(tmp_path):
    streams, pointers = _fixture(root_ordinal="999")
    result = image_to_cad(
        ["mock-image"] * 8,
        tmp_path,
        predictor=ScriptedPredictor(streams, pointers),
        cad_python=CAD_PYTHON,
        b3_source=B3,
        max_actions=3,
    )
    assert not result.success
    assert result.failure["code"] == "invalid_result_root"
    assert result.last_committed_state["action_index"] == 1
    assert result.step_path is None  # sketch-only partial state
    partial = json.loads(Path(result.crs_path).read_text())
    assert [item["type"] for item in partial["sequence"]] == ["Sketch"]


def test_record_routing_matches_current_structured_head_sites():
    choose = ModelPredictorV06._record_for
    assert choose("<frame>", ("<frame>",), ("<ss>",)) == "FRAME3"
    assert choose("<pt>", ("<pt>",), ("<ss>", "XZ", "<frame>")) is None
    assert choose("<pt>", ("<pt>", "<line>", "<surf>"), ("<ss>", "<sref>")) == "POINT3"
    assert choose("<line>", ("<line>",), ("<st>", "RotateTransform")) == "AXIS3"
    assert choose("<dir>", ("NONE", "<dir>"), ("<ss>", "<sref>")) == "DIRECTION3"
    assert choose("<plane>", ("<plane>",), ("<ssplit>",)) == "PLANE3"


class _TinyTokenizer:
    def __init__(self):
        self.tokens = {
            "<edge_ptr>": (10, 11, 12),
            "<face_ptr>": (13, 14, 15),
            "<frame>": (16, 17),
        }
        self.next_id = 40

    def __call__(self, atom, *, add_special_tokens=False):
        assert not add_special_tokens
        if atom not in self.tokens:
            self.tokens[atom] = (self.next_id,)
            self.next_id += 1
        return {"input_ids": self.tokens[atom]}


class _TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(128, 4)
        nn.init.zeros_(self.embedding.weight)

    def get_input_embeddings(self):
        return self.embedding


class _TinyModel(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.base_model = _TinyBase()
        self.grammar_head = nn.Linear(4, len(labels))
        self.numeric_heads = nn.Module()
        self.numeric_heads.scalar = nn.Linear(4, 1)
        self.numeric_heads.records = nn.ModuleDict({"FRAME3": nn.Linear(4, 12)})
        self.numeric_profile = "v05"
        self.native_bf16_autocast = False
        self.feedback = object()
        self.query_heads = SimpleNamespace(score=self.score)
        self.seen_embeddings = None
        self.seen_positions = None
        with torch.no_grad():
            self.grammar_head.weight.zero_()
            self.grammar_head.bias.zero_()
            self.grammar_head.bias[labels.index("<edge_ptr>")] = 2
            self.numeric_heads.scalar.weight.zero_()
            self.numeric_heads.scalar.bias.fill_(42)
            self.numeric_heads.records["FRAME3"].weight.zero_()
            self.numeric_heads.records["FRAME3"].bias.copy_(torch.tensor(FRAME3))

    def _vlm_position_ids(self, ids, _mask, _grid):
        return torch.arange(ids.shape[1]).unsqueeze(0)

    def _backbone_forward(self, embeddings, _mask, positions):
        self.seen_embeddings = embeddings.detach().clone()
        self.seen_positions = positions.detach().clone()
        return SimpleNamespace(last_hidden_state=embeddings)

    def candidate_view(self, _state, pointer_type, *, native_maps):
        assert pointer_type is PointerType.EDGE and native_maps is None
        return self

    def __len__(self):
        return 2

    def index_to_external(self, index):
        return FrozenCandidateKey("EDGE", "body_000001", index + 3)

    def score(self, _hidden, bank, pointer_type):
        assert bank is self and pointer_type is PointerType.EDGE
        return torch.tensor([0.1, 0.9])

    def feedback_for(self, pointer_type, bank, index):
        assert pointer_type is PointerType.EDGE and bank is self and index == 1
        return torch.full((4,), 3.0)


def _tiny_predictor():
    labels = json.loads(gzip.decompress(FIXTURE.read_bytes()))["grammar_vocabulary"]
    model = _TinyModel(labels)
    processor = SimpleNamespace(
        tokenizer=_TinyTokenizer(),
        image_processor=object(),
        apply_chat_template=lambda *args, **kwargs: "unused",
    )
    predictor = ModelPredictorV06(model, processor, labels, max_qwen_tokens=128)
    predictor.prefix_ids = [1, 2]
    predictor.prefix_embeddings = torch.zeros((1, 2, 4))
    predictor.image_grid = None
    predictor.state = object()
    predictor.native_maps = None
    predictor.banks = {}
    return predictor, model


@pytest.mark.parametrize("decoder_numerics", ("checkpoint", "fp32-eager"))
def test_action_local_cache_matches_qwen_mrope_heads_and_pointer_feedback(
    decoder_numerics,
):
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    from models.crs_pointercad.inference_v06 import InferenceTelemetry
    from scripts.check_pointer_v06_cache import (
        CacheInputAudit,
        configure_decoder_numerics,
    )

    torch.manual_seed(23)
    reference, model = _tiny_predictor()
    config = Qwen2_5_VLConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_scaling={"type": "default", "mrope_section": [2, 1, 1]},
        attention_dropout=0.0,
    )
    model.base_model = Qwen2_5_VLModel(config).eval()
    configure_decoder_numerics(
        SimpleNamespace(base_model=SimpleNamespace(model=model.base_model)),
        decoder_numerics,
    )
    model.grammar_head = nn.Linear(32, len(reference.grammar))
    model.numeric_heads.scalar = nn.Linear(32, 1)
    model.numeric_heads.records["FRAME3"] = nn.Linear(32, 12)
    model.feedback_for = lambda *_args: torch.arange(32).float() / 32
    model.query_heads.score = lambda hidden, _bank, _kind: torch.stack(
        (hidden[0] - 100, hidden[0] + 100)
    )

    def positions(ids, _mask, _grid):
        # Nontrivial three-axis visual prefix, followed by ordinary text MRoPE.
        result = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1).clone()
        result[:, :, :2] = torch.tensor([[[0, 1]], [[0, 3]], [[0, 2]]])
        result[:, :, 2:] += 2
        return result

    def forward(embeddings, mask, pos, **kwargs):
        if "cache_position" in kwargs:
            offsets = kwargs["cache_position"]
            assert offsets.tolist() == list(
                range(mask.shape[1] - embeddings.shape[1], mask.shape[1])
            )
            full_positions = positions(torch.zeros_like(mask), mask, None)
            assert torch.equal(pos, full_positions[..., offsets])
        return model.base_model(
            inputs_embeds=embeddings, attention_mask=mask, position_ids=pos, **kwargs
        )

    model._vlm_position_ids = positions
    model._backbone_forward = forward
    cached, _ = _tiny_predictor()
    cached.model = model
    cached.use_cache = True
    for predictor in (reference, cached):
        predictor.prefix_embeddings = model.base_model.get_input_embeddings()(
            torch.tensor([[1, 2]])
        )
        predictor.telemetry = InferenceTelemetry(torch.device("cpu"))
    audit = CacheInputAudit()

    def compare():
        actual = audit.hidden(cached, atol=2e-6, rtol=2e-5)
        expected = audit.hidden(reference, atol=2e-6, rtol=2e-5)
        contract = audit.compare(reference, cached)
        assert all(contract.values()), contract
        extension = audit.extensions.get("uncached")
        if extension is not None:
            assert extension["previous_inputs_unchanged"]
            assert extension["previous_terminal_hidden"]["allclose"]
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(
            model.grammar_head(actual),
            model.grammar_head(expected),
            atol=2e-6,
            rtol=2e-5,
        )
        torch.testing.assert_close(
            model.numeric_heads.scalar(actual),
            model.numeric_heads.scalar(expected),
            atol=2e-6,
            rtol=2e-5,
        )
        torch.testing.assert_close(
            model.numeric_heads.records["FRAME3"](actual),
            model.numeric_heads.records["FRAME3"](expected),
            atol=2e-6,
            rtol=2e-5,
        )

    compare()  # Native/visual prefix prefill.
    for predictor in (reference, cached):
        predictor._append_atom(
            "<edge_ptr>"
        )  # Three subtokens, all without its feedback.
    compare()
    before = cached._hidden().clone()
    for predictor in (reference, cached):
        assert predictor.pointer("EDGE", "input_entities.edges[0]")["index"] == 1
    compare()  # Feedback scheduled, but it must not alter the marker's hidden state.
    torch.testing.assert_close(cached._hidden(), before)
    left = model.query_heads.score(cached._hidden(), cached, PointerType.EDGE)
    right = model.query_heads.score(reference._hidden(), reference, PointerType.EDGE)
    torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
    for predictor in (reference, cached):
        predictor._append_atom("0.125")  # Numeric autoregressive text is retained.
    compare()
    for predictor in (reference, cached):
        predictor._append_ids([60, 61])  # TEXT subtoken context is retained.
    compare()
    assert cached.telemetry.qwen_forward_input_tokens == 8
    assert reference.telemetry.qwen_forward_input_tokens > 8
    assert cached.telemetry.qwen_hidden_reuse_count > 0
    cached._reset_cache()  # The next action must prefill Native conditioning again.
    assert cached._past_key_values is None and cached._cache_length == 0
    compare()
    assert cached.telemetry.qwen_forward_input_tokens == 16
    # A second predicted pointer feedback accumulates only on later tokens.
    for predictor in (reference, cached):
        predictor._append_atom("<edge_ptr>")
        audit.hidden(
            predictor, atol=2e-6, rtol=2e-5
        )  # Capture the marker forward before pointer reuse.
        predictor.pointer("EDGE", "input_entities.edges[1]")
        predictor._append_atom("0.5")
    compare()


def test_sketch_diagnostics_capture_legal_exit_rank_without_extra_forward():
    predictor, model = _tiny_predictor()
    predictor.diagnose_sketch = True
    predictor.action_atoms = ["<ss>", "<sx>", "<line>"]
    choices = ("<es>", "<sl>", "<sx>")
    with torch.no_grad():
        model.grammar_head.bias[predictor.grammar["<sx>"]] = 5
        model.grammar_head.bias[predictor.grammar["<es>"]] = 3
    assert predictor.grammar_atom(choices) == "<sx>"
    diagnostic = predictor.decisions[-1]["sketch_diagnostic"]
    assert [row["atom"] for row in diagnostic["legal_logits"]] == [
        "<sx>",
        "<es>",
        "<sl>",
    ]
    assert diagnostic["continue_minus_best_exit_logit"] == 2
    assert diagnostic["lines_so_far"] == 1


def test_typed_pointer_uses_generated_marker_and_feedback_after_its_last_subtoken():
    predictor, model = _tiny_predictor()
    assert predictor.grammar_atom(("<face_ptr>", "<edge_ptr>")) == "<edge_ptr>"
    assert predictor.pointer("EDGE", "input_entities.edges[0]") == {
        "index": 1,
        "key": {"kind": "EDGE", "owner": "body_000001", "local_index": 4},
    }
    assert (
        predictor.feedback_events[0][0] == 5
    )  # two prefix tokens plus three marker subtokens
    torch.testing.assert_close(model.seen_embeddings, torch.zeros((1, 5, 4)))
    predictor.deterministic_atom("<es>")
    predictor._hidden()
    torch.testing.assert_close(model.seen_embeddings[:, :5], torch.zeros((1, 5, 4)))
    torch.testing.assert_close(model.seen_embeddings[:, 5], torch.full((1, 4), 3.0))
    assert model.seen_positions.tolist() == [list(range(6))]


def test_record_values_feed_later_numeric_context_then_scalar_head():
    predictor, _ = _tiny_predictor()
    assert predictor.grammar_atom(("<frame>",)) == "<frame>"
    assert [predictor.numeric_atom("LENGTH") for _ in range(12)] == [
        repr(float(value)) for value in FRAME3
    ]
    assert predictor.record_values == []
    assert predictor.numeric_atom("SCALAR") == "42.0"


def test_numeric_override_writes_replacement_subtokens_into_context():
    predictor, model = _tiny_predictor()
    predictor.action_atoms = ["<ss>", "<sx>", "<line>", "<lv>"]
    replacement = "-0.04"
    original_encode = predictor.collator._encode_atom

    def encode(atom):
        if atom == "42.0":
            return [60, 61]
        if atom == replacement:
            return [62]
        return original_encode(atom)

    predictor.collator._encode_atom = encode
    with torch.no_grad():
        model.base_model.embedding.weight[60:62].fill_(5)
        model.base_model.embedding.weight[62].fill_(17)
    result = predictor.numeric_atom(
        "LENGTH",
        numeric_override=lambda position, kind, predicted: {
            "replacement": replacement,
            "slot_position": position,
            "slot_role": "start_point.x",
            "json_path": "$.profile_curves[0].start_point.x",
            "gt_value": replacement,
        },
    )
    assert result == replacement
    record = predictor.last_numeric_intervention
    assert record["model_value"] == "42.0"
    assert record["written_value"] == replacement
    assert record["model_subtoken_count"] == 2
    assert record["written_subtoken_count"] == 1
    assert (
        predictor.action_ids[-record["written_subtoken_count"] :]
        == record["written_context_subtoken_ids"]
    )
    assert predictor.action_atoms[-1] == replacement
    predictor._hidden()
    torch.testing.assert_close(model.seen_embeddings[0, -1], torch.full((4,), 17.0))


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("sig6", "0.0182346"),
        ("fixed3", "0.018"),
    ],
)
def test_short_scalar_feedback_is_written_to_context_and_worker_atom(mode, expected):
    predictor, model = _tiny_predictor()
    predictor.numeric_feedback_format = mode
    predictor.action_atoms = ["<ss>", "<sx>", "<line>", "<lv>"]
    with torch.no_grad():
        model.numeric_heads.scalar.bias.fill_(0.018234567)
    predictor.collator._encode_atom = lambda atom: list(range(40, 40 + len(atom)))
    raw_value = repr(float(model.numeric_heads.scalar.bias.item()))
    token_ids = torch.tensor(list(range(40, 40 + len(expected))), dtype=torch.long)
    expected_embeddings = torch.arange(
        token_ids.numel() * 4, dtype=torch.float32
    ).reshape(-1, 4)
    with torch.no_grad():
        model.base_model.embedding.weight[token_ids] = expected_embeddings

    written = predictor.numeric_atom("LENGTH")

    assert written == expected
    assert predictor.action_atoms[-1] == written
    feedback = predictor.decisions[-1]["numeric_feedback"]
    assert feedback["role"] == "sketch.local_curves[0].start_point.x"
    assert feedback["model_value"] == raw_value
    assert feedback["written_value"] == written
    assert feedback["applied"] is True
    assert feedback["written_subtoken_count"] == len(expected)
    assert predictor.action_ids == feedback["written_context_subtoken_ids"]
    assert predictor.action_ids == list(range(40, 40 + len(written)))
    predictor._hidden()
    torch.testing.assert_close(
        model.seen_embeddings[0, -len(token_ids) :], expected_embeddings
    )


def test_fixed_precision_zero_rounding_is_traced_and_non_line_values_stay_raw():
    predictor, model = _tiny_predictor()
    predictor.numeric_feedback_format = "fixed3"
    predictor.action_atoms = ["<ss>", "<sx>", "<line>", "<lv>"]
    with torch.no_grad():
        model.numeric_heads.scalar.bias.fill_(0.0004)
    assert predictor.numeric_atom("LENGTH") == "0.000"
    assert predictor.decisions[-1]["numeric_feedback"]["rounded_to_zero"] is True

    other, other_model = _tiny_predictor()
    other.numeric_feedback_format = "fixed3"
    other.action_atoms = ["<ss>", "<sx>", "<circle>", "<lv>"]
    with torch.no_grad():
        other_model.numeric_heads.scalar.bias.fill_(0.018234567)
    expected_raw = repr(float(other_model.numeric_heads.scalar.bias.item()))
    assert other.numeric_atom("LENGTH") == expected_raw
    assert other.decisions[-1]["numeric_feedback"]["applied"] is False


def test_raw_scalar_feedback_remains_the_default_serialization():
    predictor, model = _tiny_predictor()
    predictor.action_atoms = ["<ss>", "<sx>", "<line>", "<lv>"]
    with torch.no_grad():
        model.numeric_heads.scalar.bias.fill_(0.018234567)
    expected_raw = repr(float(model.numeric_heads.scalar.bias.item()))

    assert predictor.numeric_feedback_format == "raw"
    assert predictor.numeric_atom("LENGTH") == expected_raw
    assert "numeric_feedback" not in predictor.decisions[-1]


def test_default_numeric_text_and_qwen_spans_match_training_contract():
    from transformers import AutoProcessor
    from scripts.pointer_v05_scaleup_common import MODEL

    if not MODEL.is_dir():
        pytest.skip("local Qwen Processor unavailable")
    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True, use_fast=False
    )
    values = (0.0, 1.0, 0.03, -0.04, 0.002, 0.011999999999999999)
    predictor, _ = _tiny_predictor()
    predictor.collator.tokenizer = processor.tokenizer
    predictor.tokenizer = processor.tokenizer
    predictor.record_type = "FRAME3"
    predictor.record_values = list(values)

    for value in values:
        start = len(predictor._all_ids())
        expected = repr(float(value))
        expected_ids = predictor.collator._encode_atom(expected)
        assert predictor.numeric_atom("LENGTH") == expected
        assert predictor._all_ids()[start:] == expected_ids
        assert len(predictor._all_ids()) == start + len(expected_ids)
        assert predictor.decisions[-1]["record_type"] == "FRAME3"
    assert predictor.record_values == []

    scalar, model = _tiny_predictor()
    scalar.collator.tokenizer = processor.tokenizer
    scalar.tokenizer = processor.tokenizer
    with torch.no_grad():
        model.numeric_heads.scalar.bias.fill_(0.03)
    expected = repr(float(model.numeric_heads.scalar.bias.item()))
    assert scalar.numeric_atom("LENGTH") == expected
    assert scalar.action_ids == scalar.collator._encode_atom(expected)

    ordinal, ordinal_model = _tiny_predictor()
    ordinal.collator.tokenizer = processor.tokenizer
    ordinal.action_atoms = ["<result_bodies>"]
    with torch.no_grad():
        ordinal_model.numeric_heads.scalar.bias.fill_(-3.2)
    assert ordinal.numeric_atom("INTEGER") == "1"
    assert ordinal.action_ids == ordinal.collator._encode_atom("1")


def _predicted_frame(values):
    predictor, model = _tiny_predictor()
    with torch.no_grad():
        model.numeric_heads.records["FRAME3"].bias.copy_(torch.tensor(values))
    raw = model.numeric_heads.records["FRAME3"].bias.detach().tolist()
    predictor.grammar_atom(("<frame>",))
    serialized = [predictor.numeric_atom("SCALAR") for _ in range(12)]
    decoded = [float(atom) for atom in serialized]
    assert decoded[:3] == raw[:3]
    assert predictor.action_atoms == ["<frame>", *serialized]
    return raw, decoded


@pytest.mark.skipif(
    not CAD_PYTHON.is_file() or not B3.is_dir(),
    reason="actual CRS validator unavailable",
)
def test_predicted_frame3_projection_passes_actual_crs_validator():
    # The float32 45-degree axes fail CRS's 1e-8 unit-vector tolerance.
    cosine = 2**-0.5
    rotated = [0.123, -0.456, 0.789, cosine, cosine, 0, -cosine, cosine, 0, 0, 0, 1]
    raw, projected = _predicted_frame(rotated)
    _, aligned = _predicted_frame(FRAME3)
    _, right_handed = _predicted_frame([*FRAME3[:9], 0, 0, -1])
    result = subprocess.run(
        [
            str(CAD_PYTHON),
            "-c",
            """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from cadquery2crs.crs.errors import CRSValidationError
from cadquery2crs.crs.geometry.frame import validate_frame
raw, *projected = json.load(sys.stdin)
def frame(values):
    return {key: dict(zip("xyz", values[index:index + 3]))
            for index, key in zip(range(0, 12, 3), ("origin", "x_axis", "y_axis", "z_axis"))}
try:
    validate_frame(frame(raw), "$.raw")
except CRSValidationError:
    pass
else:
    raise AssertionError("raw float32 fixture must expose the original rounding failure")
for values in projected:
    validate_frame(frame(values), "$.projected")
""",
            str(B3),
        ],
        input=json.dumps([raw, projected, aligned, right_handed]),
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert aligned == FRAME3


@pytest.mark.parametrize(
    "axes,code",
    (
        ([0, 0, 0, 0, 1, 0, 0, 0, 1], "degenerate_frame"),
        ([1, 0, 0, 2, 0, 0, 0, 0, 1], "degenerate_frame"),
        ([1, 0, 0, 0, 1, 0, 0, 0, 0], "degenerate_frame"),
        ([1, 0, 0, 0, 1, 0, 1, 1, 0], "degenerate_frame"),
        ([float("nan"), 0, 0, 0, 1, 0, 0, 0, 1], "nonfinite_record"),
        ([1, 0, 0, 0, 1, 0, 0, 0, float("inf")], "nonfinite_record"),
    ),
)
def test_predicted_frame3_rejects_degenerate_or_nonfinite_axes(axes, code):
    with pytest.raises(GenerationFailure) as failure:
        _predicted_frame([*FRAME3[:3], *axes])
    assert failure.value.stage == "model" and failure.value.code == code


def _assert_native_inference_bn_policy(monkeypatch, state, brep):
    torch.manual_seed(20261022)
    labels = json.loads(gzip.decompress(FIXTURE.read_bytes()))["grammar_vocabulary"]
    model = CRSExpandedPointerCAD(
        hidden_dim=16,
        grammar_vocab_size=121,
        numeric_profile="v05",
        vocab_size=256,
        use_native_brep=True,
        registry_context_mode="TYPE_POOLED",
        edge_owner_context=True,
    )
    processor = SimpleNamespace(
        tokenizer=_TinyTokenizer(),
        image_processor=object(),
        apply_chat_template=lambda *args, **kwargs: "unused",
    )
    predictor = ModelPredictorV06(model, processor, labels)
    predictor.prefix_ids = [1, 2]
    predictor.image_grid = None
    predictor.visual_positions = ()
    predictor.context_position = 0
    predictor.visual_features = None
    monkeypatch.setattr(
        "models.crs_pointercad.inference_v06.load_prepared_state",
        lambda path: (state, brep),
    )
    before = {
        name: buffer.detach().clone() for name, buffer in model.brep.named_buffers()
    }
    with torch.no_grad(), uvnet_bn_batch_stats(model, True):
        expected = model._native_maps((state,), [brep])[0]
    native_maps = model._native_maps
    batch_norm = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
    uvnet_bn = {
        id(module) for module in model.brep.modules() if isinstance(module, batch_norm)
    }

    def checked_native_maps(*args, **kwargs):
        assert not torch.is_grad_enabled()
        assert all(
            module.training == (id(module) in uvnet_bn) for module in model.modules()
        )
        return native_maps(*args, **kwargs)

    monkeypatch.setattr(model, "_native_maps", checked_native_maps)
    for _ in range(2):
        predictor.start_action("saved-native-state", {})
        for actual_bank, expected_bank in zip(predictor.native_maps, expected):
            assert actual_bank.keys() == expected_bank.keys()
            for key, value in actual_bank.items():
                torch.testing.assert_close(value, expected_bank[key], rtol=0, atol=0)
        assert all(not module.training for module in model.modules())
        assert all(
            torch.equal(buffer, before[name])
            for name, buffer in model.brep.named_buffers()
        )


@pytest.mark.skipif(
    not SMOKE_SELECTION.is_file(), reason="small saved Native state unavailable"
)
def test_start_action_native_features_match_fixed_e1_bn_policy(monkeypatch):
    selection = load_v06_selection(SMOKE_SELECTION)
    corpus = CertifiedPointerV06Corpus(selection, split="train")
    try:
        key = tuple(selection["records"][0]["identity"])
        assert key[1] == "sample-20329"
        state, brep = corpus.state_for(key, 2)
        assert len(brep.face_keys) == 6
        _assert_native_inference_bn_policy(monkeypatch, state, brep)
    finally:
        corpus.close()


@pytest.mark.skipif(
    not CAD_PYTHON.is_file(), reason="Python 3.11 CAD environment unavailable"
)
def test_empty_cad_snapshot_is_loadable_by_the_model_process(monkeypatch):
    with CadWorkerClient(cad_python=CAD_PYTHON, b3_source=B3) as worker:
        initial = worker.request("init")
        state, brep = load_prepared_state(initial["snapshot"])
        assert state.action_index == 0
        assert not brep.face_keys and not brep.edge_keys
        assert brep.graph.num_nodes() == 0
        _assert_native_inference_bn_policy(monkeypatch, state, brep)
