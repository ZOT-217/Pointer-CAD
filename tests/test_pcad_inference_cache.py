"""Real hybrid cache parity through PCAD selected-candidate feedback."""

from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from torch import nn
from pcad_extended.inference.decoding import ActionDecoder
from pcad_extended.networks.model import PCADModel
from pcad_extended.representation.grammar import TOKEN_ID, VOCABULARY
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration


@pytest.fixture(autouse=True)
def cpu_hybrid_kernels(monkeypatch):
    # CUDA extensions installed in the image cannot execute on CPU. Exercise
    # HF's real CPU recurrence/convolution, without changing production kernels.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "FusedRMSNormGated",
    ):
        monkeypatch.setattr(qwen, name, None)


def tiny_backbone():
    torch.manual_seed(17)
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000,
                partial_rotary_factor=1.0,
                mrope_section=[3, 3, 2],
            ),
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=64,
        ),
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )
    config._attn_implementation = "eager"
    return Qwen3_5ForConditionalGeneration(config).eval()


def setup_model():
    base = tiny_backbone()
    model = PCADModel(base).eval()
    keys = [dict(kind="BODY", owner=f"body_{i}", local_index=0) for i in range(2)]

    class Geometry(nn.Module):
        def forward(self, *args, **kwargs):
            return {
                ("BODY", k["owner"], 0): torch.eye(128)[i] for i, k in enumerate(keys)
            }

    model.geometry = Geometry()
    # Four actual image accounting tokens with official multimodal positions;
    # frozen visual output is supplied, followed by point/context-like slots.
    ids = torch.tensor([[2, 122, 120, 120, 120, 120, 123, 5, 6, 7]])
    inputs = dict(
        input_ids=ids,
        image_grid_thw=torch.tensor([[1, 4, 4]]),
        visual_features=torch.randn(4, 64),
    )
    return model, inputs, dict(candidate_banks={"BODY": keys})


def test_real_hybrid_cached_logits_pointers_and_feedback_equal_full_forward():
    torch.set_num_threads(2)
    model, inputs, snapshot = setup_model()
    # Repeated pointers deliberately retained; no no-repeat mask is introduced.
    plan = [
        "<st>",
        "<pbody>",
        "<pbody>",
        "<end>",
        "<move>",
        "BIN_512",
        "BIN_512",
        "BIN_512",
        "<es>",
    ]
    original_head = model.value_head
    original_score = model.score
    traces = []
    for cached in (False, True):
        values = []
        scores = []
        calls = []
        iterator = iter(plan)

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1))

            def forward(self, h):
                values.append(original_head(h).detach())
                out = torch.full((len(VOCABULARY),), -100.0)
                out[TOKEN_ID[next(iterator)]] = 100.0
                return out

        def score(h, bank, **kw):
            result = original_score(h, bank, **kw)
            scores.append(result.detach())
            return result

        model.value_head = Head()
        from pcad_extended.networks.qwen35 import language_forward

        def forward(*args, **kwargs):
            calls.append(args[1].shape[1])
            return language_forward(*args, **kwargs)

        with (
            patch.object(model, "score", side_effect=score),
            patch(
                "pcad_extended.networks.qwen35.language_forward",
                side_effect=forward,
            ),
        ):
            ids, lane, _ = model.generate(
                inputs, snapshot, ".", use_cache=cached, max_tokens=len(plan)
            )
        traces.append((ids, lane, values, scores, calls))
    a, b = traces
    assert a[:2] == b[:2]
    assert b[4] == [inputs["input_ids"].shape[1] + 1] + [1] * (len(plan) - 1)
    for full, cached in zip(a[2] + a[3], b[2] + b[3]):
        torch.testing.assert_close(full, cached, atol=3e-5, rtol=3e-5)


def test_cache_resets_per_action_and_preserves_fp32_recurrent_state():
    model, inputs, snapshot = setup_model()
    with torch.no_grad():
        prefix = model.prefix(inputs, {})
        a = ActionDecoder(model.backbone, inputs, prefix, 5, 32)
        a.step(model.start_embedding)
        a.step(model.value_embedding.weight[0])
        b = ActionDecoder(model.backbone, inputs, prefix, 5, 32)
        assert b.cache is None
        b.step(model.start_embedding)
    assert a.cache is not b.cache
    assert b.cache.get_seq_length() == prefix.shape[1] + 1
    states = [getattr(layer, "recurrent_states", None) for layer in b.cache.layers]
    assert any(x is not None for x in states)
    assert all(x.dtype == torch.float32 for x in states if x is not None)


def test_context_guard_and_no_silent_cache_fallback():
    model, inputs, _ = setup_model()
    prefix = model.prefix(inputs, {})
    with pytest.raises(ValueError, match="context_limit"):
        ActionDecoder(model.backbone, inputs, prefix, 5, prefix.shape[1])
    decoder = ActionDecoder(model.backbone, inputs, prefix, 100, prefix.shape[1] + 3)
    assert decoder.limit == 3
    with patch(
        "pcad_extended.networks.qwen35.language_forward",
        return_value=SimpleNamespace(last_hidden_state=prefix),
    ):
        with pytest.raises(RuntimeError, match="kv_cache_missing"):
            decoder.step(model.start_embedding)
