"""Small real hybrid models test state transitions, not pretrained quality."""

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from models.crs_pointercad import CRSExpandedPointerCAD
from models.crs_pointercad.backbone_qwen35 import inject_lora, position_ids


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


def tiny_model():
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
    base = Qwen3_5ForConditionalGeneration(config)
    return CRSExpandedPointerCAD(base_model=base, use_native_brep=False).eval()


def test_hybrid_cache_single_and_chunked_decode():
    model = tiny_model()
    ids = torch.tensor([[2, 122, 120, 120, 120, 120, 123, 5, 6, 7, 8, 9, 10]])
    mask = torch.ones_like(ids)
    positions = model._vlm_position_ids(ids, mask, torch.tensor([[1, 4, 4]]))
    embeddings = model.base_model.get_input_embeddings()(ids)
    # A candidate feedback embedding enters only the future suffix.
    embeddings = embeddings.clone()
    embeddings[:, 9:] += torch.randn(64) * 0.1
    with torch.no_grad():
        expected = model._backbone_forward(
            embeddings, mask, positions
        ).last_hidden_state
        past = None
        outputs = []
        start = 0
        for end in (8, 9, 12, 13):
            out = model._backbone_forward(
                embeddings[:, start:end],
                mask[:, :end],
                positions[..., start:end],
                use_cache=True,
                past_key_values=past,
                cache_position=torch.arange(start, end),
            )
            outputs.append(out.last_hidden_state)
            past = out.past_key_values
            assert past.get_seq_length() == end
            start = end
        torch.testing.assert_close(
            torch.cat(outputs, dim=1), expected, atol=2e-5, rtol=2e-5
        )
        assert (
            sum(
                hasattr(layer, "recurrent_states")
                and layer.recurrent_states is not None
                for layer in past.layers
            )
            == 3
        )
        assert (
            sum(
                hasattr(layer, "keys") and layer.keys is not None
                for layer in past.layers
            )
            == 1
        )
        with pytest.raises(ValueError, match="offset"):
            model._backbone_forward(
                embeddings[:, :1],
                mask,
                positions[..., :1],
                past_key_values=past,
                use_cache=True,
                cache_position=torch.tensor([0]),
            )


def test_positions_match_official_and_pad_independently():
    model = tiny_model()
    ids = torch.tensor([[2, 122, 120, 120, 120, 120, 123, 5, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0]])
    grid = torch.tensor([[1, 4, 4]])
    actual = position_ids(model.base_model, ids, mask, grid)
    expected, _ = model.base_model.model.get_rope_index(
        ids, (ids == 120).long(), grid, attention_mask=mask
    )
    assert actual.shape == (4, 1, 9)
    assert torch.equal(actual[1:], expected)
    assert torch.equal(actual[0, 0, :8], torch.arange(8))
    assert actual[2, 0, 3] != actual[3, 0, 3]


def test_vision_lora_gradients_and_coverage():
    model = tiny_model()
    model.base_model.requires_grad_(False)
    inject_lora(
        model.base_model, rank=2, alpha=4, dropout=0, language=True, vision=True
    )
    assert not hasattr(model.vision_model.patch_embed.proj, "lora_A")
    assert sum(hasattr(m, "lora_A") for m in model.vision_model.modules()) == 2
    model.train()
    pixels = torch.randn(16, 3 * 2 * 16 * 16)
    features = model.encode_visual(pixels, torch.tensor([[1, 4, 4]]))
    assert features.shape == (4, 64)
    ids = torch.tensor([[2, 122, 120, 120, 120, 120, 123, 5]])
    emb = model.base_model.get_input_embeddings()(ids).masked_scatter(
        (ids == 120).unsqueeze(-1), features.flatten()
    )
    positions = model._vlm_position_ids(
        ids, torch.ones_like(ids), torch.tensor([[1, 4, 4]])
    )
    hidden = model._backbone_forward(
        emb, torch.ones_like(ids), positions
    ).last_hidden_state
    model.grammar_head(hidden).square().mean().backward()
    for name, p in model.base_model.named_parameters():
        if "lora_B" in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.abs().sum() > 0, name
        elif "lora_" not in name:
            assert p.grad is None, name


def test_padded_batch_uses_independent_rope_and_recurrent_masks():
    model = tiny_model()
    ids = torch.tensor(
        [
            [2, 122, 120, 120, 120, 120, 123, 5, 0, 0],
            [3, 122, 120, 120, 120, 120, 123, 6, 7, 8],
        ]
    )
    mask = (ids != 0).long()
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]])
    pos = model._vlm_position_ids(ids, mask, grid)
    emb = model.base_model.get_input_embeddings()(ids)
    with torch.no_grad():
        batch = model._backbone_forward(emb, mask, pos).last_hidden_state
        for i, length in enumerate((8, 10)):
            single = model._backbone_forward(
                emb[i : i + 1, :length],
                mask[i : i + 1, :length],
                pos[:, i : i + 1, :length],
            ).last_hidden_state
            torch.testing.assert_close(
                batch[i : i + 1, :length], single, atol=2e-5, rtol=2e-5
            )


def test_old_backbone_checkpoint_rejected_before_loading():
    from models.crs_pointercad.backbone_qwen35 import load_checkpoint

    with pytest.raises(ValueError, match="explicit Qwen3.5"):
        load_checkpoint(
            {"format": "pointer-v06-b4-owner-ddp-ce-v1", "metadata": {}}, "cpu"
        )


def test_bf16_convolution_does_not_quantize_fp32_recurrent_state():
    from models.crs_pointercad.backbone_qwen35 import new_hybrid_cache

    model = tiny_model()
    cache = new_hybrid_cache(model.base_model)
    cache.update_conv_state(torch.randn(1, 96, 4, dtype=torch.bfloat16), 0)
    state = torch.randn(1, 2, 16, 16, dtype=torch.float32)
    cache.update_recurrent_state(state, 0)
    assert cache.layers[0].conv_states.dtype == torch.bfloat16
    assert cache.layers[0].recurrent_states.dtype == torch.float32
    assert torch.equal(cache.layers[0].recurrent_states, state)
    updated = state + 0.0001
    cache.update_recurrent_state(updated, 0)
    assert torch.equal(cache.layers[0].recurrent_states, updated)
