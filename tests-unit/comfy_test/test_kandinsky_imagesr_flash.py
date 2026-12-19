import torch
import torch.nn.functional as F

import comfy.ops
from comfy.ldm.kandinsky5.model import NeighborhoodAttention, TransformerDecoderBlock, apply_qk_norm_rope
from comfy.model_detection import detect_unet_config


def test_imagesr_flash_detection():
    prefix = "model.diffusion_model."
    with torch.device("meta"):
        sd = {
            prefix + "visual_embeddings.in_layer.bias": torch.empty(2560),
            prefix + "bridge.weight": torch.empty(2560, 2560),
            prefix + "bridge_bias": torch.empty(2560),
        }
        layout = [(1536, 1280), (512, 4096)] * 23 + [(512, 1280)]
        for i, (inner, width) in enumerate(layout):
            block = prefix + f"visual_transformer_blocks.{i}."
            sd[block + "visual_modulation_table"] = torch.empty(26, 15360)
            # Packed 4-bit checkpoints halve the input dimension.
            sd[block + "self_attention.qkv.weight"] = torch.empty(inner * 3, 1280)
            sd[block + "feed_forward.in_layer.weight"] = torch.empty(width, 1280)

    config = detect_unet_config(sd, prefix)
    assert config["flash_layout"] == layout
    assert config["num_visual_blocks"] == len(layout)
    bias = sd.pop(prefix + "bridge_bias")
    assert detect_unet_config(sd, prefix) is None
    sd[prefix + "bridge_bias"] = bias
    del sd[block + "self_attention.qkv.weight"]
    assert detect_unet_config(sd, prefix) is None


def test_imagesr_original_detection():
    sd = {
        "visual_embeddings.in_layer.bias": torch.empty(2560, device="meta"),
        "visual_transformer_blocks.0.visual_modulation_table": torch.empty(26, 15360, device="meta"),
        "visual_transformer_blocks.0.feed_forward.in_layer.weight": torch.empty(10240, 2560, device="meta"),
    }
    config = detect_unet_config(sd, "")
    assert "flash_layout" not in config
    assert config["ff_dim"] == 10240


def test_imagesr_flash_neighborhood():
    settings = {"operations": comfy.ops.disable_weight_init, "device": "cpu", "dtype": torch.float32}
    layer = NeighborhoodAttention(16, 16, 16, settings)
    # Zero logits reduce attention to the mean of the shifted window.
    state = {k: torch.zeros_like(v) for k, v in layer.state_dict().items()}
    state["qkv.weight"][32:] = torch.eye(16)
    state["out_layer.weight"] = torch.eye(16)
    layer.load_state_dict(state)

    for h, w, window in [(33, 35, 31), (6, 9, 5)]:
        x = torch.randn(2, h, w, 16)
        freqs = torch.eye(2).expand(1, h * w, 1, 8, 2, 2)
        out = layer(x.flatten(1, 2), freqs, (h, w))
        pooled = F.avg_pool2d(x.movedim(-1, 1), window, stride=1)
        expected = F.pad(pooled, [window // 2] * 4, mode="replicate")
        torch.testing.assert_close(out.view_as(x), expected.movedim(1, -1))


def test_imagesr_original_full_attention_and_residual():
    settings = {"operations": comfy.ops.disable_weight_init, "device": "cpu", "dtype": torch.bfloat16}
    block = TransformerDecoderBlock(16, 16, 32, 16, num_baked=2, operation_settings=settings)
    state = {k: torch.zeros_like(v) for k, v in block.state_dict().items()}
    # A uniform full-attention head broadcasts the last token to every position.
    state["self_attention.to_value.weight"] = torch.eye(16)
    state["self_attention.out_layer.weight"] = torch.eye(16)
    state["visual_modulation_table"][:, 32:48] = 1
    state["xattn_bias_table"][1] = 0.001
    block.load_state_dict(state)
    x = torch.ones(1, 33 * 33, 16)
    x[:, -1, :8] = -1
    freqs = torch.eye(2).expand(1, x.shape[1], 1, 8, 2, 2)
    result = block(x, None, torch.tensor([[0., 1.]]), freqs, spatial_shape=(33, 33), compute_dtype=torch.bfloat16)
    expected = x + (x[:, -1:] / x.shape[1]).bfloat16().float() + 0.001
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-5)


def test_imagesr_shared_offload_buffer(monkeypatch):
    query_norm = torch.nn.RMSNorm(16, device="meta")
    key_norm = torch.nn.RMSNorm(16, device="meta")
    buffer = torch.empty(16)

    def cast(norm, x, offloadable):
        buffer.fill_(2 if norm is query_norm else 3)
        return buffer, None, (None, buffer, None)

    monkeypatch.setattr(comfy.ops, "cast_bias_weight", cast)
    x = torch.ones(1, 4, 1, 16)
    freqs = torch.eye(2).expand(1, 4, 1, 8, 2, 2)
    q, k = apply_qk_norm_rope(x, x.clone(), freqs, query_norm, key_norm)
    torch.testing.assert_close(q, torch.full_like(q, 2))
    torch.testing.assert_close(k, torch.full_like(k, 3))
