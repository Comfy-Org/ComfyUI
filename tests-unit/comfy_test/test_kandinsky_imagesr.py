import json
from types import SimpleNamespace

import pytest
import torch

import comfy.model_detection
import comfy.ops
import comfy.supported_models
from comfy.ldm.kandinsky5.imagesr import BAKED_TIMESTEPS, CREATIVITY_TIMESTEPS, KandinskyImageSR
from comfy_extras import nodes_kandinsky_imagesr


def test_imagesr_checkpoint_detection():
    model = KandinskyImageSR(128, 256, 32, 1, operations=comfy.ops.disable_weight_init, device="meta")
    state_dict = model.state_dict()

    config = comfy.model_detection.model_config_from_unet(state_dict, "")
    assert isinstance(config, comfy.supported_models.KandinskyImageSR)
    assert config.unet_config["num_visual_blocks"] == 1
    assert config.unet_config["model_dim"] == 128
    assert config.unet_config["ff_dim"] == 256
    assert config.unet_config["time_dim"] == 32
    assert config.latent_format.shift_factor == 0.0


def test_imagesr_rejects_malformed_baked_tables_and_grid():
    model = KandinskyImageSR(128, 256, 32, 1, operations=comfy.ops.disable_weight_init, device="meta")
    weights = model.state_dict()
    metadata = {"kandinsky-imagesr.transformer_config": json.dumps({
        "baked_visual_modulation": True, "baked_timesteps": list(reversed(BAKED_TIMESTEPS)),
    })}
    with pytest.raises(ValueError, match="unsupported baked modulation metadata"):
        comfy.model_detection.detect_unet_config(weights, "", metadata=metadata)

    weights["time_embed_table"] = torch.empty((), device="meta")
    with pytest.raises(ValueError, match="Invalid baked modulation tables"):
        comfy.model_detection.detect_unet_config(weights, "")


def test_imagesr_rejects_checkpoint_with_an_entire_missing_block():
    model = KandinskyImageSR(128, 256, 32, 3, operations=comfy.ops.disable_weight_init, device="meta")
    weights = model.state_dict()
    assert comfy.model_detection.detect_unet_config(weights, "")["num_visual_blocks"] == 3
    with_gap = {key: value for key, value in weights.items() if not key.startswith("visual_transformer_blocks.1.")}
    with pytest.raises(ValueError, match="non-contiguous transformer block indices"):
        comfy.model_detection.detect_unet_config(with_gap, "")


@pytest.mark.parametrize("key", [
    "visual_transformer_blocks.1.xattn_bias_table",
    "visual_transformer_blocks.1.feed_forward.in_layer.weight",
])
def test_imagesr_rejects_incomplete_checkpoint(key):
    source = KandinskyImageSR(128, 256, 32, 2, operations=comfy.ops.disable_weight_init)
    weights = source.state_dict()
    weights.pop(key)
    model = KandinskyImageSR(128, 256, 32, 2, operations=comfy.ops.mixed_precision_ops(compute_dtype=torch.float32))
    with pytest.raises(RuntimeError, match=f"Missing: .*{key}"):
        model.load_state_dict(weights, strict=False)


def test_imagesr_uses_the_same_table_row_for_explicit_and_inferred_timesteps():
    model = KandinskyImageSR(128, 256, 32, 1, dtype=torch.float32, operations=torch.nn)
    generator = torch.Generator().manual_seed(7)
    weights = model.state_dict()
    for name in ("time_embed_table", "visual_transformer_blocks.0.visual_modulation_table", "visual_transformer_blocks.0.xattn_bias_table"):
        table = weights[name]
        table.copy_(torch.randn(table.shape, dtype=table.dtype, generator=generator) * 0.01)

    latent = torch.randn((1, 16, 5, 7), generator=generator)
    t = CREATIVITY_TIMESTEPS[4][4]
    step = torch.tensor([t * 1000])
    result = model(latent, step, timestep_index=BAKED_TIMESTEPS.index(t))
    detected = model(latent, step)
    assert result.shape == latent.shape
    torch.testing.assert_close(result, detected)


@pytest.mark.parametrize("timestep", [200.0, float("nan"), float("inf")])
def test_imagesr_rejects_non_baked_timesteps(timestep):
    model = KandinskyImageSR(128, 256, 32, 1, operations=torch.nn, device="meta")
    with pytest.raises(ValueError, match="only supports its baked timesteps"):
        model(torch.empty(1, 16, 5, 7), torch.tensor([timestep]))


def test_repacked_q8_0_linear_preserves_block_scales():
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
    layer = ops.Linear(64, 2, bias=False)
    codes = torch.arange(-64, 64, dtype=torch.int8).reshape(2, 64)
    scales = torch.tensor([[0.5, 0.125], [0.0625, 0.25]], dtype=torch.float16)
    layer.load_state_dict({
        "weight": codes,
        "weight_scale": scales,
        "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_blockwise"}).encode()), dtype=torch.uint8),
    })
    x = torch.linspace(-1, 1, 64).unsqueeze(0)
    expected_weight = (codes.reshape(2, 2, 32).float() * scales.unsqueeze(-1)).reshape(2, 64)
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, expected_weight), rtol=0, atol=0)
    torch.testing.assert_close(layer.state_dict()["weight"], codes)
    torch.testing.assert_close(layer.state_dict()["weight_scale"], scales)
    assert not layer.weight.layout_cls.supports_fast_matmul()
    assert layer.weight.layout_cls.linear_input_act(layer.weight, x) is NotImplemented

    # Offloading the whole model also visits layers that are already on CPU.
    weight = layer.weight
    with torch.inference_mode():
        layer.to(device="cpu")
        assert layer.weight is weight
        torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, expected_weight), rtol=0, atol=0)


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), float("-inf")])
def test_repacked_q8_0_rejects_non_finite_scales(scale):
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
    layer = ops.Linear(32, 1, bias=False)
    with pytest.raises(ValueError, match="Non-finite blockwise INT8 scales"):
        layer.load_state_dict({
            "weight": torch.zeros((1, 32), dtype=torch.int8),
            "weight_scale": torch.tensor([[scale]], dtype=torch.float16),
            "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_blockwise"}).encode()), dtype=torch.uint8),
        })


def test_repacked_q8_0_rejects_expert_weight_banks():
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
    experts = ops.MoEExperts(num_experts=2, in_features=64, out_features=32, bias=False)
    with pytest.raises(ValueError, match="Invalid blockwise INT8 weight or scales"):
        experts.load_state_dict({
            "weight": torch.zeros((2, 32, 64), dtype=torch.int8),
            "weight_scale": torch.ones((2, 1), dtype=torch.float16),
            "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_blockwise"}).encode()), dtype=torch.uint8),
        })


@pytest.mark.parametrize("scale", ["x1", "x2", "x4"])
def test_imagesr_node_stitches_odd_rgba_batches(monkeypatch, scale):
    monkeypatch.setattr(nodes_kandinsky_imagesr, "TILE_SIZE", 32)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    device = torch.device("cpu")
    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: device)

    diffusion = object.__new__(comfy.model_base.KandinskyImageSR)
    diffusion.process_latent_in = diffusion.process_latent_out = lambda x: x
    diffusion.apply_model = lambda x, *args, **kwargs: x
    model = SimpleNamespace(
        model=diffusion, load_device=device, model_options={},
        memory_required=lambda shape: 0, pre_run=lambda: None, cleanup=lambda: None,
    )
    vae = SimpleNamespace(
        latent_channels=16, latent_dim=2,
        spacial_compression_encode=lambda: 8, spacial_compression_decode=lambda: 8,
        encode=lambda x: x, decode=lambda x: x,
    )
    # One short axis needs padding while the other spans overlapping tiles.
    rgb = torch.tensor([0.25, 0.75]).reshape(2, 1, 1, 1).expand(2, 5, 35, 3)
    alpha = torch.linspace(0, 1, 175).reshape(1, 5, 35, 1).expand(2, -1, -1, -1)
    image = torch.cat((rgb, alpha), dim=-1)
    result, = nodes_kandinsky_imagesr.KandinskyImageSR.execute(model, vae, image, scale, 4)
    factor = int(scale[1:])
    assert result.shape == (2, 5 * factor, 35 * factor, 4)
    torch.testing.assert_close(result[..., :3], rgb[:, :1, :1].expand_as(result[..., :3]))
    expected_alpha = comfy.utils.common_upscale(alpha.movedim(-1, 1), 35 * factor, 5 * factor, "bilinear", "disabled")
    torch.testing.assert_close(result[..., 3:4], expected_alpha.movedim(1, -1))
