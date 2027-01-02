from unittest.mock import Mock

import pytest
import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import ops
from comfy.model_patcher import ModelPatcher
from comfy_extras.nodes_moback import _apply_query_lora_to_clip, _resize_video


def make_clip(projection):
    encoder = nn.Module()
    encoder.clip = "qwen3vl_8b"
    encoder.qwen3vl_8b = nn.Module()
    encoder.qwen3vl_8b.transformer = nn.Module()
    encoder.qwen3vl_8b.transformer.model = nn.Module()
    encoder.qwen3vl_8b.transformer.model.q_proj = projection
    clip = Mock()
    clip.clone.return_value.cond_stage_model = encoder
    clip.clone.return_value.patcher = ModelPatcher(encoder, torch.device("cpu"), torch.device("cpu"))
    return clip


def adapter_weights(target="q_proj", down_shape=(4, 32), up_shape=(16, 4)):
    prefix = f"backbone.language_model.base_model.model.{target}"
    weights = {f"{prefix}.lora_A.default.weight": torch.ones(down_shape)}
    if up_shape is not None:
        weights[f"{prefix}.lora_B.default.weight"] = torch.ones(up_shape)
    return weights


@pytest.mark.parametrize(("target", "down_shape", "up_shape", "error"), [
    ("absent_proj", (4, 32), (16, 4), "not found on CLIP"),
    ("q_proj", (4, 32), None, "missing matching LoRA up weight"),
    ("q_proj", (4, 32), (16, 2), "shape mismatch"),
    ("q_proj", (4, 16), (16, 4), "shape mismatch"),
    ("q_proj", (0, 32), (16, 0), "shape mismatch"),
], ids=["missing-target", "missing-up", "rank-mismatch", "width-mismatch", "empty-rank"])
def test_invalid_query_adapter(target, down_shape, up_shape, error):
    clip = make_clip(nn.Linear(32, 16, bias=False))
    with pytest.raises(ValueError, match=error):
        _apply_query_lora_to_clip(clip, adapter_weights(target, down_shape, up_shape))


def test_nvfp4_query_adapter_uses_logical_projection_shape():
    projection = ops.mixed_precision_ops().Linear(32, 16, bias=False)
    projection.load_state_dict({
        "weight": torch.zeros(16, 16, dtype=torch.uint8),
        "weight_scale": torch.ones(128, 4, dtype=torch.float8_e4m3fn),
        "weight_scale_2": torch.tensor(1.0),
        "comfy_quant": torch.tensor(list(b'{"format":"nvfp4"}'), dtype=torch.uint8),
    })
    assert projection.state_dict()["weight"].shape == (16, 16)
    assert projection.weight.shape == (16, 32)
    clip = make_clip(projection)

    patched, _ = _apply_query_lora_to_clip(clip, adapter_weights())
    assert "qwen3vl_8b.transformer.model.q_proj.weight" in patched.patcher.patches
    with pytest.raises(ValueError, match="shape mismatch"):
        _apply_query_lora_to_clip(clip, adapter_weights(down_shape=(4, 16)))


def test_unpaired_lora_up_rejected_even_with_a_valid_pair():
    clip = make_clip(nn.Linear(32, 16, bias=False))
    weights = adapter_weights()
    weights["backbone.language_model.base_model.model.v_proj.lora_B.default.weight"] = torch.ones(16, 4)
    with pytest.raises(ValueError, match="missing matching LoRA down"):
        _apply_query_lora_to_clip(clip, weights)


def test_extreme_aspect_ratio_preserves_nonempty_input():
    images = torch.ones(1, 96, 640, 3)
    assert _resize_video(images, 16, 4096).shape == (1, 4096, 16, 3)
    assert _resize_video(images.transpose(1, 2), 4096, 16).shape == (1, 16, 4096, 3)
