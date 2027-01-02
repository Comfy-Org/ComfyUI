from comfy.cli_args import args
args.cpu = True

from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

import comfy.ops
from comfy.model_patcher import ModelPatcher
from comfy.weight_adapter.lokr import LoKrAdapter
from comfy_extras import nodes_train
import folder_paths


@pytest.mark.parametrize("kernel", [(), (2,), (2, 2), (1, 2, 2)])
@pytest.mark.parametrize("strength", [1.0, -0.5, 0.0])
def test_lokr_save_load_preserves_weights(tmp_path, monkeypatch, kernel, strength):
    layer_type = (
        comfy.ops.disable_weight_init.Linear,
        comfy.ops.disable_weight_init.Conv1d,
        comfy.ops.disable_weight_init.Conv2d,
        comfy.ops.disable_weight_init.Conv3d,
    )[len(kernel)]
    layer = layer_type(4, 4, *([kernel] if kernel else []), bias=False)
    key = "diffusion_model.patch_embedding"
    with torch.no_grad():
        layer.weight.copy_(torch.arange(layer.weight.numel()).reshape_as(layer.weight) / 2)
        adapter, params = nodes_train._create_weight_adapter(
            layer, key, {}, "LoKr", torch.float32, 2
        )
        for factor in (adapter.lokr_w1, adapter.lokr_w2):
            factor.copy_(torch.arange(1, factor.numel() + 1).reshape_as(factor))
        delta = torch.einsum(
            "ab,cd...->acbd...", adapter.lokr_w1, adapter.lokr_w2
        ).reshape_as(layer.weight)
        torch.testing.assert_close(adapter(layer.weight), layer.weight + delta, rtol=0, atol=0)

        monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
        nodes_train.SaveLoRA.execute(
            {k: v.detach() for k, v in params.items()}, "test_lokr"
        )
        saved = safetensors.torch.load_file(str(tmp_path / "test_lokr_00001_.safetensors"))

        model = torch.nn.Module()
        model.model_config = SimpleNamespace(unet_config={})
        model.diffusion_model = torch.nn.Module()
        model.diffusion_model.patch_embedding = layer
        cpu = torch.device("cpu")
        patcher = ModelPatcher(model, cpu, cpu)
        loaded = nodes_train.LoraModelLoader.execute(patcher, saved, strength)[0]
        actual = loaded.patch_weight_to_device(key + ".weight", device_to=cpu, return_weight=True)
        torch.testing.assert_close(actual, layer.weight + strength * delta, rtol=0, atol=0)


def test_lokr_tucker_conv2d_weight():
    # A 2D Tucker factor with a singleton output channel has a contiguous layout.
    w1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    core = torch.arange(1., 5.).reshape(1, 1, 2, 2)
    w2_a = torch.tensor([[2.0]])
    w2_b = torch.tensor([[3.0, 5.0]])
    adapter = LoKrAdapter.load("layer", {
        "layer.lokr_w1": w1,
        "layer.lokr_t2": core,
        "layer.lokr_w2_a": w2_a,
        "layer.lokr_w2_b": w2_b,
    }, 2.0, None)
    w2 = core * w2_a[0, 0] * w2_b.reshape(1, 2, 1, 1)
    expected = torch.einsum("ab,cd...->acbd...", w1, w2).reshape(2, 4, 2, 2)
    weight = torch.ones_like(expected)
    actual = adapter.calculate_weight(
        weight.clone(), "layer.weight", 0.25, 1.0, None, lambda a: a
    )
    torch.testing.assert_close(actual, weight + 0.5 * expected, rtol=0, atol=0)
