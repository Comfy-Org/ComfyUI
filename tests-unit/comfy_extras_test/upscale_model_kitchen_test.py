from types import SimpleNamespace

import pytest
import torch
from spandrel import ImageModelDescriptor

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.model_patcher import ModelPatcher  # noqa: E402
from comfy.patcher_extension import PatcherInjection  # noqa: E402
from comfy_extras import nodes_upscale_model as nodes  # noqa: E402

CPU = torch.device("cpu")


class KitchenStub:
    def __init__(self):
        self.calls = 0

    def fp16_conv3d(self, x, weight, bias, residual, stride):
        assert weight.shape[0] % 8 == 0
        self.calls += 1
        return torch.nn.functional.conv3d(x, weight, bias, stride=stride)


@pytest.fixture
def kitchen(monkeypatch):
    stub = KitchenStub()
    monkeypatch.setattr(nodes.comfy.quant_ops, "ck", stub, raising=False)
    return stub


@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last])
@pytest.mark.parametrize("out_channels,stride,padding,bias", [(3, 1, 1, True), (8, 2, (0, 1), False)])
def test_kitchen_conv_matches_conv2d(kitchen, memory_format, out_channels, stride, padding, bias):
    conv = torch.nn.Conv2d(4, out_channels, 3, stride, padding, bias=bias).half()
    x = torch.randn(1, 4, 258, 260, dtype=torch.float16).to(memory_format=memory_format)
    expected = conv(x)
    conv.__class__ = nodes.KitchenConv2d
    out = conv(x)
    assert kitchen.calls == 1
    assert out.is_contiguous(memory_format=memory_format)
    assert torch.allclose(out, expected, atol=1e-2)


@pytest.mark.skipif(torch.version.hip is None or not torch.cuda.is_available() or not nodes.fused_norm_served(torch.device("cuda"), torch.float16),
                    reason="needs comfy-kitchen's HIP backend")
@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last])
@pytest.mark.parametrize("out_channels,kernel,stride,padding,bias", [(64, 3, 1, 1, True), (3, 3, 1, 1, True), (13, 3, 1, 1, False),
                                                                     (32, 3, 2, (0, 1), True), (16, 5, 1, 2, True), (16, (3, 5), 1, (1, 2), True)])
def test_hip_kernel_matches_conv2d(monkeypatch, memory_format, out_channels, kernel, stride, padding, bias):
    calls = []
    fp16_conv3d = nodes.comfy.quant_ops.ck.fp16_conv3d
    monkeypatch.setattr(nodes.comfy.quant_ops.ck, "fp16_conv3d", lambda *args: calls.append(1) or fp16_conv3d(*args))
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(32, out_channels, kernel, stride, padding, bias=bias).cuda()
    x = torch.randn(1, 32, 258, 260, device="cuda").to(memory_format=memory_format)
    expected = conv(x)
    conv.half().__class__ = nodes.KitchenConv2d
    out = conv(x.half())
    assert calls
    assert out.shape == expected.shape
    assert torch.allclose(out.float(), expected, atol=1e-2)


@pytest.mark.parametrize("kwargs,size", [({}, 64), ({"groups": 2}, 160), ({"dilation": 2}, 160), ({"padding": "same"}, 160), ({"padding": 1, "padding_mode": "reflect"}, 160)])
def test_unsupported_convs_stay_on_torch(kitchen, kwargs, size):
    conv = torch.nn.Conv2d(4, 4, 3, **kwargs).half()
    x = torch.randn(1, 4, size, size, dtype=torch.float16)
    expected = conv(x)
    conv.__class__ = nodes.KitchenConv2d
    assert torch.equal(conv(x), expected)
    assert kitchen.calls == 0


def test_weights_and_classes_are_restored_after_an_error():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8))
    model.extend(list(model))  # the same modules again under other names
    before = dict(model.state_dict(keep_vars=True))
    with pytest.raises(RuntimeError):
        with nodes.fp16_kitchen_convs(ModelPatcher(model, CPU, CPU)):
            assert model[0].weight.dtype == model[1].running_mean.dtype == torch.float16
            assert type(model[0]) is nodes.KitchenConv2d
            raise RuntimeError
    after = model.state_dict(keep_vars=True)
    assert all(after[k] is v for k, v in before.items())
    assert type(model[0]) is torch.nn.Conv2d
    assert not model._forward_hooks


def test_patches_of_the_loaded_model_stay_active():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3))
    active = []
    patcher = ModelPatcher(model, CPU, CPU)
    patcher.add_object_patch("0.custom", "patched")
    patcher.set_injections("custom", [PatcherInjection(inject=lambda p: active.append(1), eject=lambda p: active.pop())])
    patcher.patch_model(load_weights=False)
    with nodes.fp16_kitchen_convs(patcher):
        assert active and model[0].custom == "patched"
    assert active and model[0].custom == "patched"
    patcher.unpatch_model()
    assert not active and not hasattr(model[0], "custom")


def test_model_that_is_a_single_conv():
    model = torch.nn.Conv2d(3, 8, 3)
    with nodes.fp16_kitchen_convs(ModelPatcher(model, CPU, CPU)):
        assert type(model) is nodes.KitchenConv2d
    assert type(model) is torch.nn.Conv2d
    assert model.weight.dtype == torch.float32


@pytest.mark.parametrize("weight,dtypes", [(1.0, [torch.float16]), (1e4, [torch.float16, torch.float32])])
def test_overflow_in_fp16_runs_again_in_fp32(kitchen, monkeypatch, weight, dtypes):
    # the inf of the first conv stays inf through the second, and spandrel's clamp makes it 1
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 3, padding=1, bias=False), torch.nn.Conv2d(3, 3, 1, bias=False))
    torch.nn.init.constant_(model[0].weight, weight)
    torch.nn.init.constant_(model[1].weight, 1 / (81 * weight))
    seen = []
    model.register_forward_pre_hook(lambda module, args: seen.append(args[0].dtype))
    upscaler = ImageModelDescriptor(model, model.state_dict(), architecture=SimpleNamespace(id="ESRGAN"), purpose="Restoration", tags=[],
                                    supports_half=True, supports_bfloat16=True, scale=1, input_channels=3, output_channels=3)
    upscaler.patcher = ModelPatcher(model, CPU, CPU)
    monkeypatch.setattr(nodes, "kitchen_conv_wanted", lambda *args: True)
    monkeypatch.setattr(nodes.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    out = nodes.ImageUpscaleWithModel.execute(upscaler, torch.full((1, 160, 160, 3), 0.5)).args[0]
    assert seen == dtypes
    assert torch.allclose(out[:, 1:-1, 1:-1], torch.tensor(0.5, dtype=out.dtype), atol=1e-2)
    assert not model._forward_hooks
