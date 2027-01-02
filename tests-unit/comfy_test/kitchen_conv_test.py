from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops  # noqa: E402

ops = comfy.ops.disable_weight_init


class HipInput(torch.Tensor):
    is_cuda = True


class KitchenStub:
    def __init__(self, dtypes):
        self.calls = 0
        constraints = SimpleNamespace(params={"x": SimpleNamespace(dtypes=dtypes)})
        self.registry = SimpleNamespace(get_constraints=lambda backend, name: constraints)

    def group_norm_silu_pad3d(self, x, weight, bias, groups, eps, pad, silu, zero_pad):
        left, right, top, bottom, front = pad
        return torch.nn.functional.pad(x.as_subclass(torch.Tensor), (left, right, top, bottom, front, 0))

    def fp16_conv3d(self, x, weight, bias, residual, stride):
        assert weight.shape[0] % 8 == 0
        self.calls += 1
        return torch.nn.functional.conv3d(x, weight, bias, stride=stride)


@pytest.fixture
def kitchen(monkeypatch):
    stub = KitchenStub({torch.bfloat16})
    monkeypatch.setattr(comfy.ops.quant_ops, "ck", stub, raising=False)
    monkeypatch.setattr(torch.version, "hip", "10.4")
    monkeypatch.setattr(torch.backends.cudnn, "enabled", False)
    monkeypatch.setattr(comfy.ops, "KITCHEN_CONV_MIN_COLUMN_BUFFER", 4096)
    return stub


def run(conv, x):
    weight, bias = conv.weight.to(x.dtype), None if conv.bias is None else conv.bias.to(x.dtype)
    return comfy.ops.kitchen_conv(conv, x.as_subclass(HipInput), weight, bias), torch.nn.functional.conv2d if x.ndim == 4 else torch.nn.functional.conv3d, weight, bias


@pytest.mark.parametrize("conv,shape", [
    (ops.Conv2d(8, 3, 3, padding=1), (2, 8, 20, 24)),
    (ops.Conv2d(3, 16, 3, stride=2, padding=(0, 1), bias=False), (1, 3, 21, 24)),
    (ops.Conv3d(8, 12, 3, padding=(0, 1, 1)), (1, 8, 4, 12, 14)),
    (ops.Conv3d(8, 8, 3, padding=1, stride=(1, 2, 2)), (1, 8, 4, 12, 14)),
])
@torch.set_grad_enabled(False)
def test_matches_torch(kitchen, conv, shape):
    x = torch.randn(shape, dtype=torch.bfloat16)
    torch.nn.init.normal_(conv.weight)
    if conv.bias is not None:
        torch.nn.init.normal_(conv.bias)
    out, torch_conv, weight, bias = run(conv, x)
    assert kitchen.calls == 1
    assert out.is_contiguous()
    expected = torch_conv(x, weight, bias, stride=conv.stride, padding=conv.padding)
    assert out.shape == expected.shape
    assert torch.allclose(out, expected, atol=0.2, rtol=0.02)


@pytest.mark.parametrize("supported", [True, False])
@torch.set_grad_enabled(False)
def test_single_frame_causal_zero(kitchen, monkeypatch, supported):
    if not supported:
        monkeypatch.setattr(kitchen.registry, "get_constraints", lambda backend, name: None)
    conv = ops.Conv3d(8, 12, 3, padding=(0, 1, 1), dtype=torch.bfloat16)
    torch.nn.init.normal_(conv.weight)
    torch.nn.init.normal_(conv.bias)
    x = torch.randn((1, 8, 1, 20, 24), dtype=torch.bfloat16)
    out = conv._conv_forward(x.as_subclass(HipInput), conv.weight, conv.bias, autopad="causal_zero").as_subclass(torch.Tensor)
    expected = torch.nn.functional.conv3d(torch.nn.functional.pad(x, (0, 0, 0, 0, 2, 0)), conv.weight, conv.bias, padding=conv.padding)
    assert kitchen.calls == supported
    assert out.shape == expected.shape
    assert torch.allclose(out, expected, atol=0.2, rtol=0.02)


@pytest.mark.parametrize("conv,shape,dtype", [
    (ops.Conv2d(8, 8, 3), (1, 8, 4, 4), torch.bfloat16),  # column buffer below the threshold
    (ops.Conv2d(8, 8, 3), (1, 8, 32, 32), torch.float16),  # dtype this kitchen does not take
    (ops.Conv2d(8, 8, 1), (1, 8, 64, 64), torch.bfloat16),
    (ops.Conv2d(8, 8, 3, groups=2), (1, 8, 32, 32), torch.bfloat16),
    (ops.Conv2d(8, 8, 3, dilation=2), (1, 8, 32, 32), torch.bfloat16),
    (ops.Conv2d(8, 8, 3, padding=1, padding_mode="reflect"), (1, 8, 32, 32), torch.bfloat16),
    (ops.Conv2d(12, 8, 3), (1, 12, 32, 32), torch.bfloat16),
    (ops.Conv2d(3, 8, 47, padding=23), (1, 3, 64, 64), torch.bfloat16),  # too deep once padded to 8 channels
])
@torch.set_grad_enabled(False)
def test_left_to_torch(kitchen, conv, shape, dtype):
    assert run(conv, torch.randn(shape, dtype=dtype))[0] is None
    assert kitchen.calls == 0


def test_left_to_torch_with_grad_or_miopen(kitchen, monkeypatch):
    conv, x = ops.Conv2d(8, 8, 3), torch.randn(1, 8, 32, 32, dtype=torch.bfloat16)
    assert run(conv, x)[0] is None
    monkeypatch.setattr(torch.backends.cudnn, "enabled", True)
    with torch.set_grad_enabled(False):
        assert run(conv, x)[0] is None
    assert kitchen.calls == 0
