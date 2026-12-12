"""Regression tests for quantized weight dequantize and cast behavior in comfy/ops.py."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops
import comfy_kitchen.tensor as ckt
from comfy_kitchen.tensor.awq_w4a16 import TensorCoreAWQW4A16Layout


def _resolve_layer_weight(qt: ckt.QuantizedTensor, requested: torch.dtype, route: str):
    if route == "resident":
        layer = SimpleNamespace(
            _prefetch={"resident": True, "signature": None},
            _v_weight=qt,
            _v_bias=None,
            weight_function=[],
            bias_function=[],
        )
        return comfy.ops.resolve_cast_module_with_vbar(
            layer,
            dtype=requested,
            device=torch.device("cpu"),
            bias_dtype=requested,
            compute_dtype=None,
            want_requant=False,
        )

    layer = SimpleNamespace(
        weight=nn.Parameter(qt, requires_grad=False),
        bias=None,
        weight_function=[],
        bias_function=[],
    )
    if route == "cpu_vbar":
        layer._v = object()
    return comfy.ops.cast_bias_weight(
        layer,
        dtype=requested,
        device=torch.device("cpu"),
        bias_dtype=requested,
    )


@pytest.mark.parametrize("layout", ["TensorCoreFP8Layout", "TensorWiseINT8Layout"])
@pytest.mark.parametrize("requested", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("route", ["standard", "cpu_vbar", "resident"])
def test_real_quant_tensor_preserves_direct_dequantize_precision(layout, requested, route):
    base = torch.linspace(-1, 1, 16, dtype=torch.bfloat16).reshape(4, 4)
    qt = ckt.QuantizedTensor.from_float(base, layout, scale=0.3)
    expected = qt.to(dtype=requested).dequantize()

    weight, bias = _resolve_layer_weight(qt, requested, route)
    assert bias is None
    assert weight.dtype == requested

    resolved = weight.dequantize() if isinstance(weight, ckt.QuantizedTensor) else weight
    assert torch.equal(resolved, expected)

    x = torch.linspace(-1, 1, 8, dtype=requested).reshape(2, 4)
    torch.testing.assert_close(F.linear(x, weight, bias), F.linear(x, expected))


@pytest.mark.parametrize("route", ["standard", "cpu_vbar", "resident"])
def test_real_awq_quant_tensor_casts_when_dequantize_promotes_dtype(route):
    n, k, group_size = 4, 32, 32
    qdata = torch.arange(n * (k // 2), dtype=torch.uint8).reshape(n, k // 2) % 16
    scale = torch.full((k // group_size, n), 0.3, dtype=torch.bfloat16)
    zeros = torch.zeros((k // group_size, n), dtype=torch.bfloat16)
    params = TensorCoreAWQW4A16Layout.Params(
        scale=scale,
        orig_dtype=torch.bfloat16,
        orig_shape=(n, k),
        zeros=zeros,
        group_size=group_size,
    )
    qt = ckt.QuantizedTensor(qdata, "TensorCoreAWQW4A16Layout", params)

    # Confirm TensorCoreAWQW4A16Layout promotes BF16 + float constants to FP32 on FP16 requests.
    assert qt.to(dtype=torch.float16).dequantize().dtype == torch.float32

    weight, bias = _resolve_layer_weight(qt, torch.float16, route)
    assert bias is None
    assert not isinstance(weight, ckt.QuantizedTensor)
    assert weight.dtype == torch.float16

    x = torch.linspace(-1, 1, 2 * k, dtype=torch.float16).reshape(2, k)
    out = F.linear(x, weight, bias)
    assert out.dtype == torch.float16


def _make_bfloat16_quant_tensor(shape=(4, 4)):
    qdata = torch.zeros(shape, dtype=torch.int8)
    params = ckt.BaseLayoutParams(
        scale=torch.tensor(1.0, dtype=torch.float32),
        orig_dtype=torch.bfloat16,
        orig_shape=shape,
    )
    return ckt.QuantizedTensor(qdata, "TensorCoreFP8Layout", params)


def _patch_legacy_quant_behavior(monkeypatch):
    # Model a QuantizedTensor layout/version whose .dequantize() returns its original
    # quantization dtype (bfloat16) even after .to(dtype=...) is called.
    def _dequantize(self):
        return torch.ones(self._params.orig_shape, dtype=torch.bfloat16, device=self._qdata.device)

    def _to(self, *args, **kwargs):
        return self

    monkeypatch.setattr(ckt.QuantizedTensor, "dequantize", _dequantize)
    monkeypatch.setattr(ckt.QuantizedTensor, "to", _to)


@pytest.mark.parametrize("route", ["standard", "cpu_vbar", "resident"])
def test_ops_casts_when_dequantize_ignores_requested_dtype(monkeypatch, route):
    _patch_legacy_quant_behavior(monkeypatch)
    qt = _make_bfloat16_quant_tensor()

    weight, bias = _resolve_layer_weight(qt, torch.float32, route)
    assert bias is None
    assert not isinstance(weight, ckt.QuantizedTensor)
    assert weight.dtype == torch.float32
