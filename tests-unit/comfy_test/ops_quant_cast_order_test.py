"""Regression tests for dequantize-before-cast ordering in comfy/ops.py."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops
import comfy_kitchen.tensor as ckt


def _make_bfloat16_quant_tensor(shape=(4, 4)):
    qdata = torch.zeros(shape, dtype=torch.int8)
    params = ckt.BaseLayoutParams(
        scale=torch.tensor(1.0, dtype=torch.float32),
        orig_dtype=torch.bfloat16,
        orig_shape=shape,
    )
    return ckt.QuantizedTensor(qdata, "TensorCoreFP8Layout", params)


def _patch_quant_behavior(monkeypatch):
    # Model a QuantizedTensor layout whose .dequantize() returns its original
    # quantization dtype (bfloat16) even if .to(dtype=...) was called first.
    def _dequantize(self):
        return torch.ones(self._params.orig_shape, dtype=torch.bfloat16, device=self._qdata.device)

    def _to(self, *args, **kwargs):
        return self

    monkeypatch.setattr(ckt.QuantizedTensor, "dequantize", _dequantize)
    monkeypatch.setattr(ckt.QuantizedTensor, "to", _to)


def test_cast_bias_weight_dequantizes_before_dtype_cast(monkeypatch):
    _patch_quant_behavior(monkeypatch)
    qt = _make_bfloat16_quant_tensor()

    layer = SimpleNamespace(
        weight=nn.Parameter(qt, requires_grad=False),
        bias=None,
        weight_function=[],
        bias_function=[],
    )

    weight, bias = comfy.ops.cast_bias_weight(layer, dtype=torch.float32, device=torch.device("cpu"))
    assert bias is None
    assert not isinstance(weight, ckt.QuantizedTensor)
    assert weight.dtype == torch.float32


def test_cast_bias_weight_cpu_vbar_path_dequantizes_before_cast(monkeypatch):
    _patch_quant_behavior(monkeypatch)
    qt = _make_bfloat16_quant_tensor()

    layer = SimpleNamespace(
        weight=nn.Parameter(qt, requires_grad=False),
        bias=None,
        weight_function=[],
        bias_function=[],
        _v=object(),
    )

    weight, bias = comfy.ops.cast_bias_weight(layer, dtype=torch.float32, device=torch.device("cpu"))
    assert bias is None
    assert not isinstance(weight, ckt.QuantizedTensor)
    assert weight.dtype == torch.float32


def test_resolve_cast_module_with_vbar_dequantizes_before_cast(monkeypatch):
    _patch_quant_behavior(monkeypatch)
    qt = _make_bfloat16_quant_tensor()

    layer = SimpleNamespace(
        _prefetch={"resident": True, "signature": None},
        _v_weight=qt,
        _v_bias=None,
        weight_function=[],
        bias_function=[],
    )

    weight, bias = comfy.ops.resolve_cast_module_with_vbar(
        layer,
        dtype=torch.float32,
        device=torch.device("cpu"),
        bias_dtype=torch.float32,
        compute_dtype=None,
        want_requant=False,
    )
    assert bias is None
    assert not isinstance(weight, ckt.QuantizedTensor)
    assert weight.dtype == torch.float32
