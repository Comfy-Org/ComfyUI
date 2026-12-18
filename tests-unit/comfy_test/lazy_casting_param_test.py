"""Regression tests for LazyCastingParam and LazyCastingParamPiece with integer/quantized tensors."""

from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.model_patcher import (
    LazyCastingParam,
    LazyCastingParamPiece,
    LazyCastingQuantizedParam,
)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.float16])
def test_lazy_casting_param_accepts_non_float_dtypes_without_requires_grad(dtype):
    tensor = torch.zeros((4, 4), dtype=dtype)
    expected = torch.ones((4, 4), dtype=torch.float32)

    class _FakeModel:
        load_device = torch.device("cpu")

        def __init__(self):
            self.calls = []

        def patch_weight_to_device(self, key, device_to=None, return_weight=False):
            self.calls.append((key, device_to, return_weight))
            return expected

    fake_model = _FakeModel()
    param = LazyCastingParam(fake_model, "diffusion_model.weight", tensor)
    assert param.requires_grad is False
    out = param.to("cpu")
    assert torch.equal(out, expected)
    assert fake_model.calls == [("diffusion_model.weight", torch.device("cpu"), True)]


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.float16])
def test_lazy_casting_param_piece_accepts_non_float_dtypes_without_requires_grad(dtype):
    tensor = torch.zeros((4, 4), dtype=dtype)
    expected = torch.full((4, 4), 2.0, dtype=torch.float32)

    class _FakeQuantWeight:
        def state_dict(self, key):
            return {f"{key}._data": expected}

    fake_patcher = SimpleNamespace(
        load_device=torch.device("cpu"),
        patch_weight_to_device=lambda key, device_to=None, return_weight=False: _FakeQuantWeight(),
    )
    caster = LazyCastingQuantizedParam(fake_patcher, "diffusion_model.weight")
    piece = LazyCastingParamPiece(caster, "diffusion_model.weight._data", tensor)
    assert piece.requires_grad is False
    out = piece.to("cpu")
    assert torch.equal(out, expected)
