from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops  # noqa: E402


@pytest.mark.parametrize("hip, registered, opt_in, dtype, wanted", [
    ("10.4", True, False, torch.float16, True),
    ("10.4", True, False, torch.bfloat16, False),
    ("10.4", False, False, torch.float16, False),
    ("10.4", False, True, torch.float16, False),
    (None, False, False, torch.float16, False),
    (None, False, True, torch.float16, True),
])
def test_fp16_conv_gate(monkeypatch, hip, registered, opt_in, dtype, wanted):
    registry = SimpleNamespace(get_constraints=lambda *key: object() if registered and key == ("hip", "fp16_conv3d") else None)
    monkeypatch.setattr(comfy.ops.quant_ops, "ck", SimpleNamespace(registry=registry), raising=False)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_fp16_accumulation=opt_in))
    assert comfy.ops._fp16_conv_wanted(SimpleNamespace(dtype=dtype, is_cuda=True)) is wanted
