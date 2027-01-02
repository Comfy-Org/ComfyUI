import contextlib
from unittest.mock import patch

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops  # noqa: E402


@pytest.mark.parametrize("write", [True, False])
def test_static_writable_weight_cast(write):
    layer = comfy.ops.WritableWeight((2,), torch.float32, device="cpu")
    layer.comfy_cast_weights = True
    layer.weight.zero_()
    cast = layer.weight.clone()
    with patch.object(comfy.ops, "CastBiasWeightContext", return_value=contextlib.nullcontext((cast, None))):
        with layer.access(torch.device("cpu"), write=write) as (value, _):
            value.fill_(3)
    assert torch.equal(layer.weight, torch.full_like(cast, 3 if write else 0))
