"""Float images outside [0, 1] must saturate, not wrap, when cast to uint8.

Core nodes produce such values routinely (bicubic Upscale Image overshoots on edges,
HDR/linear images exceed 1.0). A bare float -> uint8 cast wraps modulo 256 on CPU, so
1.01 became 0.0039 (black) and -0.01 became ~1.0 (white).
"""

import sys
from unittest.mock import MagicMock

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_post_processing import Quantize  # noqa: E402

# Same import-only stub pattern as nodes_lt_test.py.
_stubs = {"nodes": MagicMock(MAX_RESOLUTION=16384), "server": MagicMock()}
_saved = {name: sys.modules.get(name) for name in _stubs}
sys.modules.update(_stubs)
try:
    import comfy_extras.nodes_lt as nodes_lt  # noqa: E402
finally:
    for _name, _original in _saved.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original


@pytest.mark.parametrize("dither", ["none", "floyd-steinberg", "bayer-4"])
def test_quantize_saturates_above_one(dither):
    out = Quantize.execute(torch.full((1, 4, 4, 3), 1.01), 256, dither).result[0]
    assert out.min().item() > 0.99


@pytest.mark.parametrize("dither", ["none", "floyd-steinberg", "bayer-4"])
def test_quantize_saturates_below_zero(dither):
    out = Quantize.execute(torch.full((1, 4, 4, 3), -0.01), 256, dither).result[0]
    assert out.max().item() < 0.01


def test_quantize_in_range_unchanged():
    out = Quantize.execute(torch.full((1, 4, 4, 3), 0.99), 256, "none").result[0]
    assert torch.allclose(out, torch.full_like(out, 252 / 255))


def test_ltxv_preprocess_saturates_out_of_range():
    pytest.importorskip("av")
    bright = nodes_lt.preprocess(torch.full((64, 64, 3), 1.01), 29)
    dark = nodes_lt.preprocess(torch.full((64, 64, 3), -0.01), 29)
    assert bright.mean().item() > 0.95
    assert dark.mean().item() < 0.05
