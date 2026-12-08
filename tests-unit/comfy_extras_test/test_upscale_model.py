from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F

import comfy.utils
from comfy_extras.nodes_upscale_model import _select_upscale_dtype


class _CountingPBar:
    def __init__(self):
        self.total = 0

    def update(self, n=1):
        self.total += n


@pytest.mark.parametrize("shape,tile", [
    ((5, 3, 32, 40), 64),   # single-tile fast path
    ((5, 3, 96, 112), 64),  # multi-tile overlap & feather blending path
])
def test_tiled_scale_batched_matches_single_frame(shape, tile):
    torch.manual_seed(0)
    samples = torch.rand(shape)

    def scale_fn(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    pbar1 = _CountingPBar()
    ref = comfy.utils.tiled_scale(
        samples, scale_fn, tile_x=tile, tile_y=tile, overlap=16, upscale_amount=2, pbar=pbar1, batch_size=1
    )

    pbar4 = _CountingPBar()
    got = comfy.utils.tiled_scale(
        samples, scale_fn, tile_x=tile, tile_y=tile, overlap=16, upscale_amount=2, pbar=pbar4, batch_size=4
    )

    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)
    assert pbar4.total == pbar1.total


def test_select_upscale_dtype_respects_cpu_and_capabilities(monkeypatch):
    import comfy.model_management as mm

    half_desc = SimpleNamespace(supports_half=True, supports_bfloat16=False)
    bf16_desc = SimpleNamespace(supports_half=False, supports_bfloat16=True)
    fp32_desc = SimpleNamespace(supports_half=False, supports_bfloat16=False)

    assert _select_upscale_dtype(half_desc, torch.device("cpu")) == torch.float32

    monkeypatch.setattr(mm, "should_use_fp16", lambda device=None: True)
    monkeypatch.setattr(mm, "should_use_bf16", lambda device=None: True)
    assert _select_upscale_dtype(half_desc, torch.device("cuda")) == torch.float16
    assert _select_upscale_dtype(bf16_desc, torch.device("cuda")) == torch.bfloat16
    assert _select_upscale_dtype(fp32_desc, torch.device("cuda")) == torch.float32

    monkeypatch.setattr(mm, "should_use_fp16", lambda device=None: False)
    monkeypatch.setattr(mm, "should_use_bf16", lambda device=None: False)
    assert _select_upscale_dtype(half_desc, torch.device("cuda")) == torch.float32
    assert _select_upscale_dtype(bf16_desc, torch.device("cuda")) == torch.float32
