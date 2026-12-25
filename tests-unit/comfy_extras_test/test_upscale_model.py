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


def test_upscale_restores_dtype_on_pre_inference_failure(monkeypatch):
    import comfy.model_management as mm
    from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel

    class _FakeModel:
        supports_half = True
        supports_bfloat16 = False
        scale = 2

        def __init__(self, fail_on_cast=False):
            self.dtype = torch.float32
            self.fail_on_cast = fail_on_cast
            self.patcher = SimpleNamespace(load_device=torch.device("cuda"))
            self.to_calls = []

        def to(self, dtype):
            self.to_calls.append(dtype)
            self.dtype = dtype
            if self.fail_on_cast and dtype == torch.float16:
                raise RuntimeError("simulated partial cast failure")
            return self

    monkeypatch.setattr(mm, "should_use_fp16", lambda device=None: True)
    monkeypatch.setattr(mm, "load_models_gpu", lambda *args, **kwargs: None)

    # Case 1: cast raises partway through -> finally restores original dtype
    model1 = _FakeModel(fail_on_cast=True)
    img = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="simulated partial cast failure"):
        ImageUpscaleWithModel.execute(model1, img)
    assert model1.to_calls == [torch.float16, torch.float32]
    assert model1.dtype == torch.float32

    # Case 2: input transfer to device fails after cast -> finally restores original dtype
    model2 = _FakeModel(fail_on_cast=False)
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *args, **kwargs: (_ for _ in ()).throw(RuntimeError("simulated input OOM")),
    )
    with pytest.raises(RuntimeError, match="simulated input OOM"):
        ImageUpscaleWithModel.execute(model2, img)
    assert model2.to_calls == [torch.float16, torch.float32]
    assert model2.dtype == torch.float32
