import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops  # noqa: E402
from comfy.text_encoders.qwen35 import Qwen35VisionPatchEmbed  # noqa: E402

CONFIG = {"patch_size": 4, "temporal_patch_size": 2, "in_channels": 3, "hidden_size": 8}


def _embed(dtype):
    torch.manual_seed(0)
    embed = Qwen35VisionPatchEmbed(CONFIG, dtype=dtype, ops=comfy.ops.manual_cast)
    for p in embed.parameters():
        p.data = torch.randn_like(p)
    return embed


def _reference(embed, x):
    x = x.view(-1, 3, 2, 4, 4)
    return F.conv3d(x, embed.proj.weight, embed.proj.bias, stride=(2, 4, 4)).view(-1, 8)


@pytest.fixture
def count_addmm(monkeypatch):
    calls = []
    real = torch.addmm

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(torch, "addmm", counting)
    return calls


def test_gemm_path_matches_conv3d_without_cudnn(monkeypatch, count_addmm):
    monkeypatch.setattr(torch.backends.cudnn, "enabled", False)
    embed = _embed(torch.float32)
    x = torch.randn(5, 3 * 2 * 4 * 4)
    out = embed(x)
    assert count_addmm
    assert out.shape == (5, 8)
    torch.testing.assert_close(out, _reference(embed, x), rtol=1e-5, atol=1e-5)


def test_conv3d_is_kept_with_cudnn(monkeypatch, count_addmm):
    monkeypatch.setattr(torch.backends.cudnn, "enabled", True)
    embed = _embed(torch.float32)
    x = torch.randn(5, 3 * 2 * 4 * 4)
    assert torch.equal(embed(x), _reference(embed, x))
    assert not count_addmm


def test_gemm_path_follows_the_input_dtype(monkeypatch, count_addmm):
    monkeypatch.setattr(torch.backends.cudnn, "enabled", False)
    embed = _embed(torch.float32)
    x = torch.randn(5, 3 * 2 * 4 * 4).to(torch.bfloat16)
    out = embed(x)
    assert out.dtype == torch.bfloat16
    assert count_addmm


def test_gemm_path_backpropagates(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "enabled", False)
    embed = _embed(torch.float32)
    x = torch.randn(5, 3 * 2 * 4 * 4, requires_grad=True)
    embed(x).sum().backward()
    assert x.grad is not None
