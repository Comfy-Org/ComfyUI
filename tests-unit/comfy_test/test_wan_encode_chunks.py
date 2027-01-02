from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.sd
from comfy.ldm.wan.vae import WanVAE


class RecordingEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, chunk, feat_cache, feat_idx, final=False):
        assert feat_idx == [0]
        self.calls.append((chunk.shape[2], final))
        # Temporal downsampling can defer output until the next call.
        if len(self.calls) % 2 == 0:
            return None
        return chunk[:, :, :1]


def make_model():
    model = WanVAE.__new__(WanVAE)
    torch.nn.Module.__init__(model)
    model.encoder = RecordingEncoder()
    model.conv1 = lambda x: torch.cat((x, x), dim=1)
    return model


@pytest.mark.parametrize("frames", [1, 4, 5, 10, 17])
def test_preparation_matches_full_clip(frames):
    raw = (
        torch.arange(2 * frames * 4 * 4 * 3)
        .reshape(2, frames, 4, 4, 3)
        .movedim(-1, 1)
        .float()
    )
    original = raw.clone()
    model = make_model()
    sizes = []

    def prepare(x):
        sizes.append(x.shape[2])
        return (x * 2 - 1).to(torch.bfloat16)

    expected = model.encode(prepare(raw))
    expected_calls = list(model.encoder.calls)
    model.encoder.calls.clear()
    sizes.clear()
    actual = model.encode(raw, prepare_chunk=prepare)
    assert sizes == [1] + [2] * (2 * ((frames - 1) // 4))
    assert model.encoder.calls == expected_calls
    assert model.encoder.calls[-1][1] == (frames >= 5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(raw, original, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CPU to CUDA transfer")
@pytest.mark.parametrize(
    "frames,expected", [(1, [1]), (5, [1, 2, 2]), (10, [1, 2, 2, 2, 2])]
)
def test_wan_cpu_video_preprocessing(monkeypatch, frames, expected):
    vae = comfy.sd.VAE.__new__(comfy.sd.VAE)
    vae.first_stage_model = make_model()
    vae.device = torch.device("cuda")
    vae.output_device = torch.device("cpu")
    vae.vae_dtype = torch.bfloat16
    vae.patcher = SimpleNamespace(get_free_memory=lambda device: 1024)
    vae.memory_used_encode = lambda shape, dtype: 1
    vae.disable_offload = vae.not_video = vae.crop_input = False
    vae.output_channels = vae.latent_dim = 3
    vae.format_encoded = None
    vae.downscale_ratio = 8
    vae.seamless_tiling = (False, False)
    sizes = []

    def normalize(x):
        assert x.device.type == "cpu"
        sizes.append(x.shape[2])
        return x * 2 - 1

    vae.process_input = normalize
    monkeypatch.setattr(
        comfy.sd.model_management, "load_models_gpu", lambda *a, **kw: None
    )
    pixels = torch.rand(frames, 8, 8, 3)
    result = vae.encode(pixels)
    assert sizes == expected
    assert result.shape == (1, 3, (frames + 3) // 4, 8, 8)


def test_no_prefix_copies_in_temporal_order(monkeypatch):
    model = make_model()
    joins = []
    original = torch.cat

    def recording_cat(tensors, dim=0):
        if dim == 2:
            joins.append(len(tensors))
        return original(tensors, dim=dim)

    monkeypatch.setattr(torch, "cat", recording_cat)
    x = torch.arange(17).view(1, 1, 17, 1, 1)
    result = model.encode(x, prepare_chunk=lambda t: t.clone())
    assert result.flatten().tolist() == [0, 3, 7, 11, 15]
    assert joins == []


def test_rejects_incomplete_output():
    model = make_model()
    original = model.encoder.forward

    def truncated(*args, **kwargs):
        result = original(*args, **kwargs)
        return None if kwargs.get("final") else result

    model.encoder.forward = truncated
    with pytest.raises(RuntimeError, match="temporal output length"):
        model.encode(torch.zeros(1, 3, 5, 2, 2), prepare_chunk=lambda t: t)
