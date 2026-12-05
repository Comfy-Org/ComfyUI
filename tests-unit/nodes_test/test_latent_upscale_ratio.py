import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.latent_formats
import comfy.sample
import latent_preview
import nodes


def _upscale(latent, width, height):
    return nodes.LatentUpscale().upscale(latent, "nearest-exact", width, height, "disabled")[0]["samples"]


def test_latent_upscale_8x_latent_unchanged():
    out = _upscale(nodes.EmptyLatentImage().generate(1024, 1024)[0], 2048, 2048)
    assert tuple(out.shape) == (1, 4, 256, 256)
    # No ratio key: keeps the historical 8x behaviour.
    out = _upscale({"samples": torch.zeros(1, 4, 128, 128)}, 2048, 1024)
    assert tuple(out.shape) == (1, 4, 128, 256)


@pytest.mark.parametrize("ratio", [16, 32])
def test_latent_upscale_uses_downscale_ratio_spacial(ratio):
    latent = {"samples": torch.zeros(1, 128, 1024 // ratio, 1024 // ratio), "downscale_ratio_spacial": ratio}
    out = _upscale(latent, 2048, 1536)
    assert tuple(out.shape) == (1, 128, 1536 // ratio, 2048 // ratio)


def test_latent_upscale_uses_ratio_on_3d_latent():
    latent = {"samples": torch.zeros(1, 128, 2, 16, 24), "downscale_ratio_spacial": 32}
    out = _upscale(latent, 1536, 1024)
    assert tuple(out.shape) == (1, 128, 2, 32, 48)


class _FakeModel:
    def __init__(self, latent_format):
        self.latent_format = latent_format

    def get_model_object(self, name):
        assert name == "latent_format"
        return self.latent_format


def test_ksampler_output_records_model_ratio(monkeypatch):
    monkeypatch.setattr(latent_preview, "prepare_callback", lambda *a, **k: None)
    monkeypatch.setattr(comfy.sample, "sample", lambda model, noise, *a, **k: torch.ones_like(noise))
    model = _FakeModel(comfy.latent_formats.Flux2())
    empty = nodes.EmptyLatentImage().generate(1024, 1024)[0]  # built at 8x, resized to 16x by the sampler
    sampled = nodes.common_ksampler(model, 0, 1, 1.0, "euler", "normal", [], [], empty)[0]
    assert tuple(sampled["samples"].shape) == (1, 128, 64, 64)
    assert sampled["downscale_ratio_spacial"] == 16
    # Hires-fix: 2048 px requested -> 2048 px decoded (128 latent px * 16).
    assert tuple(_upscale(sampled, 2048, 2048).shape) == (1, 128, 128, 128)


class _FakeInner:
    def process_latent_out(self, x):
        return x


def test_sampler_custom_denoised_output_records_model_ratio(monkeypatch):
    from comfy_extras.nodes_custom_sampler import SamplerCustom

    def prepare_callback(model, steps, x0_output):
        x0_output["x0"] = torch.zeros(1, 4, 128, 128)

    monkeypatch.setattr(latent_preview, "prepare_callback", prepare_callback)
    monkeypatch.setattr(comfy.sample, "sample_custom", lambda model, noise, *a, **k: torch.ones_like(noise))
    model = _FakeModel(comfy.latent_formats.SD15())
    model.model = _FakeInner()
    # An empty 1024 px latent built at 16x, resized by the sampler to the 8x model's grid.
    empty = {"samples": torch.zeros(1, 128, 64, 64), "downscale_ratio_spacial": 16}
    out, denoised = SamplerCustom.execute(model, False, 0, 1.0, [], [], None, torch.tensor([1.0, 0.0]), empty).result
    assert tuple(out["samples"].shape) == (1, 4, 128, 128)
    assert out["downscale_ratio_spacial"] == 8
    assert denoised["downscale_ratio_spacial"] == 8
    assert tuple(_upscale(denoised, 1024, 1024).shape) == (1, 4, 128, 128)
