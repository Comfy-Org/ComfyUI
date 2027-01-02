import pytest
import torch

import comfy.sd
import comfy.taesd.taehv
import nodes

def _deterministic_state_dict(model):
    # comfy.ops layers skip weight init (torch.empty); use fixed values so results are reproducible.
    g = torch.Generator().manual_seed(0)
    return {k: (torch.randn(v.shape, generator=g) * 0.05).to(v.dtype) if v.is_floating_point() else v for k, v in model.state_dict().items()}


@pytest.fixture(scope="module")
def vae():

    # taeh3 architecture (24 latent channels) with random weights: only tile placement matters.
    return comfy.sd.VAE(sd=_deterministic_state_dict(comfy.taesd.taehv.TAEHV(latent_channels=24)))


def test_taeh3_tiled_decode_matches_decode(vae):
    latent = torch.randn(1, 24, 27, 4, 4)
    with torch.inference_mode():
        full = vae.decode(latent).reshape(-1, 64, 64, 3)
        tiled = nodes.VAEDecodeTiled().decode(vae, {"samples": latent}, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)[0]
    tiled = tiled.reshape(-1, 64, 64, 3)
    assert tiled.shape == full.shape
    assert not tiled.isnan().any()
    torch.testing.assert_close(tiled, full, atol=1e-3, rtol=0)


def test_taeh3_tiled_encode_has_no_nan(vae):
    pixels = torch.rand(90, 64, 64, 3)
    with torch.inference_mode():
        latent = nodes.VAEEncodeTiled().encode(vae, pixels, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)[0]["samples"]
        full = vae.encode(pixels)
    assert latent.shape == full.shape
    assert not latent.isnan().any()
    torch.testing.assert_close(latent, full, atol=1e-3, rtol=0)


def test_taeh3_memory_estimate_keeps_full_temporal_extent(vae):
    # Tiled decode/encode of taeh3 always runs over the whole clip, so the per-tile estimate must not shrink time.
    shape = (1, 24, 502, 64, 64)
    assert vae._tile_bounded_shape(shape, 32, 32, 16) == (1, 24, 502, 32, 32)
