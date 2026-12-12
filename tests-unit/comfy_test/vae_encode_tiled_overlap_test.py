import pytest
import torch

import comfy.sd
import comfy.taesd.taesd
import nodes

def _deterministic_state_dict(model):
    # comfy.ops layers skip weight init (torch.empty); use fixed values so results are reproducible.
    g = torch.Generator().manual_seed(0)
    return {k: (torch.randn(v.shape, generator=g) * 0.05).to(v.dtype) if v.is_floating_point() else v for k, v in model.state_dict().items()}


@pytest.fixture(scope="module")
def vae():

    # TAESD architecture with random weights: only the tiling arithmetic matters here.
    return comfy.sd.VAE(sd=_deterministic_state_dict(comfy.taesd.taesd.TAESD(latent_channels=4)))


@pytest.mark.parametrize("tile_size,overlap", [(512, 64), (512, 256), (512, 320), (128, 64), (128, 96)])
def test_vae_encode_tiled_accepts_every_allowed_overlap(vae, tile_size, overlap):
    pixels = torch.rand(1, 256, 256, 3)
    with torch.inference_mode():
        latent = nodes.VAEEncodeTiled().encode(vae, pixels, tile_size, overlap)[0]["samples"]
    assert latent.shape == (1, 4, 32, 32)
    assert not latent.isnan().any()


def test_encode_tiled_api_clamps_overlap(vae):
    pixels = torch.rand(1, 256, 256, 3)
    with torch.inference_mode():
        latent = vae.encode_tiled(pixels, tile_x=128, tile_y=128, overlap=96)
    assert not latent.isnan().any()
