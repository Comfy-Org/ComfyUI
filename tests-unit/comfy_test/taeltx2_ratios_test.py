import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.sd
import comfy.taesd.taehv

def _deterministic_state_dict(model):
    # comfy.ops layers skip weight init (torch.empty); use fixed values so results are reproducible.
    g = torch.Generator().manual_seed(0)
    return {k: (torch.randn(v.shape, generator=g) * 0.05).to(v.dtype) if v.is_floating_point() else v for k, v in model.state_dict().items()}


def test_taeltx2_ratios_match_the_model():

    # taeltx_2 architecture (128 latent channels) with random weights.
    vae = comfy.sd.VAE(sd=_deterministic_state_dict(comfy.taesd.taehv.TAEHV(latent_channels=128)))
    latent = torch.randn(1, 128, 3, 4, 4)
    with torch.inference_mode():
        full = vae.decode(latent)
        tiled = vae.decode_tiled(latent, tile_x=2, tile_y=2, overlap=1, tile_t=3, overlap_t=1)
        assert full.shape[-4:-1] == (vae.upscale_ratio[0](3), 4 * vae.upscale_ratio[1], 4 * vae.upscale_ratio[2])
        assert tiled.shape == full.shape
        encoded = vae.encode(torch.rand(17, 128, 128, 3))
        assert encoded.shape[2:] == (vae.downscale_ratio[0](17), 4, 4)


def test_taeltx2_encode_keeps_every_frame_of_5d_input():
    vae = comfy.sd.VAE(sd=_deterministic_state_dict(comfy.taesd.taehv.TAEHV(latent_channels=128)))
    clip = torch.rand(17, 70, 64, 3)  # 70 is not a multiple of 32, so the height is still cropped
    for v in (vae, vae.clone()):
        with torch.inference_mode():
            expected = v.encode(clip)
            assert expected.shape[2:] == (3, 2, 2)
            assert torch.equal(v.encode(clip.unsqueeze(0)), expected)
            assert v.encode_tiled(clip.unsqueeze(0)).shape == expected.shape
