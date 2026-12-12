import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.utils  # noqa: E402
# nodes_post_processing first: it and nodes_latent import each other
from comfy_extras.nodes_post_processing import batch_latents  # noqa: E402
from comfy_extras.nodes_latent import LatentBatch  # noqa: E402


def latent(value, mask=None, batch=1):
    out = {"samples": torch.full((batch, 4, 8, 8), float(value))}
    if mask is not None:
        out["noise_mask"] = torch.full((1, 1, 64, 64), float(mask))
    return out


def per_item_mask(out):
    return comfy.utils.repeat_to_batch_size(out["noise_mask"], out["samples"].shape[0])


def test_unmasked_input_after_masked_input_is_fully_denoised():
    out = batch_latents([latent(0, mask=0.0), latent(1)])
    mask = per_item_mask(out)
    assert out["noise_mask"].shape[0] == 2
    assert torch.all(mask[0] == 0.0)
    assert torch.all(mask[1] == 1.0)


def test_masked_input_after_unmasked_input_keeps_its_mask():
    out = batch_latents([latent(1), latent(0, mask=0.0)])
    assert "noise_mask" in out
    mask = per_item_mask(out)
    assert torch.all(mask[0] == 1.0)
    assert torch.all(mask[1] == 0.0)


def test_each_input_keeps_its_own_mask_and_batch_size():
    a = latent(0, mask=0.0, batch=2)
    c = latent(0, mask=1.0)
    c["noise_mask"] = torch.ones((1, 1, 32, 32))  # different mask size
    out = batch_latents([a, c])
    assert out["samples"].shape[0] == 3
    assert out["noise_mask"].shape == (3, 1, 64, 64)
    assert torch.all(out["noise_mask"][:2] == 0.0)
    assert torch.all(out["noise_mask"][2] == 1.0)


def test_no_masks_means_no_noise_mask_key():
    out = batch_latents([latent(0), latent(1)])
    assert "noise_mask" not in out
    assert out["batch_index"] == [0, 0]


def test_deprecated_latent_batch_node_matches():
    out = LatentBatch.execute(latent(0, mask=0.0), latent(1)).result[0]
    mask = per_item_mask(out)
    assert torch.all(mask[0] == 0.0)
    assert torch.all(mask[1] == 1.0)
    out = LatentBatch.execute(latent(1), latent(0, mask=0.0)).result[0]
    mask = per_item_mask(out)
    assert torch.all(mask[0] == 1.0)
    assert torch.all(mask[1] == 0.0)


def test_frame_stacked_mask_on_video_latent_keeps_every_frame():
    frames = torch.tensor([0.0, 1.0, 1.0]).reshape(3, 1, 1, 1).expand(3, 1, 4, 4)  # [T, 1, H, W], as SetLatentNoiseMask stores it
    video = {"samples": torch.zeros(1, 16, 3, 4, 4), "noise_mask": frames}
    for out in (batch_latents([video]), batch_latents([video, {"samples": torch.zeros(1, 16, 3, 4, 4)}])):
        mask = comfy.utils.reshape_mask(out["noise_mask"], out["samples"].shape)
        assert torch.equal(mask[0, 0, :, 0, 0], torch.tensor([0.0, 1.0, 1.0]))
    two = batch_latents([video, {"samples": torch.zeros(1, 16, 3, 4, 4)}])
    assert torch.equal(comfy.utils.reshape_mask(two["noise_mask"], two["samples"].shape)[1], torch.ones(16, 3, 4, 4))
