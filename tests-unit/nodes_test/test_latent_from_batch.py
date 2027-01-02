import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import nodes  # noqa: E402


@pytest.mark.parametrize("spatial", [(4, 4), (3, 4, 4)])
def test_latent_from_batch_repeats_noise_masks_before_slicing(spatial):
    samples = torch.randn(3, 4, *spatial)
    masks = torch.stack([torch.zeros(1, *spatial), torch.ones(1, *spatial)])
    latent = {"samples": samples, "noise_mask": masks}

    out, = nodes.LatentFromBatch().frombatch(latent, batch_index=-2, length=2)

    assert torch.equal(out["samples"], samples[1:])
    assert torch.equal(out["noise_mask"], masks[[1, 0]])


@pytest.mark.parametrize("mask_count", [1, 3, 4])
def test_latent_from_batch_outputs_do_not_share_storage_with_inputs(mask_count):
    samples = torch.zeros(3, 4, 2, 4, 4)
    masks = torch.ones(mask_count, 1, 2, 4, 4)
    latent = {"samples": samples, "noise_mask": masks}

    out, = nodes.LatentFromBatch().frombatch(latent, batch_index=1, length=2)
    assert out["samples"].shape[0] == 2
    assert out["noise_mask"].shape[0] == (1 if mask_count == 1 else 2)

    out["samples"].fill_(1)
    out["noise_mask"].zero_()
    assert torch.equal(samples, torch.zeros_like(samples))
    assert torch.equal(masks, torch.ones_like(masks))
