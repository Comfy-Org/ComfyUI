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
