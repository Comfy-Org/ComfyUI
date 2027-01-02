import pytest
import torch

from comfy_extras.nodes_rebatch import LatentRebatch


@pytest.mark.parametrize("sample_shape, mask_shape", [
    ((4, 4, 2, 2), (2, 1, 16, 16)),
    ((4, 128, 4, 4, 4), (2, 1, 4, 1, 1)),
])
def test_latent_rebatch_repeats_noise_masks_before_splitting(sample_shape, mask_shape):
    samples = torch.randn(sample_shape)
    masks = torch.rand(mask_shape)

    batches, = LatentRebatch.execute([{"samples": samples, "noise_mask": masks}], [3])

    assert [batch["batch_index"] for batch in batches] == [[0, 1, 2], [3]]
    assert torch.equal(batches[0]["noise_mask"], masks[[0, 1, 0]])
    assert torch.equal(batches[1]["noise_mask"], masks[1:])


def test_latent_rebatch_combines_repeated_image_mask_with_unmasked_latent():
    samples = torch.zeros(2, 4, 2, 2)
    mask = torch.zeros(1, 16, 16)
    latents = [{"samples": samples, "noise_mask": mask}, {"samples": samples[:1]}]

    batches, = LatentRebatch.execute(latents, [3])

    expected = torch.stack([mask, mask, torch.ones_like(mask)])
    assert torch.equal(batches[0]["noise_mask"], expected)
