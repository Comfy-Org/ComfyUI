import pytest
import torch

from comfy_extras.nodes_custom_sampler import SplitSigmasDenoise


@pytest.mark.parametrize("denoise", [0.0, 0.05, 0.1, 0.5, 0.9, 1.0])
def test_split_sigmas_denoise_halves_meet_and_cover_schedule(denoise):
    sigmas = torch.tensor([10.0, 8.0, 6.0, 4.0, 2.0, 0.0])
    high, low = SplitSigmasDenoise.execute(sigmas, denoise).result
    assert len(low) == round(5 * denoise) + 1
    assert high[-1] == low[0]
    assert torch.equal(torch.cat((high, low[1:])), sigmas)
