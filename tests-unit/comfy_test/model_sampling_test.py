import pytest
import torch

from comfy.model_sampling import ModelSamplingDiscrete


def test_discrete_sigma_clamps_timesteps():
    sampling = ModelSamplingDiscrete()
    timesteps = torch.tensor([[-1, 0], [999, 1000]])
    sigmas = sampling.sigma(timesteps)

    assert sigmas.shape == timesteps.shape
    assert sigmas.dtype == torch.float32
    assert sigmas.device == timesteps.device
    torch.testing.assert_close(sigmas, sampling.sigmas[torch.tensor([[0, 0], [999, 999]])])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA sampling buffers")
@pytest.mark.parametrize("steps,sgm", [(25, False), (20, True)])
def test_discrete_sigma_unchanged_after_model_load(steps, sgm):
    sampling = ModelSamplingDiscrete()
    # normal and sgm_uniform query individual CPU timesteps.
    timesteps = torch.linspace(999, 0, steps + int(sgm))[:steps]

    def schedule():
        return torch.stack([sampling.sigma(t) for t in timesteps])

    cold = schedule()
    sampling.cuda()
    torch.testing.assert_close(schedule(), cold, rtol=0, atol=0)
