import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.ldm.mmaudio.vae.distributions import DiagonalGaussianDistribution
from comfy.ldm.mmaudio.vae.vae import VAE


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sample_uses_generator_without_changing_global_rng(dtype):
    posterior = DiagonalGaussianDistribution(torch.ones(1, 4, 8, dtype=dtype))
    rng = torch.Generator().manual_seed(42)
    global_state = torch.get_rng_state()

    first = posterior.sample(rng)
    second = posterior.sample(rng)
    repeated = posterior.sample(torch.Generator().manual_seed(42))

    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert not torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), global_state)
    assert first.shape == posterior.mean.shape
    assert first.dtype == dtype
    assert first.device == posterior.mean.device


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sample_with_no_generator_uses_global_rng(dtype):
    posterior = DiagonalGaussianDistribution(torch.ones(1, 4, 8, dtype=dtype))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        first = posterior.sample()
        second = posterior.sample()
        torch.manual_seed(42)
        explicit_none = posterior.sample(None)

    torch.testing.assert_close(first, explicit_none, rtol=0, atol=0)
    assert not torch.equal(first, second)


@pytest.mark.parametrize("sample_posterior", [True, False])
def test_vae_forward(sample_posterior):
    model = VAE(data_dim=80, embed_dim=2, hidden_dim=4)
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter, 0.01)
    inputs = torch.zeros(1, 80, 8)

    decoded, posterior = model(inputs, sample_posterior=sample_posterior)

    assert decoded.shape == inputs.shape
    assert torch.isfinite(decoded).all()
    assert isinstance(posterior, DiagonalGaussianDistribution)
