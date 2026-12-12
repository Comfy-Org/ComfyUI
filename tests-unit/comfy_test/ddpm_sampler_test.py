from types import SimpleNamespace

import torch

import comfy.model_sampling
from comfy.k_diffusion import sampling


class FlowModelSampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    pass


class GaussianFlowDenoiser:
    """Exact denoiser for x_0 ~ N(mean, std^2) under x_t = (1 - t) * x_0 + t * noise."""

    def __init__(self, mean, std):
        self.mean = mean
        self.var = std ** 2
        model_sampling = FlowModelSampling()
        self.inner_model = SimpleNamespace(
            inner_model=SimpleNamespace(model_sampling=model_sampling),
            model_patcher=SimpleNamespace(get_model_object=lambda name: model_sampling),
        )

    def __call__(self, x, sigma, **kwargs):
        t = sigma.view(-1, *([1] * (x.ndim - 1)))
        a = 1 - t
        return self.mean + a * self.var / (a * a * self.var + t * t) * (x - a * self.mean)


def test_ddpm_flow_step_matches_posterior_mean():
    model = GaussianFlowDenoiser(0.5, 0.3)
    x = torch.linspace(-2, 2, 9, dtype=torch.float64).view(9, 1)
    t, s = 0.6, 0.35
    sigmas = torch.tensor([t, s], dtype=torch.float64)
    out = sampling.sample_ddpm(model, x, sigmas, disable=True, noise_sampler=lambda *args: torch.zeros_like(x))

    # q(x_s | x_t, x_0) for x_t = alpha_t x_0 + sigma_t eps (Kingma et al. 2021, Eq. 33)
    x0 = model(x, torch.full((9,), t, dtype=torch.float64))
    alpha_ts = (1 - t) / (1 - s)
    var_ts = t ** 2 - alpha_ts ** 2 * s ** 2
    expected = alpha_ts * s ** 2 / t ** 2 * x + (1 - s) * var_ts / t ** 2 * x0
    torch.testing.assert_close(out, expected)


def test_ddpm_flow_samples_target_distribution():
    torch.manual_seed(0)
    model = GaussianFlowDenoiser(0.5, 0.3)
    x = torch.randn(20000, 1, dtype=torch.float64)
    sigmas = torch.linspace(1, 0, 41, dtype=torch.float64)
    out = sampling.sample_ddpm(model, x, sigmas, disable=True)
    assert abs(out.mean().item() - 0.5) < 0.01
    assert abs(out.std().item() - 0.3) < 0.04
