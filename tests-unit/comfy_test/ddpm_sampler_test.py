from types import SimpleNamespace

import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_base  # noqa: E402
import comfy.model_sampling  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy.k_diffusion import sampling  # noqa: E402


class FlowModelSampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    pass


def wrap_model_sampling(model_sampling):
    return SimpleNamespace(
        inner_model=SimpleNamespace(model_sampling=model_sampling),
        model_patcher=SimpleNamespace(get_model_object=lambda name: model_sampling),
    )


class GaussianFlowDenoiser:
    """Exact denoiser for x_0 ~ N(mean, std^2) under x_t = (1 - t) * x_0 + t * noise."""

    def __init__(self, mean, std):
        self.mean = mean
        self.var = std ** 2
        self.inner_model = wrap_model_sampling(FlowModelSampling())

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


def test_ddpm_equal_flow_sigmas_is_identity_step():
    model = GaussianFlowDenoiser(0.5, 0.3)
    x = torch.randn(8, 1, dtype=torch.float64)
    # the simple scheduler repeats sigma 1 when steps exceed the flow table length
    sigmas = comfy.samplers.simple_scheduler(FlowModelSampling(), 1001)[:2].double()
    assert sigmas.tolist() == [1.0, 1.0]
    out = sampling.sample_ddpm(model, x, sigmas, disable=True)
    torch.testing.assert_close(out, x)


def test_ddpm_discrete_const_uses_generic_step():
    # IMG_TO_IMG_FLOW models (e.g. WAN21_FlowRVS) combine CONST with the discrete VP schedule
    model_sampling = comfy.model_base.model_sampling(SimpleNamespace(sampling_settings={}), comfy.model_base.ModelType.IMG_TO_IMG_FLOW)
    sigmas = comfy.samplers.simple_scheduler(model_sampling, 20)
    assert sigmas[0] > 1
    model = lambda x, sigma, **kwargs: 0.5 * x
    model.inner_model = wrap_model_sampling(model_sampling)
    x = torch.randn(8, 1) * sigmas[0]
    noise = torch.randn(len(sigmas), 8, 1)
    noise_sampler = lambda sigma, sigma_next: noise[(sigmas == sigma).nonzero()[0, 0]]
    out = sampling.sample_ddpm(model, x, sigmas, disable=True, noise_sampler=noise_sampler)
    expected = sampling.generic_step_sampler(model, x, sigmas, disable=True, noise_sampler=noise_sampler, step_function=sampling.DDPMSampler_step)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected)
