"""Partial denoise must not lose a step when steps/denoise is an exact integer
that floating point lands just below (e.g. 17 / 0.68 == 24.999999999999996)."""
import pytest

import comfy.model_sampling
import comfy.samplers
from comfy_extras.nodes_custom_sampler import BasicScheduler


class _ModelSampling(comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS):
    pass


_MS = _ModelSampling()


class _FakeModel:
    def get_model_object(self, name):
        return _MS


def _expected(steps, total):
    return comfy.samplers.calculate_sigmas(_MS, "normal", total)[-(steps + 1):]


def _ksampler_sigmas(steps, denoise):
    ks = comfy.samplers.KSampler.__new__(comfy.samplers.KSampler)
    ks.device = "cpu"
    ks.calculate_sigmas = lambda st: comfy.samplers.calculate_sigmas(_MS, "normal", st)
    ks.set_steps(steps, denoise)
    return ks.sigmas


# (steps, denoise, intended total steps)
CASES = [
    (17, 0.68, 25),  # 17 / 0.68 == 24.999999999999996
    (14, 0.56, 25),
    (7, 0.07, 100),  # 7 / 0.07 == 99.99999999999999
    (20, 0.4, 50),   # already exact
    (20, 0.7, 28),   # non-integer ratio 28.57 keeps flooring
]


@pytest.mark.parametrize("steps,denoise,total", CASES)
def test_basic_scheduler_exact_ratio(steps, denoise, total):
    sigmas = BasicScheduler.execute(_FakeModel(), "normal", steps, denoise)[0]
    assert len(sigmas) == steps + 1
    assert sigmas[0].item() == pytest.approx(_expected(steps, total)[0].item())


@pytest.mark.parametrize("steps,denoise,total", CASES)
def test_ksampler_set_steps_exact_ratio(steps, denoise, total):
    sigmas = _ksampler_sigmas(steps, denoise)
    assert len(sigmas) == steps + 1
    assert sigmas[0].item() == pytest.approx(_expected(steps, total)[0].item())


def test_no_exact_ratio_is_truncated():
    for steps in range(1, 101):
        for d in range(1, 100):
            if (steps * 100) % d == 0:
                assert comfy.samplers.partial_denoise_total_steps(steps, d / 100) == steps * 100 // d
