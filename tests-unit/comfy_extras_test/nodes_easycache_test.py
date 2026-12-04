import logging
from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.k_diffusion.sampling import sample_euler, sample_heun
from comfy_extras import nodes_easycache as cache


@pytest.mark.parametrize("sampler, evaluations", [(sample_euler, 8), (sample_heun, 15)])
@pytest.mark.parametrize("holder_type", [cache.EasyCacheHolder, cache.LazyCacheHolder])
@pytest.mark.parametrize("end_percent", [0.0, 1.0])
def test_cache_reports_model_evaluations(caplog, sampler, evaluations, holder_type, end_percent):
    holder = holder_type(3.0, 0.0, end_percent, subsample_factor=1, offload_cache_diff=False)
    guider = Mock()
    guider.model_options = {"transformer_options": {"easycache": holder}}
    guider.model_patcher.model.model_sampling.percent_to_sigma.side_effect = lambda p: 1 - p
    compute = Mock(side_effect=lambda x, *_: x * 0.8 + 0.01)

    def evaluate(x, sigma):
        options = guider.model_options
        if holder_type is cache.LazyCacheHolder:
            return cache.lazycache_predict_noise_wrapper(compute, x, sigma, options)

        def evaluate_conditions(options):
            # Each separately evaluated conditioning costs one diffusion forward.
            outputs = []
            for cond_id in ("positive", "negative"):
                transformer_options = dict(options["transformer_options"], sigmas=sigma, uuids=[cond_id])
                outputs.append(cache.easycache_forward_wrapper(compute, x.clone(), transformer_options))
            return torch.stack(outputs).mean(dim=0)

        return cache.easycache_calc_cond_batch_wrapper(evaluate_conditions, options)

    def sample(noise, latent, sampler_fn, sigmas):
        return sampler_fn(evaluate, noise, sigmas, disable=True)

    sample.class_obj = guider
    with caplog.at_level(logging.INFO):
        cache.easycache_sample_wrapper(sample, torch.ones(1, 4, 2, 2), None, sampler, torch.linspace(1, 0, 9))

    forwards_per_evaluation = 2 if holder_type is cache.EasyCacheHolder else 1
    total = evaluations * forwards_per_evaluation
    skipped = total - compute.call_count
    if end_percent == 0:
        assert skipped == 0
    else:
        assert 0 < skipped < total
    assert f"{holder.name} - skipped {skipped}/{total} model evaluations." in caplog.messages
