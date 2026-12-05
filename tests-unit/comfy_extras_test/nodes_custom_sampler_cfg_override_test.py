import logging

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True
args.disable_xformers = True
args.use_pytorch_cross_attention = True

import comfy.model_patcher
import comfy.samplers
import comfy.supported_models
from comfy_extras import nodes_custom_sampler as ncs

UNET_CONFIG = {
    "use_checkpoint": False, "image_size": 32, "out_channels": 4, "use_spatial_transformer": True,
    "legacy": False, "adm_in_channels": None, "in_channels": 4, "model_channels": 32, "num_res_blocks": 1,
    "transformer_depth": [1, 1], "transformer_depth_output": [1, 1, 1, 1], "channel_mult": [1, 2],
    "transformer_depth_middle": 1, "use_linear_in_transformer": False, "context_dim": 64, "num_heads": 2,
    "num_head_channels": -1,
}


def _tiny_model(seed):
    torch.manual_seed(seed)
    model = comfy.supported_models.SD15(dict(UNET_CONFIG)).get_model({})
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    model.eval()
    dev = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=dev, offload_device=dev)


@pytest.fixture(scope="module")
def setup():
    m1, m2 = _tiny_model(1), _tiny_model(2)
    torch.manual_seed(10)
    conds = [[[torch.randn(1, 77, 64), {}]] for _ in range(3)]
    return m1, m2, conds


def _run(guider, model):
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "normal", 3).cpu()
    latent = {"samples": torch.zeros(1, 4, 8, 8)}
    out = ncs.SamplerCustomAdvanced.execute(ncs.Noise_RandomNoise(42), guider, comfy.samplers.sampler_object("euler"), sigmas, latent)
    return out[0]["samples"].clone()


def test_cfg_override_raises_cfg_on_dual_model_guider_at_base_cfg_1(setup):
    m1, m2, (pos, _, neg) = setup
    calls = []
    hook = m2.model.diffusion_model.register_forward_pre_hook(lambda mod, a: calls.append(1))
    try:
        overridden = ncs.CFGOverride.execute(m1, 4.0, 0.0, 1.0)[0]
        guider = ncs.DualModelGuider.execute(overridden, pos, 1.0, model_negative=m2, negative=neg)[0]
        out_override = _run(guider, m1)
        assert len(calls) > 0, "negative model was never run"

        reference = ncs.DualModelGuider.execute(m1, pos, 4.0, model_negative=m2, negative=neg)[0]
        out_reference = _run(reference, m1)
        assert torch.equal(out_override, out_reference)
    finally:
        hook.remove()


def test_dual_model_guider_at_cfg_1_still_skips_negative_model(setup):
    m1, m2, (pos, _, neg) = setup
    calls = []
    hook = m2.model.diffusion_model.register_forward_pre_hook(lambda mod, a: calls.append(1))
    try:
        overridden = ncs.CFGOverride.execute(m1, 1.0, 0.0, 1.0)[0]
        guider = ncs.DualModelGuider.execute(overridden, pos, 1.0, model_negative=m2, negative=neg)[0]
        _run(guider, m1)
        assert calls == []
    finally:
        hook.remove()


def test_cfg_override_on_dual_cfg_guider_warns(setup, caplog):
    m1, _, (pos, mid, neg) = setup
    overridden = ncs.CFGOverride.execute(m1, 7.0, 0.0, 1.0)[0]
    guider = ncs.DualCFGGuider.execute(overridden, pos, mid, neg, 3.0, 5.0, "regular")[0]
    for _ in range(2):  # the same guider sampled twice warns once per run
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _run(guider, m1)
        messages = [r.getMessage() for r in caplog.records if "CFG Override has no effect on Dual CFG Guider" in r.getMessage()]
        assert len(messages) == 1
