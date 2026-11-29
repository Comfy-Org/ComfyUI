from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.ldm.krea2.model import SingleStreamDiT
from comfy.ldm.modules.attention import ComfyAttention, attention_pytorch
from comfy.model_base import BaseModel, Krea2, Krea2TextCondition


def test_text_preparation_follows_condition_batching():
    x = torch.randn(1, 3, 8)
    prepare = Mock(side_effect=lambda x: x.sum(dim=-1, keepdim=True))
    model = SimpleNamespace(preprocess_text_embeds=prepare, has_text_hooks=lambda: False)
    cond = Krea2TextCondition(x, model, x.device, x.dtype)
    other = cond._copy_with(x + 1)
    assert cond.can_concat(other)
    assert cond.concat([other]) is None
    assert cond.process_cond(batch_size=2).concat([]) is None
    prepare.assert_not_called()
    result = cond.process_cond(batch_size=1).concat([])
    torch.testing.assert_close(result, prepare.side_effect(x), rtol=0, atol=0)
    assert cond.concat([]) is result
    assert prepare.call_count == 1
    torch.testing.assert_close(other.concat([]), prepare.side_effect(x + 1))
    assert prepare.call_count == 2


@pytest.mark.parametrize("mode", [
    "plain", "training", "hook", "control", "wrapper", "batch", "multigpu",
    "torch_hook", "root_hook", "root_pre_hook", "txtmlp", "txtmlp.0",
])
def test_text_preparation_eligibility(monkeypatch, mode):
    model = Krea2.__new__(Krea2)
    torch.nn.Module.__init__(model)
    patcher = SimpleNamespace(
        model_options={"transformer_options": {}}, hook_patches={}, object_patches={},
        injections={}, forced_hooks=None, wrappers={}, callbacks={},
        get_additional_models_with_key=lambda key: [object()] if mode == "multigpu" else [],
    )
    model.current_patcher = patcher
    model.diffusion_model = SingleStreamDiT.__new__(SingleStreamDiT)
    torch.nn.Module.__init__(model.diffusion_model)
    model.diffusion_model.preprocess_text_embeds = Mock()
    model.diffusion_model.txtfusion = torch.nn.Identity()
    model.diffusion_model.txtmlp = torch.nn.Sequential(torch.nn.Identity())
    if mode in ("txtmlp", "txtmlp.0"):
        model.diffusion_model.get_submodule(mode).register_forward_pre_hook(lambda module, inputs: None)
    if mode == "torch_hook":
        model.diffusion_model.txtfusion.register_forward_hook(lambda module, inputs, output: output)
    if mode == "root_hook":
        model.diffusion_model.register_forward_hook(lambda module, inputs, output: output)
    if mode == "root_pre_hook":
        model.diffusion_model.register_forward_pre_hook(
            lambda module, inputs, kwargs: (inputs, {**kwargs, "context": -kwargs["context"]}), with_kwargs=True)
    monkeypatch.setattr(model, "get_dtype_inference", lambda: torch.float16)
    monkeypatch.setattr(BaseModel, "extra_conds", lambda self, **kw: {})
    if mode == "wrapper":
        patcher.model_options["model_function_wrapper"] = object()
    text = torch.randn(1, 2, 8)
    noise = torch.zeros(2 if mode == "batch" else 1, 16, 4, 4)
    with torch.inference_mode(mode != "training"):
        result = model.extra_conds(cross_attn=text, noise=noise, device=text.device,
                                   control=object() if mode == "control" else None,
                                   hooks=object() if mode == "hook" else None)
    assert result["c_crossattn"].cond is text
    assert ("krea2_prepared_text" in result) == (mode == "plain")
    model.diffusion_model.preprocess_text_embeds.assert_not_called()


def _text_inputs():
    torch.manual_seed(42)
    model = SingleStreamDiT(features=32, tdim=32, txtdim=32, heads=2, kvheads=1, multiplier=2, layers=1,
                            channels=4, txtlayers=3, txtheads=2, txtkvheads=1, operations=torch.nn)
    for param in model.parameters():
        param.normal_(std=0.075)
    for module in model.modules():
        if isinstance(module, ComfyAttention):
            module.function = attention_pytorch
    return model, torch.randn(1, 4, 4, 4), torch.rand(1), torch.randn(1, 3, 96)


@pytest.mark.parametrize("global_hook", [False, True])
def test_prepared_text_respects_late_fusion_hooks(global_hook):
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        model, x, t, text = _text_inputs()
        prepared = model.preprocess_text_embeds(text)
        original = model(x, t, text)
        delayed = Krea2TextCondition(text, model, text.device, text.dtype)

        def negate(module, inputs, output):
            if module is model.txtfusion.projector:
                return -output

        register = torch.nn.modules.module.register_module_forward_hook if global_hook else model.txtfusion.projector.register_forward_hook
        with register(negate):
            expected = model(x, t, text)
            assert not torch.equal(expected, original)
            torch.testing.assert_close(model(x, t, text, krea2_prepared_text=prepared), expected, rtol=0, atol=0)
            # A scheduled condition can become active for the first time under a temporary hook.
            assert delayed.concat([]) is None
            assert delayed.prepared is None
        clean = delayed.concat([])
        assert clean is not None
        torch.testing.assert_close(model(x, t, text, krea2_prepared_text=clean), original, rtol=0, atol=0)
        assert delayed.concat([]) is clean


@pytest.mark.parametrize("site", ["global", "txtfusion", "txtmlp", "txtmlp.0"])
def test_temporary_text_pre_hook(site):
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        model, x, t, text = _text_inputs()
        cond = Krea2TextCondition(text, model, text.device, text.dtype)
        cached = cond.concat([])
        saved = cached.clone()
        original = model(x, t, text)
        target = model.txtfusion if site == "global" else model.get_submodule(site)

        def mutate_input(module, inputs):
            if module is target:
                inputs[0].neg_()

        register = torch.nn.modules.module.register_module_forward_pre_hook if site == "global" else target.register_forward_pre_hook
        with register(mutate_input):
            # The hook can arrive after concat but before the model consumes the cache.
            expected = model(x, t, text.clone())
            assert not torch.equal(expected, original)
            torch.testing.assert_close(model(x, t, text, krea2_prepared_text=cached), expected, rtol=0, atol=0)
            torch.testing.assert_close(cached, saved, rtol=0, atol=0)
            assert cond.concat([]) is None
        refreshed = cond.concat([])
        assert refreshed is not None and cond.concat([]) is refreshed
        torch.testing.assert_close(model(x, t, text, krea2_prepared_text=refreshed), model(x, t, text), rtol=0, atol=0)
