from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from comfy.model_base import BaseModel, Krea2, Krea2TextCondition


def test_text_preparation_follows_condition_batching():
    x = torch.randn(1, 3, 8)
    prepare = Mock(side_effect=lambda x: x.sum(dim=-1, keepdim=True))
    cond = Krea2TextCondition(x, prepare, x.device, x.dtype)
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


@pytest.mark.parametrize("mode", ["plain", "training", "hook", "control", "wrapper", "batch", "multigpu", "torch_hook"])
def test_text_preparation_eligibility(monkeypatch, mode):
    model = Krea2.__new__(Krea2)
    torch.nn.Module.__init__(model)
    patcher = SimpleNamespace(
        model_options={"transformer_options": {}}, hook_patches={}, object_patches={},
        injections={}, forced_hooks=None, wrappers={}, callbacks={},
        get_additional_models_with_key=lambda key: [object()] if mode == "multigpu" else [],
    )
    model.current_patcher = patcher
    model.diffusion_model = SimpleNamespace(preprocess_text_embeds=Mock(), txtfusion=torch.nn.Identity())
    if mode == "torch_hook":
        model.diffusion_model.txtfusion.register_forward_hook(lambda module, inputs, output: output)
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
