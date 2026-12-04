import pytest
import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops


def _patcher(n):
    cpu = torch.device("cpu")
    net = torch.nn.Sequential(*[comfy.ops.disable_weight_init.Linear(64, 64) for _ in range(n)])
    return comfy.model_patcher.ModelPatcher(net, load_device=cpu, offload_device=cpu)


def test_failed_load_does_not_leave_loaded_models_untracked(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    diffusion_model, control_model = _patcher(4), _patcher(2)
    mm.load_models_gpu([diffusion_model])
    assert diffusion_model.loaded_size() > 0

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("injected")

    monkeypatch.setattr(control_model, "partially_load", oom)
    # load order is reversed: the control model is loaded before the diffusion model
    with pytest.raises(torch.OutOfMemoryError):
        mm.load_models_gpu([diffusion_model, control_model])

    tracked = any(m.model is diffusion_model for m in mm.current_loaded_models)
    # Either still tracked (so free_memory can unload it) or not resident any more.
    assert tracked or diffusion_model.loaded_size() == 0
    mm.unload_all_models()
    assert diffusion_model.loaded_size() == 0
