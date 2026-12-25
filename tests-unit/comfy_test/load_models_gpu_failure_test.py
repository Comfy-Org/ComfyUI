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


def test_cleanup_failure_keeps_original_exception_and_tracks_model(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    diffusion_model, control_model = _patcher(4), _patcher(2)
    mm.load_models_gpu([diffusion_model])

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("injected")

    original_detach = diffusion_model.detach

    def failing_detach(unpatch_all=True):
        # the clone hand-off at the start of load_models_gpu uses unpatch_all=False; only the
        # full unload done by the failure cleanup should fail
        if unpatch_all:
            raise RuntimeError("cleanup failed")
        return original_detach(unpatch_all=False)

    monkeypatch.setattr(control_model, "partially_load", oom)
    monkeypatch.setattr(diffusion_model, "detach", failing_detach)
    with pytest.raises(torch.OutOfMemoryError):
        mm.load_models_gpu([diffusion_model, control_model])

    # the model could not be unloaded, so it must stay visible to free_memory() / unload_all_models()
    assert any(m.model is diffusion_model for m in mm.current_loaded_models)
    monkeypatch.setattr(diffusion_model, "detach", original_detach)
    mm.free_memory(1e30, diffusion_model.load_device)
    assert diffusion_model.loaded_size() == 0
