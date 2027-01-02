import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as mm  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402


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


def _oom(*args, **kwargs):
    raise torch.OutOfMemoryError("injected")


def _assert_recoverable(*patchers):
    """Every registry consumer works, every resident model is tracked, and everything can be unloaded."""
    for m in mm.current_loaded_models:
        assert m.real_model is not None and m.model_finalizer is not None
    for p in patchers:
        assert p.loaded_size() == 0 or any(p.is_clone(m.model) for m in mm.current_loaded_models)
    mm.cleanup_models_gc()
    mm.cleanup_models()
    mm.free_memory(1e30, torch.device("cpu"))
    mm.unload_all_models()
    assert all(p.loaded_size() == 0 for p in patchers)
    mm.load_models_gpu(list(patchers))
    assert all(p.loaded_size() > 0 for p in patchers)


def test_new_model_that_fails_to_load_and_to_unload_stays_usable(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    model = _patcher(2)
    original_load = model.partially_load

    def load_then_fail(*args, **kwargs):
        original_load(*args, **kwargs)
        raise torch.OutOfMemoryError("injected")

    def failing_detach(*args, **kwargs):
        raise RuntimeError("cleanup failed")

    with monkeypatch.context() as mp:
        mp.setattr(model, "partially_load", load_then_fail)
        mp.setattr(model, "detach", failing_detach)
        with pytest.raises(torch.OutOfMemoryError):
            mm.load_models_gpu([model])
    assert model.loaded_size() > 0
    _assert_recoverable(model)


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, mm.InterruptProcessingException])
@pytest.mark.parametrize("method", ["detach", "loaded_size"])
def test_cleanup_errors_never_replace_the_load_error(monkeypatch, error, method):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    first, second, failing = _patcher(4), _patcher(3), _patcher(2)
    mm.load_models_gpu([first, second])
    original = getattr(second, method)
    failed = []

    def oom(*args, **kwargs):
        failed.append(True)
        raise torch.OutOfMemoryError("injected")

    def broken(*args, **kwargs):
        if failed:
            raise error()
        return original(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(failing, "partially_load", oom)
        mp.setattr(second, method, broken)
        with pytest.raises(torch.OutOfMemoryError):
            mm.load_models_gpu([first, second, failing])
    assert failed
    _assert_recoverable(first, second, failing)


def test_models_loaded_earlier_in_the_same_call_stay_tracked(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    failing, loaded = _patcher(2), _patcher(3)
    with monkeypatch.context() as mp:
        mp.setattr(failing, "partially_load", _oom)
        with pytest.raises(torch.OutOfMemoryError):
            mm.load_models_gpu([failing, loaded])  # reversed: "loaded" is loaded first
    assert [m.model for m in mm.current_loaded_models] == [loaded]
    assert loaded.loaded_size() > 0
    _assert_recoverable(failing, loaded)


def test_failed_clone_hand_off_keeps_models_tracked(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    base, other = _patcher(4), _patcher(2)
    mm.load_models_gpu([base, other])
    clone = base.clone()
    with monkeypatch.context() as mp:
        mp.setattr(base, "detach", _oom)
        with pytest.raises(torch.OutOfMemoryError):
            mm.load_models_gpu([clone, other])  # "other" is handed off before the clone's base fails
    _assert_recoverable(base, other)


def test_failure_while_measuring_memory_keeps_models_tracked(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    model = _patcher(2)
    mm.load_models_gpu([model])
    with monkeypatch.context() as mp:
        mp.setattr(mm.LoadedModel, "model_memory_required", _oom)
        with pytest.raises(torch.OutOfMemoryError):
            mm.load_models_gpu([model])
    _assert_recoverable(model)


def test_load_that_fails_before_the_counter_is_set_is_undone(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    model = _patcher(1)
    original_weight = model.model[0].weight.detach().clone()
    model.add_patches({"0.weight": (torch.ones(64, 64),)}, 1.0, 1.0)
    original_load = model.partially_load

    def fail_half_way(*args, **kwargs):
        original_load(*args, **kwargs)
        model.model.model_loaded_weight_memory = 0  # ModelPatcher.load() sets this only at its end
        raise torch.OutOfMemoryError("injected")

    with monkeypatch.context() as mp:
        mp.setattr(model, "partially_load", fail_half_way)
        with pytest.raises(torch.OutOfMemoryError):
            mm.load_models_gpu([model])
    assert not model.backup
    assert torch.equal(model.model[0].weight, original_weight)
    _assert_recoverable(model)
