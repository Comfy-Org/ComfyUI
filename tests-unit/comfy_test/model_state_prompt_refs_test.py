import ctypes
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from comfy.cli_args import args

args.cpu = True

import comfy.model_management
import comfy.model_patcher
import comfy.model_state


class KV(torch.nn.Module):
    def __init__(self, rows=4):
        super().__init__()
        self.register_buffer("k", torch.empty(rows, 8))


@pytest.fixture(autouse=True)
def cpu_backed_dynamic_state(monkeypatch):
    def write_host_to_file(file, offset, size, pointer):
        file.seek(offset)
        file.write(ctypes.string_at(pointer, size))

    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(comfy.model_patcher.comfy_aimdo.host_buffer, "HostBuffer",
                        lambda *args: SimpleNamespace(size=0))
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "unload_model_and_clones", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_patcher.comfy_aimdo.host_buffer, "write_host_to_file", write_host_to_file)


def refs(patcher):
    return patcher.model.dynamic_pins[patcher.load_device]["prompt_refs"]


def test_repeated_load_and_release_hold_one_reference():
    state = comfy.model_state.ModelState()
    device = torch.device("cuda:0")
    model = state.load(KV(), device)
    patcher = state.patcher
    for _ in range(3):
        assert state.load(KV(), device) is model
        assert refs(patcher) == 1
    state.release()
    state.release()
    assert refs(patcher) == 0


@pytest.mark.parametrize("first_to_release", ["state", "copy", "prompt"])
def test_shared_state_and_prompt_release_only_their_own_references(first_to_release):
    state = comfy.model_state.ModelState()
    device = torch.device("cuda:0")
    state.load(KV(), device)
    patcher = state.patcher
    copied = state.copy()
    assert refs(patcher) == 1
    copied.load(KV(), device)
    assert copied.patcher is patcher
    tracker = comfy.model_patcher.PromptModelTracker()
    tracker.add([state, copied, patcher])
    tracker.add(patcher)
    assert refs(patcher) == 3
    releases = {"state": state.release, "copy": copied.release, "prompt": tracker.end}
    releases.pop(first_to_release)()
    assert refs(patcher) == 2
    for expected, release in zip((1, 0), releases.values()):
        release()
        assert refs(patcher) == expected


def test_switching_owner_transfers_the_states_reference():
    device = torch.device("cuda:0")
    cpu = torch.device("cpu")
    owner = comfy.model_patcher.ModelPatcher(KV(), cpu, cpu)
    other_owner = comfy.model_patcher.ModelPatcher(KV(), cpu, cpu)
    state = comfy.model_state.ModelState()
    state.owner = owner
    state.load(KV(), device)
    previous = state.patcher
    other = comfy.model_state.ModelState()
    other.owner = other_owner
    other.load(KV(), device)
    shared = other.patcher
    state.owner = other_owner
    state.load(KV(), device)
    assert state.patcher is shared
    assert refs(previous) == 0 and refs(shared) == 2
    state.release()
    assert refs(shared) == 1
    other.release()
    assert refs(shared) == 0


def test_changing_device_releases_the_previous_reference():
    state = comfy.model_state.ModelState()
    state.load(KV(), torch.device("cuda:0"))
    previous = state.patcher
    state.load(KV(), torch.device("cpu"))
    replacement = state.patcher
    assert replacement is not previous and refs(previous) == 0
    state.release()


def test_incompatible_geometry_releases_the_previous_reference():
    state = comfy.model_state.ModelState()
    device = torch.device("cuda:0")
    state.load(KV(), device)
    previous = state.patcher
    with pytest.raises(ValueError, match="Writable tensors require"):
        state.load(KV(rows=1), device)
    assert state.patcher is None and refs(previous) == 0
    state.load(KV(), device)
    replacement = state.patcher
    assert refs(replacement) == 1
    state.release()
    assert refs(replacement) == 0


def test_collected_state_releases_its_reference_but_not_the_prompts():
    state = comfy.model_state.ModelState()
    state.load(KV(), torch.device("cuda:0"))
    patcher = state.patcher
    tracker = comfy.model_patcher.PromptModelTracker()
    tracker.add(state)
    assert refs(patcher) == 2
    reference = weakref.ref(state)
    del state
    gc.collect()
    assert reference() is None and refs(patcher) == 1
    tracker.end()
    assert refs(patcher) == 0


def test_failed_load_does_not_acquire_a_reference(monkeypatch):
    state = comfy.model_state.ModelState()
    device = torch.device("cuda:0")

    def fail_load(*args, **kwargs):
        raise RuntimeError("model load failed")

    with monkeypatch.context() as patch:
        patch.setattr(comfy.model_management, "load_models_gpu", fail_load)
        with pytest.raises(RuntimeError, match="model load failed"):
            state.load(KV(), device)
    patcher = state.patcher
    assert refs(patcher) == 0
    state.load(KV(), device)
    assert refs(patcher) == 1
    state.release()
    assert refs(patcher) == 0
