"""Regression tests for in-place reset/copy of resident non-dynamic ModelState."""

import weakref

import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.memory_management
import comfy.model_management
from comfy.model_state import ModelState


class _TinyStateModel(nn.Module):
    def __init__(self, initial=1.0):
        super().__init__()
        self.kv = nn.Parameter(torch.full((2, 3), initial))
        self.device = torch.device("cpu")
        self.to_empty_calls = 0

    def to_empty(self, *, device):
        self.to_empty_calls += 1
        return super().to_empty(device=device)


class _OwnerModel:
    pass


class _SpyPatcher:
    def __init__(self, model, load_device=torch.device("cpu")):
        self.parent = None
        self.model = model
        self.load_device = load_device
        self.offload_device = torch.device("cpu")
        self.patches = {}
        self.attachments = {}
        self.unpatch_calls = 0

    def is_dynamic(self):
        return False

    def current_loaded_device(self):
        return self.model.device

    def unpatch_model(self, device_to=None):
        self.unpatch_calls += 1
        self.model.device = device_to

    def get_attachment(self, name):
        return self.attachments.get(name)

    def set_attachments(self, name, val):
        self.attachments[name] = val


def _make_owner(state_patcher):
    owner = _SpyPatcher(_OwnerModel())
    owner.set_attachments("model_state_model", [weakref.ref(owner.model), state_patcher])
    return owner


def test_fresh_model_state_resets_resident_non_dynamic_model_in_place(monkeypatch):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *a, **kw: None)

    target_device = torch.device("cpu")
    state_model = _TinyStateModel(initial=5.0)
    buf_ptr = state_model.kv.data_ptr()
    patcher = _SpyPatcher(state_model, load_device=target_device)
    owner = _make_owner(patcher)

    prev = ModelState()
    prev.patcher = patcher
    prev.owner = owner
    prev._values.tensors = None
    prev._values.patcher = lambda: patcher
    patcher.attachments["model_state"] = prev._values

    fresh = ModelState()
    fresh.owner = owner
    returned = fresh.load(state_model, target_device)

    assert returned is state_model
    assert patcher.unpatch_calls == 0
    assert state_model.to_empty_calls == 0
    assert state_model.kv.data_ptr() == buf_ptr
    assert torch.all(state_model.kv == 0.0)
    # Previous live snapshot was flushed before zeroing.
    assert prev.tensors is not None
    assert torch.all(prev.tensors["kv"] == 5.0)


def test_saved_model_state_copies_into_resident_non_dynamic_model_in_place(monkeypatch):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *a, **kw: None)

    target_device = torch.device("cpu")
    state_model = _TinyStateModel(initial=1.0)
    buf_ptr = state_model.kv.data_ptr()
    patcher = _SpyPatcher(state_model, load_device=target_device)
    owner = _make_owner(patcher)

    saved = ModelState(tensors={"kv": torch.full((2, 3), 9.0)})
    saved.owner = owner
    saved.load(state_model, target_device)

    assert patcher.unpatch_calls == 0
    assert state_model.to_empty_calls == 0
    assert state_model.kv.data_ptr() == buf_ptr
    assert torch.all(state_model.kv == 9.0)


def test_offloaded_non_dynamic_model_uses_normal_reload_path(monkeypatch):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    load_calls = []
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kw: load_calls.append((models, kw)))

    target_device = torch.device("meta")
    state_model = _TinyStateModel(initial=2.0)
    # state_model.device ("cpu") != target_device ("meta") -> not resident on target_device
    patcher = _SpyPatcher(state_model, load_device=target_device)
    owner = _make_owner(patcher)

    fresh = ModelState()
    fresh.owner = owner
    fresh.load(state_model, target_device)

    assert patcher.unpatch_calls == 1
    assert state_model.to_empty_calls == 1
    assert len(load_calls) == 1
