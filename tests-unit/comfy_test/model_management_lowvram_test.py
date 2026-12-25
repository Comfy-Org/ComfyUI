from unittest.mock import Mock

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as model_management  # noqa: E402

GIB = 1024 ** 3


class FakeLoadedModel:
    def __init__(self, model):
        self.model = model
        self.device = model.load_device
        self.currently_used = True

    def model_memory_required(self, device):
        return self.model.memory_required

    def model_memory(self):
        return self.model.memory_required

    def model_loaded_memory(self):
        return 0

    def model_load(self, lowvram_model_memory=0, force_patch_weights=False):
        self.model.loaded_budget = lowvram_model_memory


class FakePatcher:
    def __init__(self, memory_required):
        self.parent = None
        self.load_device = torch.device("xpu:0")
        self.model = Mock()
        self.memory_required = memory_required
        self.loaded_budget = None

    def model_patches_models(self):
        return [self]

    def is_dynamic(self):
        return False


def lowvram_budget(monkeypatch, reserve_vram, memory_required):
    monkeypatch.setattr(cli_args, "reserve_vram", reserve_vram)
    monkeypatch.setattr(model_management, "EXTRA_RESERVED_VRAM", 400 * 1024 * 1024 if reserve_vram is None else int(reserve_vram * GIB))
    monkeypatch.setattr(model_management, "MIN_WEIGHT_MEMORY_RATIO", 0.4)
    monkeypatch.setattr(model_management, "vram_state", model_management.VRAMState.NORMAL_VRAM)
    monkeypatch.setattr(model_management, "LoadedModel", FakeLoadedModel)
    monkeypatch.setattr(model_management, "current_loaded_models", [])
    monkeypatch.setattr(model_management, "cleanup_models_gc", lambda: None)
    monkeypatch.setattr(model_management, "get_free_memory", lambda device: 16 * GIB)
    monkeypatch.setattr(model_management, "free_memory", lambda *args, **kwargs: [])

    model = FakePatcher(memory_required)
    model_management.load_models_gpu([model], memory_required=memory_required)
    return model.loaded_budget


def test_reserve_vram_overrides_min_weight_ratio(monkeypatch):
    assert lowvram_budget(monkeypatch, reserve_vram=8.0, memory_required=4 * GIB) == 4 * GIB


def test_min_weight_ratio_still_applies_without_reserve_vram(monkeypatch):
    assert lowvram_budget(monkeypatch, reserve_vram=None, memory_required=12 * GIB) == 16 * GIB * 0.4
