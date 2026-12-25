import gc

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management
import comfy.model_patcher
import comfy.ops


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = comfy.ops.disable_weight_init.Linear(8, 8)
        self.b = comfy.ops.disable_weight_init.Linear(8, 8)


def _fake_pinning(monkeypatch):
    pinned = set()

    def pin_memory(tensor, evict_active=True):
        pinned.add(tensor.data_ptr())
        return True

    def unpin_memory(tensor):
        pinned.discard(tensor.data_ptr())
        return True

    monkeypatch.setattr(comfy.model_management, "pin_memory", pin_memory)
    monkeypatch.setattr(comfy.model_management, "unpin_memory", unpin_memory)
    return pinned


def _lowvram_patcher():
    cpu = torch.device("cpu")
    patcher = comfy.model_patcher.ModelPatcher(_Net(), cpu, cpu)
    patcher.load(cpu, lowvram_model_memory=1)
    return patcher


def test_freeing_clone_keeps_live_patcher_pins(monkeypatch):
    pinned = _fake_pinning(monkeypatch)
    patcher = _lowvram_patcher()
    keys = {"a.weight", "a.bias", "b.weight", "b.bias"}
    assert patcher.pinned == keys
    assert len(pinned) == 4

    clone = patcher.clone()
    assert clone.pinned is patcher.pinned
    del clone
    gc.collect()

    assert patcher.pinned == keys
    assert len(pinned) == 4


def test_last_patcher_unpins(monkeypatch):
    pinned = _fake_pinning(monkeypatch)
    patcher = _lowvram_patcher()
    clone = patcher.clone()
    del patcher
    gc.collect()
    assert len(pinned) == 4

    del clone
    gc.collect()
    assert len(pinned) == 0
