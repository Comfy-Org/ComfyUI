import pytest
import torch

import comfy.lora
import comfy.model_patcher
import comfy.ops
import comfy.utils


class Block(torch.nn.Module):
    """A module that owns a parameter and also has a child with parameters (like Wan's attention block)."""

    def __init__(self):
        super().__init__()
        self.modulation = torch.nn.Parameter(torch.zeros(1, 6, 8))
        self.lin = comfy.ops.disable_weight_init.Linear(8, 8)
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.bias.zero_()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()


def _patcher():
    cpu = torch.device("cpu")
    mp = comfy.model_patcher.ModelPatcher(Model(), load_device=cpu, offload_device=cpu)
    added = mp.add_patches({
        "block.modulation": (torch.ones(1, 6, 8),),
        "block.lin.weight": (torch.ones(8, 8),),
    }, 1.0, 1.0)
    assert sorted(added) == ["block.lin.weight", "block.modulation"]
    return mp


@pytest.mark.parametrize("lowvram_model_memory", [0, 1])
def test_patches_on_non_leaf_module_params_are_applied_and_restored(lowvram_model_memory):
    mp = _patcher()
    mp.patch_model(torch.device("cpu"), lowvram_model_memory=lowvram_model_memory)
    assert torch.equal(mp.model.block.modulation, torch.ones(1, 6, 8))

    mp.unpatch_model(torch.device("cpu"))
    assert torch.equal(mp.model.block.modulation, torch.zeros(1, 6, 8))


def test_non_leaf_module_param_patch_is_not_applied_twice():
    mp = _patcher()
    # A low-VRAM first load makes partially_load() reach load() a second time.
    mp.patch_model(torch.device("cpu"), lowvram_model_memory=1)
    assert mp.model.model_lowvram
    mp.partially_load(torch.device("cpu"), extra_memory=1e32)
    assert torch.equal(mp.model.block.modulation, torch.ones(1, 6, 8))
    mp.unpatch_model(torch.device("cpu"))


def test_failed_non_leaf_patch_is_applied_on_retry(monkeypatch):
    mp = _patcher()
    original = comfy.lora.calculate_weight
    fail = [True]

    def fail_once(patches, weight, key, *args, **kwargs):
        if key == "block.modulation" and fail:
            fail.clear()
            raise RuntimeError("injected")
        return original(patches, weight, key, *args, **kwargs)

    monkeypatch.setattr(comfy.lora, "calculate_weight", fail_once)
    with pytest.raises(RuntimeError, match="injected"):
        mp.patch_model(torch.device("cpu"))
    assert torch.equal(mp.model.block.modulation, torch.zeros(1, 6, 8))

    mp.patch_model(torch.device("cpu"))
    assert torch.equal(mp.model.block.modulation, torch.ones(1, 6, 8))
    mp.unpatch_model(torch.device("cpu"))
    assert torch.equal(mp.model.block.modulation, torch.zeros(1, 6, 8))
