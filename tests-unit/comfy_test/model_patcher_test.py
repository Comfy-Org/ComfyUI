from collections import namedtuple
import gc
import weakref

import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_patcher as mp
import comfy.ops as ops


def test_load_list_does_not_retain_parameter_references():
    model = nn.Sequential(*[ops.manual_cast.Linear(8, 8, bias=False) for _ in range(4)])
    refs = [weakref.ref(layer.weight) for layer in model]
    patcher = mp.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    loading = patcher._load_list()
    loading_dynamic = patcher._load_list(for_dynamic=True)
    assert len(loading) == 4
    assert len(loading_dynamic) == 4
    for entry in loading + loading_dynamic:
        assert entry[-1] == ("weight",)

    for layer in model:
        layer.weight = nn.Parameter(torch.zeros_like(layer.weight), requires_grad=False)
    gc.collect()

    assert all(ref() is None for ref in refs)
    assert len(loading) == 4
    assert len(loading_dynamic) == 4


def test_load_releases_replaced_parameters_immediately_and_restores_on_unpatch(monkeypatch):
    cpu = torch.device("cpu")
    model = nn.Sequential(*[ops.manual_cast.Linear(8, 8, bias=False) for _ in range(4)])
    originals = {}
    patches = {}
    for idx, layer in enumerate(model):
        orig = torch.full((8, 8), float(idx + 1), dtype=torch.float32)
        layer.weight = nn.Parameter(orig.clone(), requires_grad=False)
        key = f"{idx}.weight"
        originals[key] = orig
        patches[key] = ("diff", (torch.full((8, 8), 0.5, dtype=torch.float32),))

    refs = [weakref.ref(layer.weight) for layer in model]
    patcher = mp.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    patcher.add_patches(patches, strength_patch=1.0)
    # Pre-seed cloned backups (mirrors GPU->CPU offload where backup does not alias the live parameter).
    backup_entry = namedtuple("Dimension", ["weight", "inplace_update"])
    for key, orig in originals.items():
        patcher.backup[key] = backup_entry(orig.clone(), False)

    seen_alive_after_replace = []
    orig_patch = patcher.patch_weight_to_device

    def traced_patch(key, *args, **kwargs):
        res = orig_patch(key, *args, **kwargs)
        idx = int(key.split(".")[0])
        gc.collect()
        seen_alive_after_replace.append(refs[idx]() is not None)
        return res

    monkeypatch.setattr(patcher, "patch_weight_to_device", traced_patch)
    patcher.load(device_to=cpu, full_load=True)

    assert len(seen_alive_after_replace) == 4
    assert not any(seen_alive_after_replace)
    for idx, layer in enumerate(model):
        assert torch.allclose(layer.weight, originals[f"{idx}.weight"] + 0.5)

    patcher.unpatch_model(device_to=cpu)
    for idx, layer in enumerate(model):
        assert torch.equal(layer.weight, originals[f"{idx}.weight"])


def test_load_zero_inits_meta_parameters():
    cpu = torch.device("cpu")
    layer = ops.manual_cast.Linear(8, 8, bias=True, device="meta", dtype=torch.float32)
    model = nn.Sequential(layer)
    delta = torch.full((8, 8), 2.0, dtype=torch.float32)
    patcher = mp.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    patcher.add_patches({"0.weight": ("diff", (delta,))}, strength_patch=1.0)

    patcher.load(device_to=cpu, full_load=True)

    assert not layer.weight.is_meta
    assert not layer.bias.is_meta
    assert torch.equal(layer.weight, delta)
    assert torch.equal(layer.bias, torch.zeros(8, dtype=torch.float32))

    patcher.unpatch_model(device_to=cpu)
    assert torch.equal(layer.weight, torch.zeros((8, 8), dtype=torch.float32))


def test_partially_unload_with_tuple_param_names(monkeypatch):
    cpu = torch.device("cpu")
    layer = ops.manual_cast.Linear(8, 8, bias=False)
    orig = torch.ones((8, 8), dtype=torch.float32)
    layer.weight = nn.Parameter(orig.clone(), requires_grad=False)
    model = nn.Sequential(layer)
    patcher = mp.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    patcher.add_patches({"0.weight": ("diff", (torch.full((8, 8), 3.0),))}, strength_patch=1.0)

    patcher.load(device_to=cpu, full_load=True)
    assert torch.allclose(layer.weight, orig + 3.0)

    patched_ref = weakref.ref(layer.weight)
    seen_alive_during_unload = []
    orig_pin = patcher.pin_weight_to_device

    def traced_pin(key, *args, **kwargs):
        gc.collect()
        seen_alive_during_unload.append(patched_ref() is not None)
        return orig_pin(key, *args, **kwargs)

    monkeypatch.setattr(patcher, "pin_weight_to_device", traced_pin)
    freed = patcher.partially_unload(cpu, memory_to_free=10**9)
    assert freed > 0
    assert seen_alive_during_unload == [False]
    assert torch.equal(layer.weight, orig)
    assert len(layer.weight_function) == 1
