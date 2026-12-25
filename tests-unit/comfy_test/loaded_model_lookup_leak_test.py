import gc

import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops


def test_reloading_a_loaded_clone_does_not_accumulate_loaded_model_objects(monkeypatch):
    monkeypatch.setattr(mm, "current_loaded_models", [])
    cpu = torch.device("cpu")
    base = comfy.model_patcher.ModelPatcher(torch.nn.Sequential(comfy.ops.disable_weight_init.Linear(8, 8)), load_device=cpu, offload_device=cpu)
    clone = base.clone()

    def count():
        gc.collect()
        return sum(1 for o in gc.get_objects() if isinstance(o, mm.LoadedModel))

    mm.load_models_gpu([clone])
    before = count()
    for _ in range(50):
        mm.load_models_gpu([clone])
    assert count() == before
    assert len(mm.current_loaded_models) == 1
