import gc

import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management as mm  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402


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
    assert mm.current_loaded_models[0].model is clone
    assert mm.current_loaded_models[0].currently_used
