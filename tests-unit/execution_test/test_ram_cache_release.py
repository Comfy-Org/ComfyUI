import itertools
import weakref

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_execution import caching
from execution import CacheEntry


@pytest.mark.parametrize("order", list(itertools.permutations(("old", "recent", "active"))))
def test_ram_release_stops_once_target_is_met(monkeypatch, order):
    generations = {"old": 1, "recent": 2, "active": 3}
    cache = caching.RAMPressureCache(caching.CacheKeySetInputSignature)
    monkeypatch.setattr(cache, "active_generation", lambda: generations["active"])

    outputs = {}
    for key in order:
        output = torch.zeros(1024)
        outputs[key] = weakref.ref(output)
        cache.cache[key] = CacheEntry(ui=None, outputs=[[output]])
        cache.used_generation[key] = cache.timestamps[key] = generations[key]
        del output

    # Available memory only grows when an output tensor is really freed.
    monkeypatch.setattr(caching, "virtual_memory_available", lambda: sum(ref() is None for ref in outputs.values()))
    cache.ram_release(1)

    assert set(cache.cache) == {"recent", "active"}
