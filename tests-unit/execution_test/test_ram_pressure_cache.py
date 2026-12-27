import weakref

import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_execution import caching


def test_ram_release_drops_last_scanned_entry_before_rechecking_memory(monkeypatch):
    class Entry:
        outputs = ()

    cache = caching.RAMPressureCache(caching.CacheKeySetInputSignature)
    cache.generation = 2
    cache.cache = {"newer": Entry(), "older": Entry()}
    cache.used_generation = {"newer": 1, "older": 0}
    cache.timestamps = {"newer": 2, "older": 1}

    # Releasing the oldest entry alone meets the target. It is scanned last.
    older = weakref.ref(cache.cache["older"])
    monkeypatch.setattr(caching, "virtual_memory_available", lambda: 100 if older() is None else 0)

    cache.ram_release(100)

    assert list(cache.cache) == ["newer"]
