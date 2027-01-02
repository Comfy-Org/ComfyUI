import weakref
from types import SimpleNamespace

import pytest
import torch

import execution
import nodes
from comfy_execution import caching


@pytest.mark.parametrize("under_pressure", [False, True])
def test_prompt_releases_inactive_ram_cache_before_first_uncached_node(monkeypatch, under_pressure):
    old_batch = None
    old_batch_at_start = []
    source_runs = []

    class Source:
        RETURN_TYPES = ("IMAGE",)
        FUNCTION = "run"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def run(self):
            source_runs.append(True)
            return (torch.zeros(1, 2, 2, 3, device="cpu"),)

    class Batch:
        RETURN_TYPES = ("IMAGE",)
        FUNCTION = "run"
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"image": ("IMAGE",), "amount": ("INT",)}}

        def run(self, image, amount):
            if old_batch is not None:
                old_batch_at_start.append(old_batch() is not None)
            return (image.repeat(amount, 1, 1, 1),)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestRamCacheSource", Source)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestRamCacheBatch", Batch)

    gib = 1024**3

    def available_ram():
        if under_pressure and old_batch is not None and old_batch() is not None:
            return 3 * gib // 2
        return 3 * gib

    monkeypatch.setattr(caching, "virtual_memory_available", available_ram)
    monkeypatch.setattr(execution.comfy.system_memory, "virtual_memory_available", available_ram)

    server = SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *args: None)
    executor = execution.PromptExecutor(
        server, execution.CacheType.RAM_PRESSURE, {"ram": 1, "ram_inactive": 2}
    )

    def prompt(amount):
        return {
            "1": {"class_type": "TestRamCacheSource", "inputs": {}},
            "2": {"class_type": "TestRamCacheBatch", "inputs": {"image": ["1", 0], "amount": amount}},
        }

    executor.execute(prompt(1), "warm", execute_outputs=["2"])
    assert executor.success
    old_batch = weakref.ref(executor.caches.outputs.get_local("2").outputs[0][0])

    executor.execute(prompt(2), "next", execute_outputs=["2"])

    assert executor.success
    assert old_batch_at_start == [not under_pressure]
    assert len(source_runs) == 1
