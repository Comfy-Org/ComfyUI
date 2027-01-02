from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import execution
import nodes


class _Text:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "test"

    def run(self, value):
        return (value,)


class _Out:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "test"

    def run(self, value):
        return {"ui": {"text": [value]}}


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_type", [execution.CacheType.LRU, execution.CacheType.RAM_PRESSURE])
async def test_bookkeeping_of_nodes_without_cache_entries_does_not_grow(monkeypatch, cache_type):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BookkeepingText", _Text)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BookkeepingOut", _Out)
    server = SimpleNamespace(client_id=None, send_sync=Mock())
    executor = execution.PromptExecutor(server, cache_type=cache_type, cache_args={"ram": 0, "ram_inactive": 0, "lru": 100})
    outputs_cache = executor.caches.outputs
    sizes = []
    for i in range(20):
        prompt = {
            "1": {"class_type": "BookkeepingText", "inputs": {"value": "x"}},
            "2": {"class_type": "BookkeepingOut", "inputs": {"value": ["1", 0]}},
            # Not part of this partial run; its value changes every time.
            "3": {"class_type": "BookkeepingText", "inputs": {"value": f"prompt {i}"}},
            "4": {"class_type": "BookkeepingOut", "inputs": {"value": ["3", 0]}},
        }
        await executor.execute_async(prompt, f"p{i}", execute_outputs=["2"])
        assert executor.success
        sizes.append((len(outputs_cache.used_generation), len(getattr(outputs_cache, "timestamps", {}))))
    assert sizes[-1] == sizes[2]
