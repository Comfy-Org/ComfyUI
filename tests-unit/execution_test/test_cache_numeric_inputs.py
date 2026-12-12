import asyncio

import nodes
import pytest

from comfy_execution.caching import (
    CacheKeySetInputSignature,
    HierarchicalCache,
    LRUCache,
    RAMPressureCache,
)
from comfy_execution.graph import DynamicPrompt


class NumericProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {}


class ChangeState:
    def __init__(self, value=False):
        self.value = value

    async def get(self, node_id):
        return self.value


@pytest.mark.parametrize("cache_type", [HierarchicalCache, LRUCache, RAMPressureCache])
@pytest.mark.parametrize(
    "left,right", [(64, 64.0), (1, True), (False, 0.0), (0.0, -0.0)]
)
def test_numeric_input_changes_miss_without_disabling_cache(
    monkeypatch, cache_type, left, right
):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "CacheNumericProbe", NumericProbe)

    async def run():
        cache = cache_type(CacheKeySetInputSignature)

        async def bind(value):
            prompt = DynamicPrompt(
                {"1": {"class_type": "CacheNumericProbe", "inputs": {"value": value}}}
            )
            await cache.set_prompt(prompt, ["1"], ChangeState())

        await bind(left)
        await cache.set("1", "left result")
        await bind(left)
        assert await cache.get("1") == "left result"
        await bind(right)
        assert await cache.get("1") is None
        await cache.set("1", "right result")
        await bind(right)
        assert await cache.get("1") == "right result"
        await bind(left)
        assert await cache.get("1") == "left result"

    asyncio.run(run())


def test_nested_numeric_changes_and_nan_invalidation(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "CacheNumericProbe", NumericProbe)

    async def run():
        cache = HierarchicalCache(CacheKeySetInputSignature)

        async def bind(value, changed=False):
            prompt = DynamicPrompt(
                {"1": {"class_type": "CacheNumericProbe", "inputs": {"value": value}}}
            )
            await cache.set_prompt(prompt, ["1"], ChangeState(changed))

        await bind({"nested": [64]})
        await cache.set("1", "nested int")
        await bind({"nested": [64.0]})
        assert await cache.get("1") is None
        await bind({"nested": [64]})
        assert await cache.get("1") == "nested int"
        await bind(5, changed=float("nan"))
        await cache.set("1", "must invalidate")
        await bind(5, changed=float("nan"))
        assert await cache.get("1") is None

    asyncio.run(run())
