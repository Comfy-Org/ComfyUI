from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import execution
import nodes


class _EmptyList:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "run"
    CATEGORY = "test"

    def run(self):
        return ([],)


class _Suffix:
    calls = []

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"forceInput": True}), "suffix": ("STRING", {"default": "!"})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "test"

    def run(self, value, suffix):
        self.calls.append(value)
        return (value + suffix,)


class _Show:
    calls = []

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "test"

    def run(self, value):
        self.calls.append(value)
        return {"ui": {"text": [value]}}


@pytest.mark.asyncio
@pytest.mark.parametrize("through_suffix", [False, True])
async def test_node_mapped_over_empty_list_is_not_called(monkeypatch, through_suffix):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "EmptyListSource", _EmptyList)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "EmptyListSuffix", _Suffix)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "EmptyListShow", _Show)
    _Suffix.calls.clear()
    _Show.calls.clear()
    prompt = {"1": {"class_type": "EmptyListSource", "inputs": {}}}
    if through_suffix:
        prompt["2"] = {"class_type": "EmptyListSuffix", "inputs": {"value": ["1", 0], "suffix": "!"}}
        prompt["3"] = {"class_type": "EmptyListShow", "inputs": {"value": ["2", 0]}}
    else:
        prompt["3"] = {"class_type": "EmptyListShow", "inputs": {"value": ["1", 0]}}
    valid, _, outputs, errors = await execution.validate_prompt("p", prompt, None)
    assert valid, errors
    server = SimpleNamespace(client_id=None, send_sync=Mock())
    executor = execution.PromptExecutor(server, cache_type=execution.CacheType.NONE, cache_args={"ram": 0, "ram_inactive": 0})
    await executor.execute_async(prompt, "p", execute_outputs=outputs)
    assert executor.success, executor.status_messages
    assert _Suffix.calls == []
    assert _Show.calls == []
