from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import execution
import nodes
from comfy_api.latest import io
from comfy_execution import caching
from comfy_execution.graph import DynamicPrompt


class V1WithUniqueId:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"x": ("INT",)}, "hidden": {"unique_id": "UNIQUE_ID"}}


class V3WithUniqueId(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="V3WithUniqueId", inputs=[io.Int.Input("x")], outputs=[io.Int.Output()],
                         hidden=[io.Hidden.unique_id])

    @classmethod
    def execute(cls, x):
        return io.NodeOutput(x)


class V3WithoutUniqueId(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="V3WithoutUniqueId", inputs=[io.Int.Input("x")], outputs=[io.Int.Output()])

    @classmethod
    def execute(cls, x):
        return io.NodeOutput(x)


class _NotChanged:
    async def get(self, node_id):
        return None


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    for node in (V1WithUniqueId, V3WithUniqueId, V3WithoutUniqueId):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, node.__name__, node)
    monkeypatch.setattr(caching, "NODE_CLASS_CONTAINS_UNIQUE_ID", {})


async def _keys_of_two_identical_nodes(class_type):
    prompt = DynamicPrompt({node_id: {"class_type": class_type, "inputs": {"x": 1}} for node_id in ("1", "2")})
    keys = caching.CacheKeySetInputSignature(prompt, ["1", "2"], _NotChanged())
    await keys.add_keys(["1", "2"])
    return keys.get_data_key("1"), keys.get_data_key("2")


@pytest.mark.asyncio
@pytest.mark.parametrize("class_type", ["V1WithUniqueId", "V3WithUniqueId"])
async def test_a_node_that_reads_its_unique_id_is_not_served_another_nodes_cached_result(class_type):
    first, second = await _keys_of_two_identical_nodes(class_type)
    assert first != second


@pytest.mark.asyncio
async def test_identical_nodes_that_do_not_read_their_unique_id_share_a_cache_key():
    first, second = await _keys_of_two_identical_nodes("V3WithoutUniqueId")
    assert first == second


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_type", [execution.CacheType.CLASSIC, execution.CacheType.LRU])
async def test_identical_v3_nodes_that_read_their_unique_id_each_run_with_their_own(monkeypatch, cache_type):
    ran = []

    class RecordsItsUniqueId(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="RecordsItsUniqueId", inputs=[io.Int.Input("x")], hidden=[io.Hidden.unique_id],
                             is_output_node=True)

        @classmethod
        def execute(cls, x):
            ran.append(cls.hidden.unique_id)
            return io.NodeOutput()

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "RecordsItsUniqueId", RecordsItsUniqueId)
    prompt = {node_id: {"class_type": "RecordsItsUniqueId", "inputs": {"x": 1}} for node_id in ("41", "42")}
    valid, _, outputs, errors = await execution.validate_prompt("prompt", prompt, None)
    assert valid, errors
    executor = execution.PromptExecutor(SimpleNamespace(client_id=None, send_sync=Mock()), cache_type=cache_type,
                                        cache_args={"lru": 10, "ram": 0, "ram_inactive": 0})

    await executor.execute_async(prompt, "prompt", execute_outputs=outputs)

    assert executor.success, executor.status_messages
    assert sorted(ran) == ["41", "42"]
