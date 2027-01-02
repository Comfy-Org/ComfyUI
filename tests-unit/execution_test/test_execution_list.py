import asyncio
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from comfy.cli_args import args
from comfy_execution.graph import DynamicPrompt, ExecutionList
from comfy_execution.graph_utils import GraphBuilder


def test_dynamic_prompt_can_override_ephemeral_node_without_mutating_it():
    original = {"node": {"class_type": "Original", "inputs": {"value": 1}}}
    prompt = DynamicPrompt(original)
    prompt.add_ephemeral_node("child", {"class_type": "Child", "inputs": {"value": 2}}, "node", "child")

    prompt.override_node("child", {"class_type": "Child", "inputs": {"value": 3}})

    assert prompt.get_node("child")["inputs"] == {"value": 3}
    assert prompt.ephemeral_prompt["child"]["inputs"] == {"value": 2}


def execution_list():
    result = ExecutionList.__new__(ExecutionList)
    result.staged_node_id = "start"
    result.pendingNodes = {node_id: True for node_id in ("start", "first", "second", "end")}
    result.blockCount = {"start": 0, "first": 1, "second": 1, "end": 2}
    result.blocking = {
        "start": {"first": {0: True}},
        "first": {"second": {0: True}, "end": {0: True}},
        "second": {"end": {0: True}},
        "end": {},
    }
    result.execution_cache = {node_id: {} for node_id in result.pendingNodes}
    result.execution_cache_listeners = {node_id: set() for node_id in result.pendingNodes}
    result.execution_cache_listeners["start"] = {("first", 0), ("end", 0)}
    result.externalBlocks = 0
    result.externalBlockResults = {}
    result.unblockedEvent = asyncio.Event()
    return result


def test_inhibit_nodes_removes_body_and_releases_downstream_node():
    graph = execution_list()

    graph.inhibit_nodes({"first", "second"})

    assert graph.pendingNodes == {"start": True, "end": True}
    assert graph.blockCount == {"start": 0, "end": 0}
    assert graph.blocking == {"start": {}, "end": {}}
    assert set(graph.execution_cache) == {"start", "end"}
    assert set(graph.execution_cache_listeners) == {"start", "end"}
    assert graph.execution_cache_listeners["start"] == {("end", 0)}


def test_inhibit_nodes_ignores_nodes_which_are_not_pending():
    graph = execution_list()

    graph.inhibit_nodes({"missing"})

    assert set(graph.pendingNodes) == {"start", "first", "second", "end"}
    assert graph.blockCount["end"] == 2


def test_inhibit_nodes_requires_staged_control_node():
    graph = execution_list()
    graph.staged_node_id = None

    with pytest.raises(AssertionError, match="while a control node is staged"):
        graph.inhibit_nodes({"first"})


def test_control_node_cannot_inhibit_itself():
    graph = execution_list()

    with pytest.raises(AssertionError, match="cannot inhibit itself"):
        graph.inhibit_nodes({"start"})


def test_staged_node_reports_dependencies_added_during_lazy_status():
    graph = execution_list()

    assert not graph.is_staged_node_blocked()
    graph.blockCount["start"] = 1

    assert graph.is_staged_node_blocked()


def test_external_block_carries_a_result_to_its_node():
    graph = execution_list()

    block = graph.add_external_block("end")
    block([1, 2])

    assert graph.get_external_block_result("end") == [1, 2]
    assert graph.externalBlocks == 0
    assert graph.blockCount["end"] == 2


def test_multiple_external_blocks_can_be_released():
    graph = execution_list()

    first = graph.add_external_block("end")
    second = graph.add_external_block("end")

    first()
    second()
    assert graph.get_external_block_result("end") is None
    assert graph.externalBlocks == 0
    assert graph.blockCount["end"] == 2


def test_add_node_skips_inputs_and_pins_cached_target(monkeypatch):
    class Cache(dict):
        get_local = dict.get
        set_local = dict.__setitem__

    prompt = DynamicPrompt({
        "source": {"class_type": "Source", "inputs": {}},
        "output": {"class_type": "Sink", "inputs": {"value": ["source", 0]}},
    })
    monkeypatch.setattr(ExecutionList, "get_input_info", lambda *_: ("INT", "required", {}))
    cached = object()
    cache = Cache(output=cached)
    graph = ExecutionList(prompt, cache)
    graph.add_node("output")
    assert graph.pendingNodes == {"output": True}
    assert graph.blockCount == {"output": 0}
    del cache["output"]
    assert graph.get_cache("output", "output") is cached
    assert cache["output"] is cached

    graph = ExecutionList(prompt, cache, force_rerun=lambda _: False)
    graph.add_node("output")
    assert graph.blockCount == {"output": 1, "source": 0}
    assert graph.get_cache("output", "output") is None


class CacheTestNode:
    FUNCTION = "run"
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}


@pytest.fixture
def execution_env(monkeypatch):
    monkeypatch.setattr(args, "cpu", True)
    import execution
    import nodes

    monkeypatch.setattr(args, "force_output_rerun", False)
    calls = Counter()

    def register(cls):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, cls.__name__, cls)
        return cls

    @register
    class CacheTestSource(CacheTestNode):
        RETURN_TYPES = ("INT",)

        def run(self):
            calls["source"] += 1
            return (7,)

    @register
    class CacheTestSink(CacheTestSource):
        OUTPUT_NODE = True
        API_NODE = False

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("INT",)}}

        def run(self, value):
            calls["api" if self.API_NODE else "sink"] += 1
            return {"result": (value,), "ui": {"values": [value]}}

    @register
    class CacheTestAPISink(CacheTestSink):
        API_NODE = True

    server = SimpleNamespace(client_id=None, send_sync=lambda *args: None)
    executor = execution.PromptExecutor(server, execution.CacheType.RAM_PRESSURE, {"ram": 0, "ram_inactive": 0})
    return executor, calls, register


def evict_output(cache, node_id):
    key = cache.cache_key_set.get_data_key(node_id)
    cache.used_generation.pop(key)
    cache.timestamps.pop(key)
    return cache.cache.pop(key)


def execute_prompt(executor, prompt, prompt_id, *targets):
    executor.execute(deepcopy(prompt), prompt_id, execute_outputs=targets)
    assert executor.success, executor.status_messages


def test_cached_output_skips_evicted_upstream_and_survives_mid_prompt_eviction(execution_env):
    executor, calls, register = execution_env
    prompt = {
        "source": {"class_type": "CacheTestSource", "inputs": {}},
        "sink": {"class_type": "CacheTestSink", "inputs": {"value": ["source", 0]}},
    }
    execute_prompt(executor, prompt, "first", "sink")
    cache = executor.caches.outputs
    evict_output(cache, "source")
    cached = cache.get_local("sink")
    evicted = []

    @register
    class CacheTestEvict(CacheTestNode):
        OUTPUT_NODE = True

        def run(self):
            evicted.append((evict_output(cache, "sink"), cache.get_local("sink")))
            return ()

    prompt["evict"] = {"class_type": "CacheTestEvict", "inputs": {}}
    execute_prompt(executor, prompt, "second", "evict", "sink")
    assert evicted == [(cached, None)]
    assert calls == {"source": 1, "sink": 1}
    assert executor.history_result["outputs"]["sink"] == {"values": [7]}
    key = cache.cache_key_set.get_data_key("sink")
    assert cache.cache[key] is cached
    assert cache.used_generation[key] == cache.generation
    assert key in cache.timestamps


def test_force_output_rerun_linked_api_partial_execution_still_runs_upstream_saver(execution_env, monkeypatch):
    executor, calls, _ = execution_env
    monkeypatch.setattr(args, "force_output_rerun", True)
    prompt = {
        "source": {"class_type": "CacheTestSource", "inputs": {}},
        "saver": {"class_type": "CacheTestSink", "inputs": {"value": ["source", 0]}},
        "api": {"class_type": "CacheTestAPISink", "inputs": {"value": ["saver", 0]}},
    }
    execute_prompt(executor, prompt, "first", "saver", "api")
    assert calls == {"source": 1, "sink": 1, "api": 1}
    evict_output(executor.caches.outputs, "source")
    execute_prompt(executor, prompt, "second", "api")
    assert calls == {"source": 2, "sink": 2, "api": 1}
    assert executor.history_result["outputs"]["api"] == {"values": [7]}


def test_cached_subgraph_output_skips_evicted_upstream(execution_env):
    executor, calls, register = execution_env

    @register
    class CacheTestExpand(CacheTestNode):
        OUTPUT_NODE = True

        @classmethod
        def IS_CHANGED(cls):
            return float("NaN")

        def run(self):
            calls["expand"] += 1
            graph = GraphBuilder(prefix="sub")
            source = graph.node("CacheTestSource", id="_source")
            graph.node("CacheTestSink", id="_sink", value=source.out(0))
            return {"result": (), "expand": graph.finalize()}

    prompt = {"expand": {"class_type": "CacheTestExpand", "inputs": {}}}
    execute_prompt(executor, prompt, "first", "expand")
    cache = executor.caches.outputs
    evict_output(cache, "sub_source")
    assert cache.get_local("sub_sink") is not None
    execute_prompt(executor, prompt, "second", "expand")
    assert calls == {"expand": 2, "source": 1, "sink": 1}
    assert executor.history_result["outputs"]["sub_sink"] == {"values": [7]}
