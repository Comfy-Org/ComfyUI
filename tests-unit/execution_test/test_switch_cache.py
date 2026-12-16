"""Cache keys for literal selectors in the built-in sampling graph."""

import asyncio
from copy import deepcopy

import pytest
import torch
from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
import nodes
from comfy_execution.caching import CacheKeySetInputSignature
from comfy_execution.graph import DynamicPrompt
from comfy_extras.nodes_logic import SwitchNode
from comfy_extras.nodes_primitive import Boolean, Int, String


@pytest.fixture
def graph(monkeypatch):
    for name, cls in [("ComfySwitchNode", SwitchNode), ("PrimitiveString", String),
                      ("PrimitiveBoolean", Boolean), ("PrimitiveInt", Int)]:
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, cls)

    def node(class_type, **inputs):
        return {"class_type": class_type, "inputs": inputs}

    return {
        "a": node("PrimitiveInt", value=11),
        "b": node("PrimitiveInt", value=13),
        "flag": node("PrimitiveBoolean", value=True),
        "s": node("ComfySwitchNode", switch=False, on_false=["a", 0], on_true=["b", 0]),
        "sample": node("KSampler", seed=["s", 0]),
        "decode": node("VAEDecode", samples=["sample", 0]),
        "save": node("SaveImage", images=["decode", 0]),
    }


def keys(graph):
    original = deepcopy(graph)
    prompt = DynamicPrompt(graph)
    cache = CacheKeySetInputSignature(prompt, list(graph), execution.IsChangedCache("test", prompt, None))
    asyncio.run(cache.add_keys(graph))
    assert graph == original and not prompt.node_overrides
    return {name: cache.get_data_key(name) for name in graph}


@pytest.mark.parametrize("selected", [True, False])
def test_inactive_seed_only_changes_output_metadata(graph, selected):
    graph["s"]["inputs"]["switch"] = selected
    before = keys(graph)
    graph["a" if selected else "b"]["inputs"]["value"] += 1
    after = keys(graph)
    for name in ("s", "sample", "decode"):
        assert after[name] == before[name]
    assert after["save"] != before["save"]
    graph["a" if not selected else "b"]["inputs"]["value"] += 1
    assert keys(graph)["sample"] != after["sample"]
    graph["s"]["inputs"]["switch"] = not selected
    assert keys(graph)["sample"] != after["sample"]


def test_inactive_text(graph):
    for key in ("a", "b"):
        graph[key] = {"class_type": "PrimitiveString", "inputs": {"value": key}}
    graph["encode"] = {"class_type": "CLIPTextEncode", "inputs": {"text": ["s", 0]}}
    graph["sample"]["inputs"] = {"positive": ["encode", 0]}
    before = keys(graph)
    graph["b"]["inputs"]["value"] = "changed"
    assert keys(graph)["sample"] == before["sample"]


@pytest.mark.parametrize("case", ["linked", "shared", "replacement", "primitive", "missing", "wrong_type"])
def test_keep_other_dependencies(graph, monkeypatch, case):
    if case == "linked":
        graph["s"]["inputs"]["switch"] = ["flag", 0]
    elif case == "shared":
        graph["sample"]["inputs"]["steps"] = ["b", 0]
    elif case == "replacement":
        class Replacement(SwitchNode):
            pass
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "ComfySwitchNode", Replacement)
    elif case == "primitive":
        class ReplacementInt(Int):
            pass
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "PrimitiveInt", ReplacementInt)
    elif case == "missing":
        del graph["s"]["inputs"]["on_false"]
    elif case == "wrong_type":
        graph["a"]["inputs"]["value"] = True
    before = keys(graph)
    graph["b"]["inputs"]["value"] += 1
    assert keys(graph)["sample"] != before["sample"]
