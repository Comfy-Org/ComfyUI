"""Tests for NodeReplaceManager registration behavior."""
import asyncio
import importlib
import json
import sys
import types

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from comfy_api.latest import io


@pytest.fixture
def NodeReplaceManager(monkeypatch):
    """Provide NodeReplaceManager with `nodes` stubbed.

    `app.node_replace_manager` does `import nodes` at module level, which pulls in
    torch + the full ComfyUI graph. register() doesn't actually need it, so we
    stub `nodes` per-test (via monkeypatch so it's torn down) and reload the
    module so it picks up the stub instead of any cached real import.
    """
    fake_nodes = types.ModuleType("nodes")
    fake_nodes.NODE_CLASS_MAPPINGS = {}
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes)
    monkeypatch.delitem(sys.modules, "app.node_replace_manager", raising=False)
    module = importlib.import_module("app.node_replace_manager")
    yield module.NodeReplaceManager
    # Drop the freshly-imported module so the next test (or a later real import
    # of `nodes`) starts from a clean slate.
    sys.modules.pop("app.node_replace_manager", None)


class FakeNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {})}, "optional": {"count": ("INT", {"min": -10, "max": 10})}}


class FakeNodeReplace:
    """Lightweight stand-in for comfy_api.latest._io.NodeReplace."""
    def __init__(self, new_node_id, old_node_id, old_widget_ids=None,
                 input_mapping=None, output_mapping=None, old_pack=None, kind="unknown"):
        self.new_node_id = new_node_id
        self.old_node_id = old_node_id
        self.old_widget_ids = old_widget_ids
        self.input_mapping = input_mapping
        self.output_mapping = output_mapping
        self.old_pack = old_pack
        self.kind = kind

    installed_only = io.NodeReplace.installed_only

    def as_dict(self):
        return {"new_node_id": self.new_node_id, "old_pack": self.old_pack, "kind": self.kind}


def test_register_adds_replacement(NodeReplaceManager):
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="NewNode", old_node_id="OldNode"))
    assert manager.has_replacement("OldNode")
    assert len(manager.get_replacement("OldNode")) == 1


def test_register_allows_multiple_alternatives_for_same_old_node(NodeReplaceManager):
    """Different new_node_ids for the same old_node_id should all be kept."""
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="AltA", old_node_id="OldNode"))
    manager.register(FakeNodeReplace(new_node_id="AltB", old_node_id="OldNode"))
    replacements = manager.get_replacement("OldNode")
    assert len(replacements) == 2
    assert {r.new_node_id for r in replacements} == {"AltA", "AltB"}


def test_register_is_idempotent_for_duplicate_pair(NodeReplaceManager):
    """Re-registering the same (old_node_id, new_node_id) should be a no-op."""
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="NewNode", old_node_id="OldNode"))
    manager.register(FakeNodeReplace(new_node_id="NewNode", old_node_id="OldNode"))
    manager.register(FakeNodeReplace(new_node_id="NewNode", old_node_id="OldNode"))
    assert len(manager.get_replacement("OldNode")) == 1


def test_register_idempotent_preserves_first_registration(NodeReplaceManager):
    """First registration wins; later duplicates with different mappings are ignored."""
    manager = NodeReplaceManager()
    first = FakeNodeReplace(
        new_node_id="NewNode", old_node_id="OldNode",
        input_mapping=[{"new_id": "a", "old_id": "x"}],
    )
    second = FakeNodeReplace(
        new_node_id="NewNode", old_node_id="OldNode",
        input_mapping=[{"new_id": "b", "old_id": "y"}],
    )
    manager.register(first)
    manager.register(second)
    replacements = manager.get_replacement("OldNode")
    assert len(replacements) == 1
    assert replacements[0] is first


def test_register_dedupe_does_not_affect_other_old_nodes(NodeReplaceManager):
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="NewA", old_node_id="OldA"))
    manager.register(FakeNodeReplace(new_node_id="NewA", old_node_id="OldA"))
    manager.register(FakeNodeReplace(new_node_id="NewB", old_node_id="OldB"))
    assert len(manager.get_replacement("OldA")) == 1
    assert len(manager.get_replacement("OldB")) == 1


def test_register_keeps_same_type_from_different_packs(NodeReplaceManager):
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="PrimitiveString", old_node_id="StringConstant", old_pack="pack-a"))
    manager.register(FakeNodeReplace(new_node_id="PrimitiveString", old_node_id="StringConstant", old_pack="pack-b"))
    assert {r.old_pack for r in manager.get_replacement("StringConstant")} == {"pack-a", "pack-b"}


@pytest.mark.parametrize("entry_packs, node_pack, expected", [
    (["pack-a", "pack-b"], "pack-b", "New-pack-b"),
    (["pack-a", "pack-b"], "pack-c", None),
    (["pack-a", "pack-b"], None, None),
    (["pack-a", None], "pack-z", "New-None"),
    (["pack-a", None], "pack-a", "New-pack-a"),
    (["pack-a"], None, "New-pack-a"),
    (["pack-a"], "pack-b", None),
])
def test_select_replacement_matches_node_pack(NodeReplaceManager, entry_packs, node_pack, expected):
    manager = NodeReplaceManager()
    for pack in entry_packs:
        manager.register(FakeNodeReplace(new_node_id=f"New-{pack}", old_node_id="Old", old_pack=pack))
    selected = manager.select_replacement("Old", node_pack)
    assert (selected.new_node_id if selected else None) == expected


def test_apply_replacements_selects_by_prompt_pack(NodeReplaceManager):
    nodes = sys.modules["nodes"]
    nodes.NODE_CLASS_MAPPINGS = {"NewA": FakeNode, "NewB": FakeNode}
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="NewA", old_node_id="Old", old_pack="pack-a",
                                     input_mapping=[{"new_id": "value", "old_id": "string"}]))
    manager.register(FakeNodeReplace(new_node_id="NewB", old_node_id="Old", old_pack="pack-b",
                                     input_mapping=[{"new_id": "value", "old_id": "string"}]))
    prompt = {
        "1": {"class_type": "Old", "inputs": {"string": "hi"}, "_meta": {"cnr_id": "pack-b"}},
        "2": {"class_type": "Old", "inputs": {"string": "yo"}, "_meta": {"aux_id": "pack-a"}},
    }
    manager.apply_replacements(prompt)
    assert prompt["1"]["class_type"] == "NewB"
    assert prompt["2"]["class_type"] == "Old"
    assert prompt["1"]["inputs"] == {"value": "hi"}


@pytest.mark.parametrize("count, expected", [(10, "New"), (-10, "New"), (11, "Old"), (-11, "Old")])
def test_apply_replacements_skips_values_outside_new_range(NodeReplaceManager, count, expected):
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {"New": FakeNode}
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="New", old_node_id="Old",
                                     input_mapping=[{"new_id": "count", "old_id": "n"}]))
    prompt = {"1": {"class_type": "Old", "inputs": {"n": count}}}
    manager.apply_replacements(prompt)
    assert prompt["1"]["class_type"] == expected


@pytest.mark.parametrize("kind", ["compatibility", "restore"])
def test_apply_replacements_never_applies_installed_only_entries(NodeReplaceManager, kind):
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {"Compat": FakeNode, "New": FakeNode}
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="Compat", old_node_id="Old", old_pack="pack-a", kind=kind))
    manager.register(FakeNodeReplace(new_node_id="Compat", old_node_id="OnlyCompat", old_pack="pack-a", kind=kind))
    manager.register(FakeNodeReplace(new_node_id="New", old_node_id="Old", old_pack="pack-a", kind="equivalent",
                                     input_mapping=[{"new_id": "value", "old_id": "value"}]))
    prompt = {
        "1": {"class_type": "Old", "inputs": {"value": "hi"}, "_meta": {"cnr_id": "pack-a"}},
        "2": {"class_type": "OnlyCompat", "inputs": {"value": "hi"}, "_meta": {"cnr_id": "pack-a"}},
        "3": {"class_type": "OnlyCompat", "inputs": {"value": "hi"}},
        "4": {"class_type": "Old", "inputs": {"value": "hi"}},
    }
    manager.apply_replacements(prompt)
    assert [prompt[node_id]["class_type"] for node_id in "1234"] == ["New", "OnlyCompat", "OnlyCompat", "New"]


def test_select_replacement_counts_installed_only_entries_as_pack_evidence(NodeReplaceManager):
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {"Compat": FakeNode, "New": FakeNode}
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="Compat", old_node_id="Old", old_pack="pack-a", kind="compatibility"))
    manager.register(FakeNodeReplace(new_node_id="New", old_node_id="Old", old_pack="pack-b", kind="equivalent",
                                     input_mapping=[{"new_id": "value", "old_id": "value"}]))
    prompt = {"1": {"class_type": "Old", "inputs": {"value": "hi"}}}
    manager.apply_replacements(prompt)
    assert prompt["1"]["class_type"] == "Old"


def test_select_replacement_ignores_an_installed_only_entry_without_a_pack_as_evidence(NodeReplaceManager):
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {"Compat": FakeNode, "New": FakeNode}
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="Compat", old_node_id="Old", kind="compatibility"))
    manager.register(FakeNodeReplace(new_node_id="New", old_node_id="Old", old_pack="pack-a", kind="equivalent",
                                     input_mapping=[{"new_id": "value", "old_id": "value"}]))
    prompt = {"1": {"class_type": "Old", "inputs": {"value": "hi"}}}
    manager.apply_replacements(prompt)
    assert prompt["1"]["class_type"] == "New"


def served(manager, query=""):
    routes = web.RouteTableDef()
    manager.add_routes(routes)
    handler = next(route.handler for route in routes if route.path == "/node_replacements")
    response = asyncio.run(handler(make_mocked_request("GET", f"/node_replacements{query}")))
    return {old: [entry["new_node_id"] for entry in entries] for old, entries in json.loads(response.text).items()}


@pytest.mark.parametrize("query, expected", [
    pytest.param("", {"Old": ["New"]}, id="bare-route-serves-todays-kinds-only"),
    pytest.param("?kinds=compatibility,restored", {"Old": ["New", "Old (Compat)"], "OnlyCompat": ["Only (Compat)"]},
                 id="requested-kinds-are-added-and-unknown-ones-ignored"),
    pytest.param("?kinds=restore", {"Old": ["New"], "Old (Compat)": ["Old"]}, id="restore-is-served-on-request"),
    pytest.param("?kinds=compatibility&kinds=%20restore",
                 {"Old": ["New", "Old (Compat)"], "OnlyCompat": ["Only (Compat)"], "Old (Compat)": ["Old"]},
                 id="repeated-and-spaced-kinds-are-read"),
])
def test_node_replacements_route_serves_installed_only_entries_only_to_clients_that_ask(NodeReplaceManager, query, expected):
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="New", old_node_id="Old", old_pack="pack-a", kind="equivalent"))
    manager.register(FakeNodeReplace(new_node_id="Old (Compat)", old_node_id="Old", old_pack="pack-a",
                                     kind="compatibility"))
    manager.register(FakeNodeReplace(new_node_id="Only (Compat)", old_node_id="OnlyCompat", old_pack="pack-a",
                                     kind="compatibility"))
    manager.register(FakeNodeReplace(new_node_id="Old", old_node_id="Old (Compat)", old_pack="compat-pack",
                                     kind="restore"))
    assert served(manager, query) == expected


class PackOwnReplacement:
    """A replacement object a pack builds itself and passes to register(), without NodeReplace."""
    def __init__(self, new_node_id, old_node_id):
        self.new_node_id = new_node_id
        self.old_node_id = old_node_id
        self.input_mapping = None
        self.output_mapping = None

    def as_dict(self):
        return {"new_node_id": self.new_node_id, "old_node_id": self.old_node_id}


@pytest.mark.parametrize("query, expected", [
    pytest.param("", {"Old": ["New", "Pack New"]}, id="bare-route"),
    pytest.param("?kinds=compatibility", {"Old": ["New", "Old (Compat)", "Pack New"]}, id="with-kinds"),
])
def test_a_packs_own_replacement_object_is_served_like_a_default_entry(NodeReplaceManager, query, expected):
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="New", old_node_id="Old", old_pack="pack-a"))
    manager.register(FakeNodeReplace(new_node_id="Old (Compat)", old_node_id="Old", old_pack="pack-a",
                                     kind="compatibility"))
    manager.register(PackOwnReplacement(new_node_id="Pack New", old_node_id="Old"))
    assert served(manager, query) == expected


def test_a_packs_own_replacement_object_is_applied_like_a_default_entry(NodeReplaceManager):
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {"Pack New": FakeNode}
    manager = NodeReplaceManager()
    manager.register(FakeNodeReplace(new_node_id="Old (Compat)", old_node_id="Old", old_pack="pack-a",
                                     kind="compatibility"))
    manager.register(PackOwnReplacement(new_node_id="Pack New", old_node_id="Old"))
    manager.register(PackOwnReplacement(new_node_id="Pack New", old_node_id="Old"))
    prompt = {"1": {"class_type": "Old", "inputs": {}, "_meta": {"cnr_id": "pack-a"}},
              "2": {"class_type": "Old", "inputs": {}}}
    manager.apply_replacements(prompt)
    assert [node["class_type"] for node in prompt.values()] == ["Pack New", "Pack New"]
    assert len(manager.get_replacement("Old")) == 2


@pytest.mark.parametrize("installed_only, query, expected", [
    pytest.param(True, "", {}, id="true-is-hidden"),
    pytest.param(True, "?kinds=compatibility", {"Old": ["Pack New"]}, id="true-is-served-on-request"),
    pytest.param("no", "", {"Old": ["Pack New"]}, id="string"),
    pytest.param(lambda: True, "", {"Old": ["Pack New"]}, id="method"),
])
def test_only_a_true_installed_only_hides_a_packs_own_object(NodeReplaceManager, installed_only, query, expected):
    manager = NodeReplaceManager()
    entry = PackOwnReplacement(new_node_id="Pack New", old_node_id="Old")
    entry.installed_only = installed_only
    entry.kind = "compatibility"
    manager.register(entry)
    assert served(manager, query) == expected


@pytest.mark.parametrize("query", ["", "?kinds=compatibility,restore"])
def test_a_packs_own_object_marked_installed_only_without_a_kind_is_never_served(NodeReplaceManager, query):
    manager = NodeReplaceManager()
    entry = PackOwnReplacement(new_node_id="Pack New", old_node_id="Old")
    entry.installed_only = True
    manager.register(entry)
    assert served(manager, query) == {}
