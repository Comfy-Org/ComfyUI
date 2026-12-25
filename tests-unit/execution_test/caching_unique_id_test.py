"""Tests for include_unique_id_in_input / _is_unique_id_value in caching.py.

Issue: V3 nodes that declare the hidden unique_id input are not keyed by node id
in the cache because V3 encodes hidden values as one-element tuples ("UNIQUE_ID",)
instead of the plain string "UNIQUE_ID" used by V1 nodes.

Ref: https://github.com/Comfy-Org/ComfyUI/issues/17994
"""

import sys
import types
import pytest

# ---------------------------------------------------------------------------
# Lightweight stubs so importing comfy_execution.caching doesn't pull in
# torch / CUDA / the full ComfyUI boot sequence.
#
# Strategy:
#  1. Record which keys are absent from sys.modules before we start.
#  2. Inject stubs only for those absent keys.
#  3. Import the symbols under test.
#  4. Remove exactly the keys we added so later test modules in the same
#     pytest session resolve to the real packages (fixes the CodeRabbit
#     observation that module-level stubs leak into later test modules).
# ---------------------------------------------------------------------------

import importlib.util  # noqa: E401

def _inject(name, _added: list, **attrs):
    """Insert a stub into sys.modules only if the key is not yet present.

    Appends *name* to *_added* when a new entry is created so the caller
    can remove it after the import-under-test completes.
    """
    if name not in sys.modules:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        _added.append(name)
    else:
        # Already present — patch only missing attrs, don't record for removal.
        for k, v in attrs.items():
            if not hasattr(sys.modules[name], k):
                setattr(sys.modules[name], k, v)
    return sys.modules[name]

_injected: list = []  # names added solely by this module

# --- 'nodes' stub ---
_nodes_stub = _inject("nodes", _injected, NODE_CLASS_MAPPINGS={})

# --- 'torch' stub ---
_torch_stub = _inject("torch", _injected)
if not hasattr(_torch_stub, "Tensor"):
    _torch_stub.Tensor = type("Tensor", (), {})

# --- comfy sub-modules ---
_inject("comfy", _injected)
_inject("comfy.model_patcher", _injected, is_model_patcher_output=lambda _: False)
_inject("comfy.system_memory", _injected, virtual_memory_available=lambda: float("inf"))

# --- comfy_execution sub-modules ---
# Seed the real package object (clean __init__) so Python can find caching.py
# on disk, then stub only the two sub-modules whose transitive imports fail.
_ce_spec = importlib.util.find_spec("comfy_execution")
if _ce_spec and "comfy_execution" not in sys.modules:
    _ce_pkg = types.ModuleType("comfy_execution")
    _ce_pkg.__path__ = list(_ce_spec.submodule_search_locations or [])
    _ce_pkg.__package__ = "comfy_execution"
    sys.modules["comfy_execution"] = _ce_pkg
    _injected.append("comfy_execution")

_inject("comfy_execution.graph", _injected, DynamicPrompt=object)
_inject("comfy_execution.graph_utils", _injected,
        is_link=lambda v: isinstance(v, list) and len(v) == 2)

# --- Import the symbols under test ---
from comfy_execution.caching import (  # noqa: E402
    _is_unique_id_value,
    include_unique_id_in_input,
    NODE_CLASS_CONTAINS_UNIQUE_ID,
)

# --- Clean up: remove only the stubs WE added so later test modules see
#     the real packages when collected in the same pytest session. ---
for _name in _injected:
    sys.modules.pop(_name, None)
del _injected


# ---------------------------------------------------------------------------
# _is_unique_id_value — low-level helper
# ---------------------------------------------------------------------------

class TestIsUniqueIdValue:
    def test_plain_string_v1(self):
        """V1 format: bare 'UNIQUE_ID' string."""
        assert _is_unique_id_value("UNIQUE_ID") is True

    def test_one_element_tuple_v3(self):
        """V3 format: one-element tuple ('UNIQUE_ID',)."""
        assert _is_unique_id_value(("UNIQUE_ID",)) is True

    def test_one_element_list_v3(self):
        """List variant should also be accepted."""
        assert _is_unique_id_value(["UNIQUE_ID"]) is True

    def test_tuple_with_extra_elements(self):
        """Tuple whose first element is UNIQUE_ID should still match."""
        assert _is_unique_id_value(("UNIQUE_ID", {"some": "option"})) is True

    def test_other_string(self):
        assert _is_unique_id_value("PROMPT") is False

    def test_tuple_other_value(self):
        assert _is_unique_id_value(("PROMPT",)) is False

    def test_empty_tuple(self):
        assert _is_unique_id_value(()) is False

    def test_none(self):
        assert _is_unique_id_value(None) is False

    def test_int(self):
        assert _is_unique_id_value(42) is False


# ---------------------------------------------------------------------------
# Minimal node stubs used by include_unique_id_in_input tests
# ---------------------------------------------------------------------------

class _V1UidNode:
    """Simulates a classic V1 node with 'hidden': {'unique_id': 'UNIQUE_ID'}."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"x": ("INT",)}, "hidden": {"unique_id": "UNIQUE_ID"}}


class _V3UidNode:
    """Simulates a V3 node whose INPUT_TYPES wraps hidden values as tuples."""
    @classmethod
    def INPUT_TYPES(cls):
        # V3 schema stores hidden inputs as one-element tuples
        return {"required": {"x": ("INT",)}, "hidden": {"unique_id": ("UNIQUE_ID",)}}


class _NoUidNode:
    """Node with no hidden unique_id."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"x": ("INT",)}}


class _NoHiddenNode:
    """Node with no hidden section at all."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}


@pytest.fixture(autouse=True)
def _register_and_clean():
    """Register test nodes and ensure the per-class cache is cleared between tests."""
    _nodes_stub.NODE_CLASS_MAPPINGS["_V1UidNode"] = _V1UidNode
    _nodes_stub.NODE_CLASS_MAPPINGS["_V3UidNode"] = _V3UidNode
    _nodes_stub.NODE_CLASS_MAPPINGS["_NoUidNode"] = _NoUidNode
    _nodes_stub.NODE_CLASS_MAPPINGS["_NoHiddenNode"] = _NoHiddenNode
    NODE_CLASS_CONTAINS_UNIQUE_ID.clear()
    yield
    NODE_CLASS_CONTAINS_UNIQUE_ID.clear()
    for key in ("_V1UidNode", "_V3UidNode", "_NoUidNode", "_NoHiddenNode"):
        _nodes_stub.NODE_CLASS_MAPPINGS.pop(key, None)


# ---------------------------------------------------------------------------
# include_unique_id_in_input — integration tests
# ---------------------------------------------------------------------------

class TestIncludeUniqueIdInInput:
    def test_v1_node_returns_true(self):
        assert include_unique_id_in_input("_V1UidNode") is True

    def test_v3_node_returns_true(self):
        """Core regression test: V3 tuple format must also return True."""
        assert include_unique_id_in_input("_V3UidNode") is True

    def test_node_without_unique_id_returns_false(self):
        assert include_unique_id_in_input("_NoUidNode") is False

    def test_node_without_hidden_section_returns_false(self):
        assert include_unique_id_in_input("_NoHiddenNode") is False

    def test_result_is_cached(self):
        """Second call must return the cached value without re-inspecting INPUT_TYPES."""
        include_unique_id_in_input("_V3UidNode")
        assert "_V3UidNode" in NODE_CLASS_CONTAINS_UNIQUE_ID
        # Poison the mapping — cache must still return True
        _nodes_stub.NODE_CLASS_MAPPINGS["_V3UidNode"] = _NoUidNode
        assert include_unique_id_in_input("_V3UidNode") is True
