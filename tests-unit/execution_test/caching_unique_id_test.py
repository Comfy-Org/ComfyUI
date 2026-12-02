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
#  1. Inject stubs for every *leaf* sub-module that caching.py imports
#     directly (nodes, torch, comfy.*, comfy_execution.graph, …) into
#     sys.modules BEFORE the real caching module is imported.
#  2. Never overwrite a top-level package that Python already resolved —
#     only replace its problematic sub-modules.
# ---------------------------------------------------------------------------

def _inject(name, **attrs):
    """Inject a stub module into sys.modules only if not already present."""
    if name not in sys.modules:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
    else:
        # Module exists; just patch missing attributes.
        for k, v in attrs.items():
            if not hasattr(sys.modules[name], k):
                setattr(sys.modules[name], k, v)
    return sys.modules[name]

# --- 'nodes' stub ---
_nodes_stub = _inject("nodes", NODE_CLASS_MAPPINGS={})

# --- 'torch' stub ---
# caching.py uses torch.Tensor; replace only if torch isn't installed.
_torch_stub = _inject("torch")
if not hasattr(_torch_stub, "Tensor"):
    _torch_stub.Tensor = type("Tensor", (), {})

# --- comfy sub-modules ---
# Inject fake parent first so Python treats it as a package.
_inject("comfy")
_inject("comfy.model_patcher", is_model_patcher_output=lambda _: False)
_inject("comfy.system_memory", virtual_memory_available=lambda: float("inf"))

# --- comfy_execution sub-modules ---
# Import the real top-level package first (its __init__.py is clean),
# then inject stubs for the sub-modules whose transitive imports would fail.
import importlib, importlib.util  # noqa: E401
_ce_spec = importlib.util.find_spec("comfy_execution")
if _ce_spec and "comfy_execution" not in sys.modules:
    # Load the package object without executing __init__ side-effects
    _ce_pkg = types.ModuleType("comfy_execution")
    _ce_pkg.__path__ = list(_ce_spec.submodule_search_locations or [])
    _ce_pkg.__package__ = "comfy_execution"
    sys.modules["comfy_execution"] = _ce_pkg

# Now stub the two sub-modules caching.py imports from comfy_execution
_inject("comfy_execution.graph", DynamicPrompt=object)
_inject("comfy_execution.graph_utils",
        is_link=lambda v: isinstance(v, list) and len(v) == 2)

# Now it is safe to import the symbols under test.
from comfy_execution.caching import (  # noqa: E402
    _is_unique_id_value,
    include_unique_id_in_input,
    NODE_CLASS_CONTAINS_UNIQUE_ID,
)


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
