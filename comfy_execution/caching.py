import asyncio
import bisect
import logging
import time
import numpy
import torch
from typing import Mapping, Dict
from comfy.model_patcher import is_model_patcher_output
from comfy.system_memory import virtual_memory_available
from comfy_execution.graph import DynamicPrompt
from comfy_execution.utils import current_prompt_id
from abc import ABC, abstractmethod

import nodes

from comfy_execution.graph_utils import is_link

NODE_CLASS_CONTAINS_UNIQUE_ID: Dict[str, bool] = {}


def include_unique_id_in_input(class_type: str) -> bool:
    if class_type in NODE_CLASS_CONTAINS_UNIQUE_ID:
        return NODE_CLASS_CONTAINS_UNIQUE_ID[class_type]
    class_def = nodes.NODE_CLASS_MAPPINGS[class_type]
    NODE_CLASS_CONTAINS_UNIQUE_ID[class_type] = "UNIQUE_ID" in class_def.INPUT_TYPES().get("hidden", {}).values()
    return NODE_CLASS_CONTAINS_UNIQUE_ID[class_type]

class CacheKeySet(ABC):
    def __init__(self, dynprompt, node_ids, is_changed_cache):
        self.keys = {}
        self.subcache_keys = {}

    @abstractmethod
    async def add_keys(self, node_ids):
        raise NotImplementedError()

    def all_node_ids(self):
        return set(self.keys.keys())

    def get_used_keys(self):
        return self.keys.values()

    def get_used_subcache_keys(self):
        return self.subcache_keys.values()

    def get_data_key(self, node_id):
        return self.keys.get(node_id, None)

    def get_subcache_key(self, node_id):
        return self.subcache_keys.get(node_id, None)

class Unhashable:
    """Identity sentinel for values that cannot be represented safely in cache keys."""

    def __init__(self):
        # cache_provider._contains_self_unequal() follows .value so external
        # providers skip fail-closed keys before attempting serialization.
        self.value = float("NaN")


class _SignatureTuple(tuple):
    """Signature fragment that hashes its contents once.

    Equal to, and hashed like, a plain tuple with the same items, so external
    cache providers serialize it exactly as a tuple.
    """

    def __new__(cls, items):
        signature = super().__new__(cls, items)
        signature._hash = tuple.__hash__(signature)
        return signature

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if type(other) is _SignatureTuple and self._hash != other._hash:
            return False
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __reduce__(self):
        return (_SignatureTuple, (tuple(self),))


_PRIMITIVE_SIGNATURE_TYPES = (int, float, str, bool, bytes, type(None))
# Exact NumPy scalar types whose item() is an exact bool, int or float.
_NUMPY_SCALAR_SIGNATURE_TYPES = frozenset(numpy.dtype(code).type for code in "?bhilqBHILQefd")
_NUMPY_SCALAR_ITEM_TYPES = (bool, int, float)
_CONTAINER_SIGNATURE_TYPES = (dict, list, tuple, set, frozenset)
_MAX_SIGNATURE_DEPTH = 32
_MAX_SIGNATURE_CONTAINER_VISITS = 10_000
_MAX_IS_CHANGED_CONTAINER_VISITS = 64
_MAX_IS_CHANGED_DEPTH = 8
_FAILED_SIGNATURE = object()


def _normalize_primitive(obj):
    """Return (type, exact built-in value) for a supported primitive, else None."""
    obj_type = type(obj)
    if obj_type in _PRIMITIVE_SIGNATURE_TYPES:
        return obj_type, obj
    if obj_type in _NUMPY_SCALAR_SIGNATURE_TYPES:
        value = obj.item()
        if type(value) in _NUMPY_SCALAR_ITEM_TYPES:
            return obj_type, value
    return None


def _primitive_signature_value(obj, obj_type=None):
    """Return a canonical primitive value that preserves the exact Python type."""
    if obj_type is None:
        obj_type = type(obj)
    return ("primitive", obj_type.__module__, obj_type.__qualname__, obj)


def _primitive_signature_sort_key(obj, obj_type=None):
    """Return a deterministic ordering key for a primitive signature value."""
    if obj_type is None:
        obj_type = type(obj)
    value_type = type(obj)
    if value_type is str or value_type is bytes or value_type is int:
        return ("primitive", obj_type.__module__, obj_type.__qualname__, obj)
    return ("primitive", obj_type.__module__, obj_type.__qualname__, repr(obj))


def _canonicalize_signature_impl(
    obj,
    depth=0,
    max_depth=_MAX_SIGNATURE_DEPTH,
    active=None,
    memo=None,
    budget=None,
):
    """Canonicalize plain built-ins into a deterministic, hashable representation.

    Returns (value, sort_key, logical_size, height) or _FAILED_SIGNATURE.
    A repeated reference reuses its memoized result but is charged its full
    logical size and height, so the expanded representation that hashing,
    comparison and provider serialization walk stays within the limits.
    """
    if depth >= max_depth:
        return _FAILED_SIGNATURE

    primitive = _normalize_primitive(obj)
    if primitive is not None:
        obj_type, value = primitive
        return (
            _primitive_signature_value(value, obj_type),
            _primitive_signature_sort_key(value, obj_type),
            1,
            0,
        )

    obj_type = type(obj)
    if obj_type not in _CONTAINER_SIGNATURE_TYPES:
        return _FAILED_SIGNATURE

    if active is None:
        active = set()
    if memo is None:
        memo = {}
    if budget is None:
        budget = {"remaining": _MAX_SIGNATURE_CONTAINER_VISITS}

    obj_id = id(obj)
    if obj_id in memo:
        result = memo[obj_id]
        budget["remaining"] -= result[2]
        if budget["remaining"] < 0 or depth + result[3] >= max_depth:
            return _FAILED_SIGNATURE
        return result
    if obj_id in active:
        return _FAILED_SIGNATURE

    budget["remaining"] -= 1
    if budget["remaining"] < 0:
        return _FAILED_SIGNATURE

    active.add(obj_id)
    try:
        if obj_type is dict:
            try:
                items = list(obj.items())
            except RuntimeError:
                return _FAILED_SIGNATURE

            ordered_items = []
            for key, value in items:
                key_primitive = _normalize_primitive(key)
                if key_primitive is None:
                    return _FAILED_SIGNATURE
                key_type, key_value = key_primitive
                ordered_items.append(
                    (
                        _primitive_signature_sort_key(key_value, key_type),
                        _primitive_signature_value(key_value, key_type),
                        value,
                    )
                )

            ordered_items.sort(key=lambda item: item[0])
            for index in range(1, len(ordered_items)):
                if ordered_items[index - 1][0] == ordered_items[index][0]:
                    return _FAILED_SIGNATURE

            canonical_items = []
            canonical_sort_items = []
            size = 1
            height = 0
            for key_sort, key_value, value in ordered_items:
                value_result = _canonicalize_signature_impl(
                    value,
                    depth + 1,
                    max_depth,
                    active,
                    memo,
                    budget,
                )
                if value_result is _FAILED_SIGNATURE:
                    return _FAILED_SIGNATURE
                value_value, value_sort, value_size, value_height = value_result
                canonical_items.append((key_value, value_value))
                canonical_sort_items.append((key_sort, value_sort))
                size += 1 + value_size
                height = max(height, 1 + value_height)

            result = (
                ("dict", tuple(canonical_items)),
                ("dict", tuple(canonical_sort_items)),
                size,
                height,
            )
        else:
            try:
                items = list(obj)
            except RuntimeError:
                return _FAILED_SIGNATURE

            child_results = []
            size = 1
            height = 0
            for item in items:
                child_result = _canonicalize_signature_impl(
                    item,
                    depth + 1,
                    max_depth,
                    active,
                    memo,
                    budget,
                )
                if child_result is _FAILED_SIGNATURE:
                    return _FAILED_SIGNATURE
                child_results.append(child_result)
                size += child_result[2]
                height = max(height, 1 + child_result[3])

            if obj_type is list or obj_type is tuple:
                container_tag = "list" if obj_type is list else "tuple"
                result = (
                    (container_tag, tuple(child[0] for child in child_results)),
                    (container_tag, tuple(child[1] for child in child_results)),
                    size,
                    height,
                )
            else:
                ordered_children = sorted(
                    ((child[1], child[0]) for child in child_results),
                    key=lambda item: item[0],
                )
                for index in range(1, len(ordered_children)):
                    if ordered_children[index - 1][0] == ordered_children[index][0]:
                        return _FAILED_SIGNATURE

                container_tag = "set" if obj_type is set else "frozenset"
                result = (
                    (container_tag, tuple(value for _, value in ordered_children)),
                    (container_tag, tuple(sort_key for sort_key, _ in ordered_children)),
                    size,
                    height,
                )
    finally:
        active.discard(obj_id)

    memo[obj_id] = result
    return result


def to_hashable(
    obj,
    max_nodes=_MAX_SIGNATURE_CONTAINER_VISITS,
    max_depth=_MAX_SIGNATURE_DEPTH,
):
    """Convert plain built-ins to a stable cache-key representation or fail closed."""
    try:
        result = _canonicalize_signature_impl(
            obj,
            max_depth=max_depth,
            budget={"remaining": max_nodes},
        )
    except (RuntimeError, ValueError):
        return Unhashable()

    if result is _FAILED_SIGNATURE:
        return Unhashable()
    return result[0]


def _shallow_is_changed_signature(value):
    """Canonicalize structured `is_changed` values with a deliberately small budget."""
    primitive = _normalize_primitive(value)
    if primitive is not None:
        value_type, primitive_value = primitive
        return _primitive_signature_value(primitive_value, value_type)
    value_type = type(value)
    if value_type not in _CONTAINER_SIGNATURE_TYPES:
        return Unhashable()

    canonical = to_hashable(
        value,
        max_nodes=_MAX_IS_CHANGED_CONTAINER_VISITS,
        max_depth=_MAX_IS_CHANGED_DEPTH,
    )
    if type(canonical) is Unhashable:
        return canonical

    if value_type is list or value_type is tuple:
        container_tag = "is_changed_list" if value_type is list else "is_changed_tuple"
        return (container_tag, canonical[1])

    return canonical

def _snapshot_input_items(inputs):
    """Capture a deterministic, canonical snapshot of a node input mapping."""
    try:
        input_items = list(inputs.items())
    except RuntimeError:
        return None

    if any(type(key) is not str for key, _ in input_items):
        return None
    input_items.sort(key=lambda item: item[0])

    snapshot = []
    for key, input_value in input_items:
        if is_link(input_value):
            snapshot.append((key, ("link", input_value[0], input_value[1])))
            continue

        value_signature = to_hashable(input_value)
        if type(value_signature) is Unhashable:
            return None
        snapshot.append((key, ("value", value_signature)))

    return tuple(snapshot)


def _snapshot_links(input_items):
    return [input_snapshot[1] for _, input_snapshot in input_items if input_snapshot[0] == "link"]


class _NodeSignatureParts:
    """Per-node signature fragments shared by every key that includes the node."""

    __slots__ = ("prefix", "entries", "link_ids")

    def __init__(self, prefix, entries, link_ids):
        self.prefix = prefix
        self.entries = entries
        self.link_ids = link_ids


class CacheKeySetID(CacheKeySet):
    def __init__(self, dynprompt, node_ids, is_changed_cache):
        super().__init__(dynprompt, node_ids, is_changed_cache)
        self.dynprompt = dynprompt

    async def add_keys(self, node_ids):
        for node_id in node_ids:
            if node_id in self.keys:
                continue
            if not self.dynprompt.has_node(node_id):
                continue
            node = self.dynprompt.get_node(node_id)
            self.keys[node_id] = (node_id, node["class_type"])
            self.subcache_keys[node_id] = (node_id, node["class_type"])

class CacheKeySetInputSignature(CacheKeySet):
    def __init__(self, dynprompt, node_ids, is_changed_cache):
        super().__init__(dynprompt, node_ids, is_changed_cache)
        self.dynprompt = dynprompt
        self.is_changed_cache = is_changed_cache

    def include_node_id_in_input(self) -> bool:
        return False

    async def add_keys(self, node_ids):
        pending = [
            node_id
            for node_id in dict.fromkeys(node_ids)
            if node_id not in self.keys and self.dynprompt.has_node(node_id)
        ]
        if not pending:
            return

        signatures = await self._get_node_signatures(self.dynprompt, pending)
        for node_id in pending:
            node = self.dynprompt.get_node(node_id)
            self.keys[node_id] = signatures[node_id]
            self.subcache_keys[node_id] = (node_id, node["class_type"])

    async def get_node_signature(self, dynprompt, node_id):
        signatures = await self._get_node_signatures(dynprompt, [node_id])
        return signatures[node_id]

    async def get_immediate_node_signature(self, dynprompt, node_id, ancestor_order_mapping):
        if not dynprompt.has_node(node_id):
            return [float("NaN")]
        node_parts = await self._collect_node_signature_parts(dynprompt, [node_id], follow_links=False)
        signature = self._build_immediate_signature(node_parts.get(node_id), ancestor_order_mapping)
        if type(signature) is Unhashable:
            return [float("NaN")]
        return list(signature)

    async def _get_node_signatures(self, dynprompt, node_ids):
        """Build the signatures of several nodes, canonicalizing each node's inputs once."""
        node_parts = await self._collect_node_signature_parts(dynprompt, node_ids, follow_links=True)
        signatures = {}
        for node_id in node_ids:
            ancestors = []
            order_mapping = {}
            self._walk_ordered_ancestry(
                lambda current_id: self._get_part_links(node_parts, current_id),
                node_id,
                ancestors,
                order_mapping,
            )
            signature = []
            for signature_node_id in [node_id] + ancestors:
                immediate = self._build_immediate_signature(
                    node_parts.get(signature_node_id),
                    order_mapping,
                )
                if type(immediate) is Unhashable:
                    signature = immediate
                    break
                signature.append(immediate)
            if type(signature) is not Unhashable:
                signature = _SignatureTuple(signature)
            signatures[node_id] = signature
        return signatures

    async def _collect_node_signature_parts(self, dynprompt, node_ids, follow_links):
        """Collect per-node signature fragments from inputs that stay unchanged across every await.

        Each node's inputs are snapshotted before its `is_changed` value is awaited and
        compared again once all awaits have finished. A node whose inputs changed, or whose
        inputs or `is_changed` value cannot be represented, maps to None and fails closed.
        """
        snapshots = {}
        is_changed_signatures = {}
        pending = list(reversed(node_ids))
        while pending:
            node_id = pending.pop()
            if node_id in snapshots or not dynprompt.has_node(node_id):
                continue
            input_items = _snapshot_input_items(dynprompt.get_node(node_id)["inputs"])
            snapshots[node_id] = input_items
            is_changed_signatures[node_id] = _shallow_is_changed_signature(
                await self.is_changed_cache.get(node_id)
            )
            if follow_links and input_items is not None:
                pending.extend(reversed(_snapshot_links(input_items)))

        node_parts = {}
        for node_id, input_items in snapshots.items():
            node_parts[node_id] = None
            if input_items is None or not dynprompt.has_node(node_id):
                continue
            node = dynprompt.get_node(node_id)
            if _snapshot_input_items(node["inputs"]) != input_items:
                continue
            is_changed_signature = is_changed_signatures[node_id]
            if type(is_changed_signature) is Unhashable:
                continue
            node_parts[node_id] = self._build_node_signature_parts(
                node_id,
                node["class_type"],
                is_changed_signature,
                input_items,
            )
        return node_parts

    def _build_node_signature_parts(self, node_id, class_type, is_changed_signature, input_items):
        class_def = nodes.NODE_CLASS_MAPPINGS[class_type]
        prefix = [class_type, _SignatureTuple(is_changed_signature)]
        if self.include_node_id_in_input() or (hasattr(class_def, "NOT_IDEMPOTENT") and class_def.NOT_IDEMPOTENT) or include_unique_id_in_input(class_type):
            prefix.append(node_id)

        entries = []
        for key, input_snapshot in input_items:
            if input_snapshot[0] == "link":
                _, ancestor_id, ancestor_socket = input_snapshot
                entries.append((key, ancestor_id, ancestor_socket))
            else:
                entries.append(_SignatureTuple((key, _SignatureTuple(input_snapshot[1]))))
        return _NodeSignatureParts(tuple(prefix), tuple(entries), _snapshot_links(input_items))

    @staticmethod
    def _get_part_links(node_parts, node_id):
        parts = node_parts.get(node_id)
        if parts is None:
            return None
        return parts.link_ids

    @staticmethod
    def _build_immediate_signature(parts, ancestor_order_mapping):
        if parts is None:
            return Unhashable()
        signature = list(parts.prefix)
        for entry in parts.entries:
            if type(entry) is _SignatureTuple:
                signature.append(entry)
                continue
            key, ancestor_id, ancestor_socket = entry
            ancestor_index = ancestor_order_mapping.get(ancestor_id)
            if ancestor_index is None:
                return Unhashable()
            signature.append((key, ("ANCESTOR", ancestor_index, ancestor_socket)))
        return _SignatureTuple(signature)

    # This function returns a list of all ancestors of the given node. The order of the list is
    # deterministic based on which specific inputs the ancestor is connected by.
    def get_ordered_ancestry(self, dynprompt, node_id):
        ancestors = []
        order_mapping = {}
        self.get_ordered_ancestry_internal(dynprompt, node_id, ancestors, order_mapping)
        return ancestors, order_mapping

    def get_ordered_ancestry_internal(self, dynprompt, node_id, ancestors, order_mapping):
        def live_links(current_id):
            if not dynprompt.has_node(current_id):
                return None
            inputs = dynprompt.get_node(current_id)["inputs"]
            return [inputs[key][0] for key in sorted(inputs.keys()) if is_link(inputs[key])]

        self._walk_ordered_ancestry(live_links, node_id, ancestors, order_mapping)

    @staticmethod
    def _walk_ordered_ancestry(get_links, node_id, ancestors, order_mapping):
        link_ids = get_links(node_id)
        if link_ids is None:
            return
        for ancestor_id in link_ids:
            if ancestor_id in order_mapping:
                continue
            ancestors.append(ancestor_id)
            order_mapping[ancestor_id] = len(ancestors) - 1
            CacheKeySetInputSignature._walk_ordered_ancestry(get_links, ancestor_id, ancestors, order_mapping)

class BasicCache:
    def __init__(self, key_class, enable_providers=False):
        self.key_class = key_class
        self.enable_providers = enable_providers
        # Entries are shared between prompts; keys are resolved through the prompt bound for the
        # current execution context, so several in-flight prompts can use one cache.
        self.prompts: Dict[str | None, tuple[DynamicPrompt, CacheKeySet, object]] = {}
        self.ended = set()
        self.cache = {}
        self.subcaches = {}
        self._pending_store_tasks: set = set()

    @property
    def initialized(self):
        return current_prompt_id.get() in self.prompts

    @property
    def dynprompt(self) -> DynamicPrompt:
        return self.prompts[current_prompt_id.get()][0]

    @property
    def cache_key_set(self) -> CacheKeySet:
        return self.prompts[current_prompt_id.get()][1]

    @property
    def is_changed_cache(self):
        return self.prompts[current_prompt_id.get()][2]

    async def set_prompt(self, dynprompt, node_ids, is_changed_cache):
        for prompt_id in self.ended:
            self.prompts.pop(prompt_id, None)
        self.ended.clear()
        cache_key_set = self.key_class(dynprompt, node_ids, is_changed_cache)
        await cache_key_set.add_keys(node_ids)
        self.prompts[current_prompt_id.get()] = (dynprompt, cache_key_set, is_changed_cache)

    def end_prompt(self):
        """The prompt's entries stop being preserved; its binding stays readable until the next prompt binds."""
        self.ended.add(current_prompt_id.get())
        for subcache in self.subcaches.values():
            subcache.end_prompt()

    def all_node_ids(self):
        assert self.initialized
        node_ids = self.cache_key_set.all_node_ids()
        for subcache in self.subcaches.values():
            if subcache.initialized:
                node_ids = node_ids.union(subcache.all_node_ids())
        return node_ids

    def _clean_cache(self):
        preserve_keys = set()
        for _, cache_key_set, _ in self.prompts.values():
            preserve_keys.update(cache_key_set.get_used_keys())
        to_remove = []
        for key in self.cache:
            if key not in preserve_keys:
                to_remove.append(key)
        for key in to_remove:
            del self.cache[key]

    def _clean_subcaches(self):
        preserve_subcaches = set()
        for _, cache_key_set, _ in self.prompts.values():
            preserve_subcaches.update(cache_key_set.get_used_subcache_keys())

        to_remove = []
        for key in self.subcaches:
            if key not in preserve_subcaches:
                to_remove.append(key)
        for key in to_remove:
            del self.subcaches[key]

    def clean_unused(self):
        assert self.initialized
        self._clean_cache()
        self._clean_subcaches()

    def poll(self, **kwargs):
        pass

    def get_local(self, node_id):
        if not self.initialized:
            return None
        cache_key = self.cache_key_set.get_data_key(node_id)
        if cache_key in self.cache:
            return self.cache[cache_key]
        return None

    def set_local(self, node_id, value):
        assert self.initialized
        cache_key = self.cache_key_set.get_data_key(node_id)
        self.cache[cache_key] = value

    async def _set_immediate(self, node_id, value):
        assert self.initialized
        cache_key = self.cache_key_set.get_data_key(node_id)
        self.cache[cache_key] = value

        await self._notify_providers_store(node_id, cache_key, value)

    async def _get_immediate(self, node_id):
        if not self.initialized:
            return None
        cache_key = self.cache_key_set.get_data_key(node_id)

        if cache_key in self.cache:
            return self.cache[cache_key]

        external_result = await self._check_providers_lookup(node_id, cache_key)
        if external_result is not None:
            self.cache[cache_key] = external_result
            return external_result

        return None

    async def _notify_providers_store(self, node_id, cache_key, value):
        from comfy_execution.cache_provider import (
            _has_cache_providers, _get_cache_providers,
            CacheValue, _contains_self_unequal, _logger
        )

        if not self.enable_providers:
            return
        if not _has_cache_providers():
            return
        if not self._is_external_cacheable_value(value):
            return
        if _contains_self_unequal(cache_key):
            return

        context = self._build_context(node_id, cache_key)
        if context is None:
            return
        cache_value = CacheValue(outputs=value.outputs, ui=value.ui)

        for provider in _get_cache_providers():
            try:
                if provider.should_cache(context, cache_value):
                    task = asyncio.create_task(self._safe_provider_store(provider, context, cache_value))
                    self._pending_store_tasks.add(task)
                    task.add_done_callback(self._pending_store_tasks.discard)
            except Exception as e:
                _logger.warning(f"Cache provider {provider.__class__.__name__} error on store: {e}")

    @staticmethod
    async def _safe_provider_store(provider, context, cache_value):
        from comfy_execution.cache_provider import _logger
        try:
            await provider.on_store(context, cache_value)
        except Exception as e:
            _logger.warning(f"Cache provider {provider.__class__.__name__} async store error: {e}")

    async def _check_providers_lookup(self, node_id, cache_key):
        from comfy_execution.cache_provider import (
            _has_cache_providers, _get_cache_providers,
            CacheValue, _contains_self_unequal, _logger
        )

        if not self.enable_providers:
            return None
        if not _has_cache_providers():
            return None
        if _contains_self_unequal(cache_key):
            return None

        context = self._build_context(node_id, cache_key)
        if context is None:
            return None

        for provider in _get_cache_providers():
            try:
                if not provider.should_cache(context):
                    continue
                result = await provider.on_lookup(context)
                if result is not None:
                    if not isinstance(result, CacheValue):
                        _logger.warning(f"Provider {provider.__class__.__name__} returned invalid type")
                        continue
                    if not isinstance(result.outputs, (list, tuple)):
                        _logger.warning(f"Provider {provider.__class__.__name__} returned invalid outputs")
                        continue
                    from execution import CacheEntry
                    return CacheEntry(ui=result.ui, outputs=list(result.outputs))
            except Exception as e:
                _logger.warning(f"Cache provider {provider.__class__.__name__} error on lookup: {e}")

        return None

    def _is_external_cacheable_value(self, value):
        return hasattr(value, 'outputs') and hasattr(value, 'ui')

    def _get_class_type(self, node_id):
        if not self.initialized or not self.dynprompt:
            return ''
        try:
            return self.dynprompt.get_node(node_id).get('class_type', '')
        except Exception:
            return ''

    def _build_context(self, node_id, cache_key):
        from comfy_execution.cache_provider import CacheContext, _serialize_cache_key, _logger
        try:
            cache_key_hash = _serialize_cache_key(cache_key)
            if cache_key_hash is None:
                return None
            return CacheContext(
                node_id=node_id,
                class_type=self._get_class_type(node_id),
                cache_key_hash=cache_key_hash,
            )
        except Exception as e:
            _logger.warning(f"Failed to build cache context for node {node_id}: {e}")
            return None

    async def _ensure_subcache(self, node_id, children_ids):
        subcache_key = self.cache_key_set.get_subcache_key(node_id)
        subcache = self.subcaches.get(subcache_key, None)
        if subcache is None:
            subcache = BasicCache(self.key_class)
            self.subcaches[subcache_key] = subcache
        await subcache.set_prompt(self.dynprompt, children_ids, self.is_changed_cache)
        return subcache

    def _get_subcache(self, node_id):
        assert self.initialized
        subcache_key = self.cache_key_set.get_subcache_key(node_id)
        if subcache_key in self.subcaches:
            return self.subcaches[subcache_key]
        else:
            return None

    def recursive_debug_dump(self):
        result = []
        for key in self.cache:
            result.append({"key": key, "value": self.cache[key]})
        for key in self.subcaches:
            result.append({"subcache_key": key, "subcache": self.subcaches[key].recursive_debug_dump()})
        return result

class HierarchicalCache(BasicCache):
    def __init__(self, key_class, enable_providers=False):
        super().__init__(key_class, enable_providers=enable_providers)

    def _get_cache_for(self, node_id):
        assert self.dynprompt is not None
        parent_id = self.dynprompt.get_parent_node_id(node_id)
        if parent_id is None:
            return self

        hierarchy = []
        while parent_id is not None:
            hierarchy.append(parent_id)
            parent_id = self.dynprompt.get_parent_node_id(parent_id)

        cache = self
        for parent_id in reversed(hierarchy):
            cache = cache._get_subcache(parent_id)
            if cache is None:
                return None
        return cache

    async def get(self, node_id):
        cache = self._get_cache_for(node_id)
        if cache is None:
            return None
        return await cache._get_immediate(node_id)

    def get_local(self, node_id):
        cache = self._get_cache_for(node_id)
        if cache is None:
            return None
        return BasicCache.get_local(cache, node_id)

    async def set(self, node_id, value):
        cache = self._get_cache_for(node_id)
        assert cache is not None
        await cache._set_immediate(node_id, value)

    def set_local(self, node_id, value):
        cache = self._get_cache_for(node_id)
        assert cache is not None
        BasicCache.set_local(cache, node_id, value)

    async def ensure_subcache_for(self, node_id, children_ids):
        cache = self._get_cache_for(node_id)
        assert cache is not None
        return await cache._ensure_subcache(node_id, children_ids)

class NullCache:

    async def set_prompt(self, dynprompt, node_ids, is_changed_cache):
        pass

    def end_prompt(self):
        pass

    def all_node_ids(self):
        return []

    def clean_unused(self):
        pass

    def poll(self, **kwargs):
        pass

    async def get(self, node_id):
        return None

    def get_local(self, node_id):
        return None

    async def set(self, node_id, value):
        pass

    def set_local(self, node_id, value):
        pass

    async def ensure_subcache_for(self, node_id, children_ids):
        return self

class LRUCache(BasicCache):
    def __init__(self, key_class, max_size=100, enable_providers=False):
        super().__init__(key_class, enable_providers=enable_providers)
        self.max_size = max_size
        self.min_generation = 0
        self.generation = 0
        self.used_generation = {}
        self.bound_generation = {}
        self.children = {}

    async def set_prompt(self, dynprompt, node_ids, is_changed_cache):
        await super().set_prompt(dynprompt, node_ids, is_changed_cache)
        self.generation += 1
        self.bound_generation = {prompt_id: gen for prompt_id, gen in self.bound_generation.items() if prompt_id in self.prompts}
        self.bound_generation[current_prompt_id.get()] = self.generation
        for node_id in node_ids:
            self._mark_used(node_id)

    def active_generation(self):
        """Entries used at or after this generation belong to a prompt still in flight."""
        return min((gen for prompt_id, gen in self.bound_generation.items() if prompt_id not in self.ended), default=self.generation)

    def clean_unused(self):
        while len(self.cache) > self.max_size and self.min_generation < self.active_generation():
            self.min_generation += 1
            to_remove = [key for key in self.cache if self.used_generation[key] < self.min_generation]
            for key in to_remove:
                del self.cache[key]
                del self.used_generation[key]
                if key in self.children:
                    del self.children[key]
        self._clean_subcaches()

    async def get(self, node_id):
        self._mark_used(node_id)
        return await self._get_immediate(node_id)

    def _mark_used(self, node_id):
        cache_key = self.cache_key_set.get_data_key(node_id)
        if cache_key is not None:
            self.used_generation[cache_key] = self.generation

    async def set(self, node_id, value):
        self._mark_used(node_id)
        return await self._set_immediate(node_id, value)

    def set_local(self, node_id, value):
        self._mark_used(node_id)
        BasicCache.set_local(self, node_id, value)

    async def ensure_subcache_for(self, node_id, children_ids):
        # Just uses subcaches for tracking 'live' nodes
        await super()._ensure_subcache(node_id, children_ids)

        await self.cache_key_set.add_keys(children_ids)
        self._mark_used(node_id)
        cache_key = self.cache_key_set.get_data_key(node_id)
        self.children[cache_key] = []
        for child_id in children_ids:
            self._mark_used(child_id)
            self.children[cache_key].append(self.cache_key_set.get_data_key(child_id))
        return self


#Small baseline weight used when a cache entry has no measurable CPU tensors.
#Keeps unknown-sized entries in eviction scoring without dominating tensor-backed entries.

RAM_CACHE_DEFAULT_RAM_USAGE = 0.05

#Exponential bias towards evicting older workflows so garbage will be taken out
#in constantly changing setups.

RAM_CACHE_OLD_WORKFLOW_OOM_MULTIPLIER = 1.3

RAM_CACHE_LARGE_INTERMEDIATE = 512 * 1024 ** 2


def all_outputs_dynamic(outputs):
    if outputs is None:
        return False

    for output in outputs:
        if isinstance(output, (list, tuple)):
            if not all_outputs_dynamic(output):
                return False
        elif not hasattr(output, "is_dynamic") or not output.is_dynamic():
            return False

    return True

class RAMPressureCache(LRUCache):

    def __init__(self, key_class, enable_providers=False):
        super().__init__(key_class, 0, enable_providers=enable_providers)
        self.timestamps = {}
        self.active_evictions = False
        self.full_evictions = False

    async def set_prompt(self, dynprompt, node_ids, is_changed_cache):
        self.active_evictions = False
        self.full_evictions = False
        await super().set_prompt(dynprompt, node_ids, is_changed_cache)

    def clean_unused(self):
        self._clean_subcaches()

    async def set(self, node_id, value):
        self.timestamps[self.cache_key_set.get_data_key(node_id)] = time.time()
        await super().set(node_id, value)

    async def get(self, node_id):
        self.timestamps[self.cache_key_set.get_data_key(node_id)] = time.time()
        return await super().get(node_id)

    def set_local(self, node_id, value):
        self.timestamps[self.cache_key_set.get_data_key(node_id)] = time.time()
        super().set_local(node_id, value)

    def ram_release(self, target, free_active=False, min_entry_size=0):
        if virtual_memory_available() >= target:
            return 0

        clean_list = []
        active_generation = self.active_generation()

        for key, cache_entry in self.cache.items():
            if not free_active and self.used_generation[key] >= active_generation:
                continue

            if all_outputs_dynamic(cache_entry.outputs) and self.used_generation[key] >= active_generation:
                continue

            oom_score = RAM_CACHE_OLD_WORKFLOW_OOM_MULTIPLIER ** max(active_generation - self.used_generation[key], 0)

            ram_usage = RAM_CACHE_DEFAULT_RAM_USAGE
            oom_ram_usage = ram_usage
            sizing_failed = False
            seen_storages = set()
            def scan_list_for_ram_usage(outputs):
                nonlocal ram_usage, oom_ram_usage
                if outputs is None:
                    return
                if isinstance(outputs, Mapping):
                    outputs = outputs.values()
                elif not isinstance(outputs, (list, tuple)):
                    outputs = (outputs,)
                for output in outputs:
                    if isinstance(output, (list, tuple, Mapping)):
                        scan_list_for_ram_usage(output)
                    elif isinstance(output, torch.Tensor) and output.device.type == 'cpu':
                        storage = output.untyped_storage()
                        storage_key = (storage.data_ptr(), storage.nbytes())
                        if storage_key not in seen_storages:
                            seen_storages.add(storage_key)
                            ram_usage += storage.nbytes()
                            oom_ram_usage += storage.nbytes()
                    elif is_model_patcher_output(output) and self.used_generation[key] < active_generation:
                        #old ModelPatchers are the first to go
                        oom_ram_usage = 1e30
                    elif hasattr(output, "_comfy_cache_tensors"):
                        scan_list_for_ram_usage(output._comfy_cache_tensors())
            try:
                scan_list_for_ram_usage(cache_entry.outputs)
            except Exception:
                logging.warning("Could not size cache entry %s; evicting it first", key, exc_info=True)
                sizing_failed = True
                oom_ram_usage = 1e30

            if not sizing_failed and ram_usage < min_entry_size:
                continue

            oom_score *= oom_ram_usage
            #In the case where we have no information on the node ram usage at all,
            #break OOM score ties on the last touch timestamp (pure LRU)
            bisect.insort(clean_list, (oom_score, self.timestamps[key], key, ram_usage))

        freed = 0
        while virtual_memory_available() < target and clean_list:
            _, _, key, ram_usage = clean_list.pop()
            del self.cache[key]
            self.used_generation.pop(key, None)
            self.timestamps.pop(key, None)
            self.children.pop(key, None)
            freed += ram_usage
        if freed and free_active:
            self.active_evictions = True
            if min_entry_size == 0:
                self.full_evictions = True
        return freed
