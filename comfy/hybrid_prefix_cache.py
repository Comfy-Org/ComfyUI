"""HybridPrefixCache for multi-turn GDN + QSA + PLE state snapshot/restore.

Provides bit-exact (0-diff) prefix state caching across:
  - GatedDeltaNet (GDN) recurrent states + live dilated conv buffers (+ optional lazy WY banks)
  - QSA paged KV cache prefix slices (``qsa_k``, ``qsa_v``)
  - PLE dilated conv buffers + 2-token n-gram history (``ple_hist``)

Keys prefixes with deterministic ``blake2b`` digests over int64 token IDs, enforces
bounded memory + entry limits with O(1) LRU eviction, and clones tensors on both
snapshot and restore so live mutations can never corrupt cached prefix snapshots.
"""

from __future__ import annotations

import hashlib
import struct
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch

MIB = float(1024 * 1024)
DEFAULT_PREFIX_CACHE_MAX_ENTRIES = 16
DEFAULT_PREFIX_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1

_PREFIX_CACHE_REGISTRY_LOCK = threading.RLock()
_PREFIX_CACHE_REGISTRY: list[weakref.ref[HybridPrefixCache]] = []

_ENGINE_INSTANCE_SEQ_LOCK = threading.Lock()
_ENGINE_INSTANCE_SEQ = 0


def _next_engine_instance_token() -> str:
    global _ENGINE_INSTANCE_SEQ
    with _ENGINE_INSTANCE_SEQ_LOCK:
        _ENGINE_INSTANCE_SEQ += 1
        return f"engine_inst:{_ENGINE_INSTANCE_SEQ}"


def _on_engine_gc(
    cache_ref: weakref.ref[HybridPrefixCache],
    ns_token: str,
    eng_id: int,
) -> None:
    cache_obj = cache_ref()
    if cache_obj is not None:
        cache_obj._on_engine_finalized(ns_token, eng_id)


def _normalize_target_device(device: Any) -> Optional[torch.device]:
    if device is None:
        return None
    if isinstance(device, bool):
        raise TypeError(f"device must be torch.device, int, or str (not bool), got {device!r}")
    if isinstance(device, int):
        return torch.device("cpu") if device < 0 else torch.device(f"cuda:{device}")
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        dev = torch.device(f"cuda:{idx}")
    return dev


def prefix_caches_release_memory(
    target_bytes: int,
    *,
    device_type: Optional[str] = None,
    device: Optional[torch.device | int | str] = None,
) -> int:
    """Release memory across all live :class:`HybridPrefixCache` instances.

    Intended as a ComfyUI memory-pressure / ``vbars_free`` cooperative hook.
    Returns ``0`` when ``target_bytes <= 0`` (use :func:`prefix_caches_evict_all`
    to clear every cache unconditionally). When ``device`` is specified, only
    snapshots holding tensors on that exact device are evicted and counted.
    When ``device_type="cuda"`` is specified (and ``device`` is ``None``), only
    CUDA bytes freed are counted and returned, and ``torch.cuda.empty_cache()``
    is invoked when CUDA snapshots are evicted.
    """
    want = int(target_bytes)
    if want <= 0:
        return 0
    live = _snapshot_live_caches()
    freed = 0
    for cache in live:
        if freed >= want:
            break
        remaining = want - freed
        freed += cache.release_memory(remaining, device_type=device_type, device=device)
    return freed


evict_registered_prefix_caches = prefix_caches_release_memory


def registered_prefix_cache_bytes(
    *,
    device: Optional[torch.device | int | str] = None,
) -> int:
    """Return total resident bytes across all live :class:`HybridPrefixCache` instances."""
    target_dev = _normalize_target_device(device)
    total = 0
    for cache in _snapshot_live_caches():
        with cache._lock:
            if target_dev is None:
                total += int(cache._total_bytes)
            else:
                for snap in cache._entries.values():
                    total += int(snap.device_size_bytes(target_dev))
    return total


def prefix_caches_evict_all() -> int:
    """Explicitly clear all live :class:`HybridPrefixCache` instances."""
    live = _snapshot_live_caches()
    freed = 0
    for cache in live:
        freed += cache.evict_all()
    return freed


def _snapshot_live_caches() -> list[HybridPrefixCache]:
    live: list[HybridPrefixCache] = []
    with _PREFIX_CACHE_REGISTRY_LOCK:
        alive_refs: list[weakref.ref[HybridPrefixCache]] = []
        for ref in _PREFIX_CACHE_REGISTRY:
            obj = ref()
            if obj is not None:
                alive_refs.append(ref)
                live.append(obj)
        _PREFIX_CACHE_REGISTRY[:] = alive_refs
    return live


def _tensor_nbytes(t: Optional[torch.Tensor]) -> int:
    if t is None:
        return 0
    return int(t.numel()) * int(t.element_size())


def _clone_detached(t: torch.Tensor) -> torch.Tensor:
    return t.detach().clone()


def _clone_optional(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if t is None else t.detach().clone()


def prefix_blake2b_key(prefix_ids: Sequence[int], *, namespace: str = "") -> str:
    """Deterministic blake2b-256 hex key over token IDs and optional model/LoRA ``namespace``."""
    h = hashlib.blake2b(digest_size=32)
    if namespace:
        ns_bytes = str(namespace).encode("utf-8")
        h.update(b"NS\x00" + struct.pack("<Q", len(ns_bytes)) + ns_bytes)
    ids: list[int] = []
    all_int64 = True
    for x in prefix_ids:
        if isinstance(x, bool):
            raise TypeError(f"Token ID must be int (not bool), got {x!r}")
        xi = int(x)
        if xi < _INT64_MIN or xi > _INT64_MAX:
            all_int64 = False
        ids.append(xi)
    if all_int64:
        if ids:
            h.update(struct.pack(f"<{len(ids)}q", *ids))
    else:
        # Domain-separated variable-width signed encoding for arbitrary-precision integers.
        h.update(b"BIGINT\x00")
        for xi in ids:
            nbytes = max(1, (xi.bit_length() + 8) // 8)
            h.update(struct.pack("<I", nbytes) + xi.to_bytes(nbytes, "little", signed=True))
    return h.hexdigest()


@dataclass
class HybridPrefixSnapshot:
    """Immutable-by-convention snapshot of hybrid GDN + QSA + PLE prefix state."""

    prefix_len: int
    prefix_key: str
    gdn_states: torch.Tensor
    gdn_conv_live: torch.Tensor
    ple_conv_live: torch.Tensor
    ple_hist: tuple[int, int]
    qsa_k_prefix: torch.Tensor
    qsa_v_prefix: torch.Tensor
    prev_bank: int = 0
    n_acc: int = 0
    gdn_W_bank: Optional[torch.Tensor] = None
    gdn_K_bank: Optional[torch.Tensor] = None
    gdn_lg_bank: Optional[torch.Tensor] = None
    d_acc_path: Optional[torch.Tensor] = None
    d_bank_idx: int = 0
    d_pos: int = 0
    d_old_pos: int = 0
    has_ple_hist: bool = True
    qsa_k_scale_prefix: Optional[torch.Tensor] = None
    qsa_v_scale_prefix: Optional[torch.Tensor] = None
    qsa_indexer_k_raw: Optional[torch.Tensor] = None
    qsa_indexer_k_pooled: Optional[torch.Tensor] = None
    qsa_positions: Optional[torch.Tensor] = None
    ple_token_history: Optional[tuple[int, ...]] = None
    kv_layout_id: str = "float"
    model_fingerprint: str = ""
    extra_state_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    _ready_events: dict[int, Any] = field(default_factory=dict, repr=False, compare=False)

    def _iter_tensors(self) -> tuple[Optional[torch.Tensor], ...]:
        base: tuple[Optional[torch.Tensor], ...] = (
            self.gdn_states,
            self.gdn_conv_live,
            self.ple_conv_live,
            self.qsa_k_prefix,
            self.qsa_v_prefix,
            self.qsa_k_scale_prefix,
            self.qsa_v_scale_prefix,
            self.qsa_indexer_k_raw,
            self.qsa_indexer_k_pooled,
            self.qsa_positions,
            self.gdn_W_bank,
            self.gdn_K_bank,
            self.gdn_lg_bank,
            self.d_acc_path,
        )
        if not self.extra_state_tensors:
            return base
        return base + tuple(self.extra_state_tensors.values())

    def size_bytes(self) -> int:
        return sum(_tensor_nbytes(t) for t in self._iter_tensors())

    def cuda_size_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in self._iter_tensors()
            if t is not None and t.device.type == "cuda"
        )

    def cpu_size_bytes(self) -> int:
        return sum(
            _tensor_nbytes(t)
            for t in self._iter_tensors()
            if t is not None and t.device.type != "cuda"
        )

    def device_size_bytes(self, target_dev: torch.device) -> int:
        total = 0
        for t in self._iter_tensors():
            if t is None:
                continue
            if target_dev.type == "cpu":
                if t.device.type == "cpu":
                    total += _tensor_nbytes(t)
            else:
                if t.device.type == target_dev.type:
                    t_idx = t.device.index if t.device.index is not None else 0
                    d_idx = target_dev.index if target_dev.index is not None else 0
                    if t_idx == d_idx:
                        total += _tensor_nbytes(t)
        return total

    def record_ready_events(self) -> None:
        """Record a ``torch.cuda.Event`` on each producer device's current stream."""
        cuda_devs: set[int] = set()
        for t in self._iter_tensors():
            if t is not None and t.device.type == "cuda":
                cuda_devs.add(t.device.index if t.device.index is not None else 0)
        if not cuda_devs:
            return
        events: dict[int, Any] = {}
        for dev_idx in sorted(cuda_devs):
            stream = torch.cuda.current_stream(dev_idx)
            ev = torch.cuda.Event()
            ev.record(stream)
            events[dev_idx] = ev
        self._ready_events = events

    def prepare_consumer_stream(self, consumer_stream: Any = None) -> None:
        """Wait on producer readiness events and record ``consumer_stream`` on cached CUDA tensors."""
        cuda_tensors = [t for t in self._iter_tensors() if t is not None and t.device.type == "cuda"]
        if not cuda_tensors:
            return
        dev_streams: dict[int, Any] = {}
        for t in cuda_tensors:
            dev_idx = t.device.index if t.device.index is not None else 0
            if dev_idx not in dev_streams:
                if (
                    consumer_stream is not None
                    and getattr(getattr(consumer_stream, "device", None), "index", dev_idx) == dev_idx
                ):
                    dev_streams[dev_idx] = consumer_stream
                else:
                    dev_streams[dev_idx] = torch.cuda.current_stream(dev_idx)
        for dev_idx, st in dev_streams.items():
            ev = self._ready_events.get(dev_idx)
            if ev is not None:
                st.wait_event(ev)
        for t in cuda_tensors:
            dev_idx = t.device.index if t.device.index is not None else 0
            t.record_stream(dev_streams[dev_idx])

    def footprint_breakdown_mib(self) -> dict[str, float]:
        gdn_s = _tensor_nbytes(self.gdn_states) / MIB
        gdn_c = _tensor_nbytes(self.gdn_conv_live) / MIB
        ple_c = _tensor_nbytes(self.ple_conv_live) / MIB
        wy_b = (
            _tensor_nbytes(self.gdn_W_bank)
            + _tensor_nbytes(self.gdn_K_bank)
            + _tensor_nbytes(self.gdn_lg_bank)
            + _tensor_nbytes(self.d_acc_path)
        ) / MIB
        qsa_kv = (_tensor_nbytes(self.qsa_k_prefix) + _tensor_nbytes(self.qsa_v_prefix)) / MIB
        return {
            "gdn_recurrent_state_mib": round(gdn_s, 3),
            "gdn_conv_state_mib": round(gdn_c, 3),
            "ple_conv_state_mib": round(ple_c, 3),
            "gdn_lazy_wy_bank_mib": round(wy_b, 3),
            "qsa_paged_kv_mib": round(qsa_kv, 3),
            "total_snapshot_mib": round(gdn_s + gdn_c + ple_c + wy_b + qsa_kv, 3),
        }

    def clone(self) -> HybridPrefixSnapshot:
        """Return a deep tensor-cloned copy so callers cannot mutate cached tensors."""
        return HybridPrefixSnapshot(
            prefix_len=self.prefix_len,
            prefix_key=self.prefix_key,
            gdn_states=_clone_detached(self.gdn_states),
            gdn_conv_live=_clone_detached(self.gdn_conv_live),
            ple_conv_live=_clone_detached(self.ple_conv_live),
            ple_hist=(int(self.ple_hist[0]), int(self.ple_hist[1])),
            qsa_k_prefix=_clone_detached(self.qsa_k_prefix),
            qsa_v_prefix=_clone_detached(self.qsa_v_prefix),
            prev_bank=int(self.prev_bank),
            n_acc=int(self.n_acc),
            gdn_W_bank=_clone_optional(self.gdn_W_bank),
            gdn_K_bank=_clone_optional(self.gdn_K_bank),
            gdn_lg_bank=_clone_optional(self.gdn_lg_bank),
            d_acc_path=_clone_optional(self.d_acc_path),
            d_bank_idx=int(self.d_bank_idx),
            d_pos=int(self.d_pos),
            d_old_pos=int(self.d_old_pos),
            has_ple_hist=bool(self.has_ple_hist),
            qsa_k_scale_prefix=_clone_optional(self.qsa_k_scale_prefix),
            qsa_v_scale_prefix=_clone_optional(self.qsa_v_scale_prefix),
            qsa_indexer_k_raw=_clone_optional(self.qsa_indexer_k_raw),
            qsa_indexer_k_pooled=_clone_optional(self.qsa_indexer_k_pooled),
            qsa_positions=_clone_optional(self.qsa_positions),
            ple_token_history=(
                None if self.ple_token_history is None else tuple(int(t) for t in self.ple_token_history)
            ),
            kv_layout_id=str(self.kv_layout_id),
            model_fingerprint=str(self.model_fingerprint),
            extra_state_tensors={
                k: _clone_detached(v) for k, v in self.extra_state_tensors.items()
            },
        )


class HybridPrefixCache:
    """0-Diff LRU HybridPrefixCache for GDN + QSA + PLE multi-turn prefix reuse."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_PREFIX_CACHE_MAX_ENTRIES,
        max_bytes: int = DEFAULT_PREFIX_CACHE_MAX_BYTES,
        namespace: str = "",
    ) -> None:
        if isinstance(max_entries, bool) or int(max_entries) < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries!r}")
        if isinstance(max_bytes, bool) or int(max_bytes) <= 0:
            raise ValueError(f"max_bytes must be > 0, got {max_bytes!r}")
        self.max_entries: int = int(max_entries)
        self.max_bytes: int = int(max_bytes)
        self.namespace: str = str(namespace)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, HybridPrefixSnapshot] = OrderedDict()
        self._entry_bytes: dict[str, int] = {}
        self._entry_cuda_bytes: dict[str, int] = {}
        self._entry_namespaces: dict[str, str] = {}
        self._engine_tokens: dict[int, tuple[Optional[weakref.ref[Any]], str, Optional[weakref.finalize]]] = {}
        self._total_bytes: int = 0
        self._total_cuda_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        with _PREFIX_CACHE_REGISTRY_LOCK:
            _PREFIX_CACHE_REGISTRY.append(weakref.ref(self))

    @staticmethod
    def make_key(prefix_ids: Sequence[int], namespace: str = "") -> str:
        return prefix_blake2b_key(prefix_ids, namespace=namespace)

    def _on_engine_finalized(self, ns_token: str, eng_id: int) -> None:
        with self._lock:
            rec = self._engine_tokens.get(eng_id)
            if rec is not None and rec[1] == ns_token:
                self._engine_tokens.pop(eng_id, None)
        self.evict_namespace(ns_token)

    def namespace_for(
        self,
        engine: Any,
        weight_fingerprint: Optional[str] = None,
    ) -> str:
        """Derive a stable cache namespace for ``engine``.

        Resolution order:
          1. Explicit ``weight_fingerprint`` if provided and non-empty.
          2. ``engine.prefix_cache_namespace`` or ``engine.weight_fingerprint``
             (string or zero-arg callable, e.g. checkpoint hash + LoRA patch UUID).
          3. A monotonic per-engine-instance token tied to a ``weakref.finalize``
             hook that automatically evicts the engine's snapshots upon GC so a
             newly allocated engine can never inherit a dead engine's entries.

        .. note::
            Mutable or LoRA-patched engines MUST supply ``weight_fingerprint`` or
            bump ``engine.prefix_cache_namespace`` / ``engine.weight_fingerprint``
            whenever weights are patched in place.
        """
        if weight_fingerprint is not None:
            fp = str(weight_fingerprint)
            if fp:
                return fp

        for attr in ("prefix_cache_namespace", "weight_fingerprint"):
            val = getattr(engine, attr, None)
            if callable(val):
                val = val()
            if val is not None:
                s = str(val)
                if s:
                    return s

        eng_id = id(engine)
        with self._lock:
            existing = self._engine_tokens.get(eng_id)
            if existing is not None:
                ref, token, _fin = existing
                if ref is not None and ref() is engine:
                    return token
            token = _next_engine_instance_token()
            try:
                ref = weakref.ref(engine)
                fin = weakref.finalize(engine, _on_engine_gc, weakref.ref(self), token, eng_id)
                fin.atexit = False
                self._engine_tokens[eng_id] = (ref, token, fin)
            except TypeError as exc:
                raise TypeError(
                    f"Engine of type {type(engine).__name__!r} is not weakrefable; "
                    "pass an explicit weight_fingerprint (or set engine.prefix_cache_namespace / "
                    "engine.weight_fingerprint) to use HybridPrefixCache."
                ) from exc
            return token

    def _resolve_namespace(
        self,
        namespace: Optional[str] = None,
        *,
        engine: Any = None,
        weight_fingerprint: Optional[str] = None,
    ) -> str:
        if weight_fingerprint is not None and str(weight_fingerprint):
            return str(weight_fingerprint)
        if namespace is not None:
            return str(namespace)
        if self.namespace:
            return self.namespace
        if engine is not None:
            return self.namespace_for(engine)
        return ""

    def _effective_namespace(self, namespace: Optional[str]) -> str:
        return self._resolve_namespace(namespace)

    def _resolve_engine_namespace(
        self,
        eng: Any,
        namespace: Optional[str],
        weight_fingerprint: Optional[str] = None,
    ) -> str:
        return self._resolve_namespace(
            namespace,
            engine=eng,
            weight_fingerprint=weight_fingerprint,
        )

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def cuda_bytes(self) -> int:
        with self._lock:
            return self._total_cuda_bytes

    @property
    def cpu_bytes(self) -> int:
        with self._lock:
            return self._total_bytes - self._total_cuda_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def contains(
        self,
        prefix_ids: Sequence[int],
        *,
        namespace: Optional[str] = None,
        engine: Any = None,
        weight_fingerprint: Optional[str] = None,
    ) -> bool:
        ns = self._resolve_namespace(namespace, engine=engine, weight_fingerprint=weight_fingerprint)
        key = self.make_key(prefix_ids, namespace=ns)
        with self._lock:
            return key in self._entries

    def _evict_for_capacity_locked(self, needed_bytes: int, *, replace_key: Optional[str] = None) -> None:
        if replace_key is not None:
            existing = self._entries.pop(replace_key, None)
            if existing is not None:
                self._total_bytes -= self._entry_bytes.pop(replace_key, existing.size_bytes())
                prev_cuda = self._entry_cuda_bytes.pop(replace_key, existing.cuda_size_bytes())
                self._entry_namespaces.pop(replace_key, None)
                self._total_cuda_bytes -= prev_cuda

        while self._entries and (
            len(self._entries) >= self.max_entries
            or self._total_bytes + needed_bytes > self.max_bytes
        ):
            ev_key, evicted = self._entries.popitem(last=False)
            self._total_bytes -= self._entry_bytes.pop(ev_key, evicted.size_bytes())
            ev_cuda = self._entry_cuda_bytes.pop(ev_key, evicted.cuda_size_bytes())
            self._entry_namespaces.pop(ev_key, None)
            self._total_cuda_bytes -= ev_cuda
            self.evictions += 1

    def _insert_snapshot(
        self,
        snap: HybridPrefixSnapshot,
        *,
        namespace: str = "",
        return_clone: bool = True,
    ) -> HybridPrefixSnapshot:
        snap_bytes = snap.size_bytes()
        snap_cuda_bytes = snap.cuda_size_bytes()
        if snap_bytes > self.max_bytes:
            raise MemoryError(
                f"Prefix snapshot ({snap_bytes} B) exceeds HybridPrefixCache max_bytes ({self.max_bytes} B)"
            )

        # Record producer-stream readiness events BEFORE publishing snap into self._entries.
        snap.record_ready_events()

        with self._lock:
            self._evict_for_capacity_locked(snap_bytes, replace_key=snap.prefix_key)
            self._entries[snap.prefix_key] = snap
            self._entry_bytes[snap.prefix_key] = snap_bytes
            self._entry_cuda_bytes[snap.prefix_key] = snap_cuda_bytes
            self._entry_namespaces[snap.prefix_key] = namespace
            self._total_bytes += snap_bytes
            self._total_cuda_bytes += snap_cuda_bytes
            return snap.clone() if return_clone else snap

    def snapshot(
        self,
        prefix_ids: Sequence[int],
        *,
        gdn_states: torch.Tensor,
        gdn_conv_live: torch.Tensor,
        ple_conv_live: torch.Tensor,
        ple_hist: tuple[int, int],
        qsa_k_prefix: torch.Tensor,
        qsa_v_prefix: torch.Tensor,
        prev_bank: int = 0,
        n_acc: int = 0,
        gdn_W_bank: Optional[torch.Tensor] = None,
        gdn_K_bank: Optional[torch.Tensor] = None,
        gdn_lg_bank: Optional[torch.Tensor] = None,
        d_acc_path: Optional[torch.Tensor] = None,
        d_bank_idx: int = 0,
        d_pos: Optional[int] = None,
        d_old_pos: int = 0,
        has_ple_hist: bool = True,
        qsa_k_scale_prefix: Optional[torch.Tensor] = None,
        qsa_v_scale_prefix: Optional[torch.Tensor] = None,
        qsa_indexer_k_raw: Optional[torch.Tensor] = None,
        qsa_indexer_k_pooled: Optional[torch.Tensor] = None,
        qsa_positions: Optional[torch.Tensor] = None,
        ple_token_history: Optional[Sequence[int]] = None,
        kv_layout_id: str = "float",
        model_fingerprint: str = "",
        extra_state_tensors: Optional[dict[str, torch.Tensor]] = None,
        namespace: Optional[str] = None,
        engine: Any = None,
        weight_fingerprint: Optional[str] = None,
        return_clone: bool = True,
    ) -> HybridPrefixSnapshot:
        """Reserve capacity, clone & store a complete hybrid prefix snapshot under its blake2b token key."""
        if int(n_acc) < 0:
            raise ValueError(f"n_acc must be >= 0, got {n_acc!r}")
        extra_map = extra_state_tensors or {}
        est_bytes = (
            _tensor_nbytes(gdn_states)
            + _tensor_nbytes(gdn_conv_live)
            + _tensor_nbytes(ple_conv_live)
            + _tensor_nbytes(qsa_k_prefix)
            + _tensor_nbytes(qsa_v_prefix)
            + _tensor_nbytes(qsa_k_scale_prefix)
            + _tensor_nbytes(qsa_v_scale_prefix)
            + _tensor_nbytes(qsa_indexer_k_raw)
            + _tensor_nbytes(qsa_indexer_k_pooled)
            + _tensor_nbytes(qsa_positions)
            + _tensor_nbytes(gdn_W_bank)
            + _tensor_nbytes(gdn_K_bank)
            + _tensor_nbytes(gdn_lg_bank)
            + _tensor_nbytes(d_acc_path)
            + sum(_tensor_nbytes(v) for v in extra_map.values())
        )
        if est_bytes > self.max_bytes:
            raise MemoryError(
                f"Prefix snapshot ({est_bytes} B) exceeds HybridPrefixCache max_bytes ({self.max_bytes} B)"
            )
        prefix_len = len(prefix_ids)
        resolved_ns = self._resolve_namespace(
            namespace, engine=engine, weight_fingerprint=weight_fingerprint
        )
        eff_fp = str(model_fingerprint or weight_fingerprint or resolved_ns)
        key = self.make_key(prefix_ids, namespace=resolved_ns)
        # Reserve capacity BEFORE cloning to avoid 2x peak memory spikes near max_bytes.
        with self._lock:
            self._evict_for_capacity_locked(est_bytes, replace_key=key)
        snap = HybridPrefixSnapshot(
            prefix_len=prefix_len,
            prefix_key=key,
            gdn_states=_clone_detached(gdn_states),
            gdn_conv_live=_clone_detached(gdn_conv_live),
            ple_conv_live=_clone_detached(ple_conv_live),
            ple_hist=(int(ple_hist[0]), int(ple_hist[1])),
            qsa_k_prefix=_clone_detached(qsa_k_prefix),
            qsa_v_prefix=_clone_detached(qsa_v_prefix),
            prev_bank=int(prev_bank),
            n_acc=int(n_acc),
            gdn_W_bank=_clone_optional(gdn_W_bank),
            gdn_K_bank=_clone_optional(gdn_K_bank),
            gdn_lg_bank=_clone_optional(gdn_lg_bank),
            d_acc_path=_clone_optional(d_acc_path),
            d_bank_idx=int(d_bank_idx),
            d_pos=prefix_len if d_pos is None else int(d_pos),
            d_old_pos=int(d_old_pos),
            has_ple_hist=bool(has_ple_hist),
            qsa_k_scale_prefix=_clone_optional(qsa_k_scale_prefix),
            qsa_v_scale_prefix=_clone_optional(qsa_v_scale_prefix),
            qsa_indexer_k_raw=_clone_optional(qsa_indexer_k_raw),
            qsa_indexer_k_pooled=_clone_optional(qsa_indexer_k_pooled),
            qsa_positions=_clone_optional(qsa_positions),
            ple_token_history=(
                None if ple_token_history is None else tuple(int(t) for t in ple_token_history)
            ),
            kv_layout_id=str(kv_layout_id),
            model_fingerprint=eff_fp,
            extra_state_tensors={k: _clone_detached(v) for k, v in extra_map.items()},
        )
        return self._insert_snapshot(snap, namespace=resolved_ns, return_clone=return_clone)

    def restore(
        self,
        prefix_ids: Sequence[int],
        *,
        namespace: Optional[str] = None,
        engine: Any = None,
        weight_fingerprint: Optional[str] = None,
    ) -> Optional[HybridPrefixSnapshot]:
        """Return a cloned snapshot (zero mutation of cached tensors) or ``None`` on miss."""
        ns = self._resolve_namespace(namespace, engine=engine, weight_fingerprint=weight_fingerprint)
        key = self.make_key(prefix_ids, namespace=ns)
        with self._lock:
            snap = self._entries.get(key)
            if snap is None:
                self.misses += 1
                return None
            self.hits += 1
            self._entries.move_to_end(key)
            snap.prepare_consumer_stream()
            return snap.clone()

    @staticmethod
    def _infer_engine_cuda_device(eng: Any) -> Optional[torch.device]:
        for attr in ("dev", "device"):
            d = getattr(eng, attr, None)
            if d is not None:
                dev = torch.device(d)
                if dev.type == "cuda":
                    return dev
        gdn = getattr(eng, "gdn_states", None)
        if isinstance(gdn, torch.Tensor) and gdn.device.type == "cuda":
            return gdn.device
        return None

    def snapshot_from_engine(
        self,
        eng: Any,
        prefix_ids: Sequence[int],
        *,
        namespace: Optional[str] = None,
        weight_fingerprint: Optional[str] = None,
    ) -> HybridPrefixSnapshot:
        """Capture GDN + QSA + PLE (+ optional lazy WY bank) state from a hybrid LLM engine."""
        prefix_len = len(prefix_ids)
        stream = getattr(eng, "stream", None)
        if stream is not None and hasattr(stream, "synchronize"):
            stream.synchronize()

        d_bank = int(eng.d_bank_idx.item()) if hasattr(eng, "d_bank_idx") else 0
        prev_bank = d_bank ^ 1
        n_acc = int(eng.d_n_acc.item()) if hasattr(eng, "d_n_acc") else 0
        if n_acc < 0:
            raise ValueError(f"Engine d_n_acc must be >= 0, got {n_acc}")
        d_pos = int(eng.d_pos_gpu.item()) if hasattr(eng, "d_pos_gpu") else prefix_len
        if hasattr(eng, "d_pos_gpu") and d_pos != prefix_len:
            raise ValueError(
                f"Engine d_pos_gpu ({d_pos}) does not match prefix_len ({prefix_len})"
            )
        d_old_pos = int(eng.d_old_pos.item()) if hasattr(eng, "d_old_pos") else 0

        if hasattr(eng, "uva_ple_hist"):
            h0 = int(eng.uva_ple_hist[0].item())
            h1 = int(eng.uva_ple_hist[1].item())
            has_ple_hist = True
        elif hasattr(eng, "ple_hist_gpu"):
            h0 = int(eng.ple_hist_gpu[0].item())
            h1 = int(eng.ple_hist_gpu[1].item())
            has_ple_hist = True
        else:
            h0, h1 = -1, -1
            has_ple_hist = False

        gdn_W = eng.gdn_W_banks[:, prev_bank, :n_acc] if hasattr(eng, "gdn_W_banks") else None
        gdn_K = eng.gdn_K_banks[:, prev_bank, :n_acc] if hasattr(eng, "gdn_K_banks") else None
        gdn_lg = eng.gdn_lg_banks[:, prev_bank, :n_acc] if hasattr(eng, "gdn_lg_banks") else None
        acc_path = eng.d_acc_path[:n_acc] if hasattr(eng, "d_acc_path") else None

        def _slice_axis(t: Optional[torch.Tensor], axis: int, length: int) -> Optional[torch.Tensor]:
            if t is None:
                return None
            if length < 0:
                return t
            if t.ndim == 0:
                return t
            eff_axis = min(axis, t.ndim - 1)
            if t.shape[eff_axis] >= length:
                idx = [slice(None)] * t.ndim
                idx[eff_axis] = slice(0, length)
                return t[tuple(idx)]
            return t

        def _resolve_state_tensors_dict(obj: Any) -> dict[str, torch.Tensor]:
            out_map: dict[str, torch.Tensor] = {}
            fn = getattr(obj, "state_tensors", None)
            if not callable(fn):
                return out_map
            raw_state = fn()
            if not isinstance(raw_state, dict):
                return out_map
            for sk, sv in raw_state.items():
                if isinstance(sv, torch.Tensor):
                    out_map[str(sk)] = sv
                elif isinstance(sv, tuple) and len(sv) == 2:
                    owner, field_name = sv
                    t_val = getattr(owner, field_name, None)
                    if isinstance(t_val, torch.Tensor):
                        out_map[str(sk)] = t_val
            return out_map

        k_scale_src = getattr(eng, "qsa_k_scale", None)
        if k_scale_src is None:
            k_scale_src = getattr(eng, "qsa_k_scales", None)
        v_scale_src = getattr(eng, "qsa_v_scale", None)
        if v_scale_src is None:
            v_scale_src = getattr(eng, "qsa_v_scales", None)
        idx_raw_src = getattr(eng, "qsa_indexer_k_raw", None)
        if idx_raw_src is None:
            idx_raw_src = getattr(eng, "indexer_k_raw", None)
        idx_pooled_src = getattr(eng, "qsa_indexer_k_pooled", None)
        if idx_pooled_src is None:
            idx_pooled_src = getattr(eng, "indexer_k_pooled", None)
        if idx_pooled_src is None:
            idx_pooled_src = getattr(eng, "k_pool", None)
        pos_src = getattr(eng, "qsa_positions", None)
        if pos_src is None:
            pos_src = getattr(eng, "positions", None)
        compress_ratio = int(getattr(eng, "compress_ratio", getattr(eng, "indexer_compress_ratio", 0)) or 0)
        pool_len = (prefix_len // compress_ratio) if compress_ratio > 1 else None
        ple_tok_hist_raw = getattr(eng, "ple_token_history", None)
        if ple_tok_hist_raw is None:
            ple_tok_hist_raw = getattr(eng, "token_history", None)
        ple_tok_hist = (
            tuple(int(x) for x in ple_tok_hist_raw) if ple_tok_hist_raw is not None else None
        )
        kv_layout_id = str(getattr(eng, "kv_layout_id", "float"))
        model_fp = str(
            weight_fingerprint
            or getattr(eng, "model_fingerprint", "")
            or getattr(eng, "weight_fingerprint", "")
        )
        extra_state = _resolve_state_tensors_dict(eng)

        resolved_ns = self._resolve_engine_namespace(eng, namespace, weight_fingerprint)

        # Axis-aware slicing:
        #   - qsa_k_scale / qsa_v_scale: [L, H, S, ...] -> axis 2 (ndim >= 3), else axis 1 (2D) / 0 (1D)
        #   - qsa_indexer_k_raw: [B, S, D] -> axis 1 (3D) or axis 2 (4D [L, B, S, D])
        #   - qsa_positions: [3, S] or [B, S, ...] -> axis 1 (ndim >= 2)
        #   - qsa_indexer_k_pooled: [B, P, D] -> axis 1 by complete pool_len (or full if ratio unset)
        scale_axis = 2 if (k_scale_src is not None and k_scale_src.ndim >= 3) else 1
        raw_axis = 2 if (idx_raw_src is not None and idx_raw_src.ndim >= 4) else 1
        pool_axis = 2 if (idx_pooled_src is not None and idx_pooled_src.ndim >= 4) else 1
        pos_axis = 1

        def _capture() -> HybridPrefixSnapshot:
            return self.snapshot(
                prefix_ids,
                gdn_states=eng.gdn_states,
                gdn_conv_live=eng.gdn_conv_live,
                ple_conv_live=eng.ple_conv_live,
                ple_hist=(h0, h1),
                qsa_k_prefix=eng.qsa_k[:, :, :prefix_len, :],
                qsa_v_prefix=eng.qsa_v[:, :, :prefix_len, :],
                prev_bank=prev_bank,
                n_acc=n_acc,
                gdn_W_bank=gdn_W,
                gdn_K_bank=gdn_K,
                gdn_lg_bank=gdn_lg,
                d_acc_path=acc_path,
                d_bank_idx=d_bank,
                d_pos=d_pos,
                d_old_pos=d_old_pos,
                has_ple_hist=has_ple_hist,
                qsa_k_scale_prefix=_slice_axis(k_scale_src, scale_axis, prefix_len),
                qsa_v_scale_prefix=_slice_axis(v_scale_src, scale_axis, prefix_len),
                qsa_indexer_k_raw=_slice_axis(idx_raw_src, raw_axis, prefix_len),
                qsa_indexer_k_pooled=(
                    _slice_axis(idx_pooled_src, pool_axis, pool_len)
                    if pool_len is not None
                    else idx_pooled_src
                ),
                qsa_positions=_slice_axis(pos_src, pos_axis, prefix_len),
                ple_token_history=ple_tok_hist,
                kv_layout_id=kv_layout_id,
                model_fingerprint=model_fp or resolved_ns,
                extra_state_tensors=extra_state,
                namespace=resolved_ns,
            )

        if stream is not None and torch.cuda.is_available():
            cur_stream = torch.cuda.current_stream(stream.device)
            stream.wait_stream(cur_stream)
            with torch.cuda.stream(stream):
                snap = _capture()
            stream.synchronize()
        else:
            snap = _capture()
            if torch.cuda.is_available():
                cuda_dev = self._infer_engine_cuda_device(eng)
                if cuda_dev is not None:
                    torch.cuda.synchronize(cuda_dev)
        return snap

    @staticmethod
    def _validate_tensor_match(name: str, dst: torch.Tensor, src: torch.Tensor) -> None:
        if dst.shape != src.shape:
            raise ValueError(
                f"{name} shape mismatch: engine {tuple(dst.shape)} != snapshot {tuple(src.shape)}"
            )
        if dst.dtype != src.dtype:
            raise ValueError(
                f"{name} dtype mismatch: engine {dst.dtype} != snapshot {src.dtype}"
            )
        if dst.device != src.device:
            raise ValueError(
                f"{name} device mismatch: engine {dst.device} != snapshot {src.device}"
            )

    @classmethod
    def _validate_restore_target(cls, eng: Any, snap: HybridPrefixSnapshot) -> None:
        cls._validate_tensor_match("gdn_states", eng.gdn_states, snap.gdn_states)
        cls._validate_tensor_match("gdn_conv_live", eng.gdn_conv_live, snap.gdn_conv_live)
        cls._validate_tensor_match("ple_conv_live", eng.ple_conv_live, snap.ple_conv_live)
        prefix_len = snap.prefix_len
        if eng.qsa_k.ndim != 4 or eng.qsa_k.shape[2] < prefix_len:
            raise ValueError(
                f"qsa_k shape mismatch: engine {tuple(eng.qsa_k.shape)} cannot accept snapshot {tuple(snap.qsa_k_prefix.shape)}"
            )
        cls._validate_tensor_match("qsa_k", eng.qsa_k[:, :, :prefix_len, :], snap.qsa_k_prefix)
        if eng.qsa_v.ndim != 4 or eng.qsa_v.shape[2] < prefix_len:
            raise ValueError(
                f"qsa_v shape mismatch: engine {tuple(eng.qsa_v.shape)} cannot accept snapshot {tuple(snap.qsa_v_prefix.shape)}"
            )
        cls._validate_tensor_match("qsa_v", eng.qsa_v[:, :, :prefix_len, :], snap.qsa_v_prefix)
        if snap.n_acc < 0:
            raise ValueError(f"Snapshot n_acc must be >= 0, got {snap.n_acc}")
        if snap.gdn_W_bank is not None and hasattr(eng, "gdn_W_banks"):
            cls._validate_tensor_match(
                "gdn_W_banks", eng.gdn_W_banks[:, snap.prev_bank, :snap.n_acc], snap.gdn_W_bank
            )
        if snap.gdn_K_bank is not None and hasattr(eng, "gdn_K_banks"):
            cls._validate_tensor_match(
                "gdn_K_banks", eng.gdn_K_banks[:, snap.prev_bank, :snap.n_acc], snap.gdn_K_bank
            )
        if snap.gdn_lg_bank is not None and hasattr(eng, "gdn_lg_banks"):
            cls._validate_tensor_match(
                "gdn_lg_banks", eng.gdn_lg_banks[:, snap.prev_bank, :snap.n_acc], snap.gdn_lg_bank
            )
        if snap.d_acc_path is not None and hasattr(eng, "d_acc_path"):
            cls._validate_tensor_match(
                "d_acc_path", eng.d_acc_path[:snap.n_acc], snap.d_acc_path
            )
        eng_layout = str(getattr(eng, "kv_layout_id", "float"))
        if eng_layout != snap.kv_layout_id:
            raise ValueError(
                f"KV layout mismatch: engine {eng_layout!r} != snapshot {snap.kv_layout_id!r}"
            )
        eng_fp = str(
            getattr(eng, "model_fingerprint", "") or getattr(eng, "weight_fingerprint", "")
        )
        if eng_fp and snap.model_fingerprint and eng_fp != snap.model_fingerprint:
            raise ValueError(
                f"Model fingerprint mismatch: engine {eng_fp!r} != snapshot {snap.model_fingerprint!r}"
            )

        def _slice_dst_axis(dst: torch.Tensor, src: torch.Tensor, axis: int) -> torch.Tensor:
            if dst.shape == src.shape:
                return dst
            if dst.ndim != src.ndim or dst.ndim == 0:
                return dst
            eff_axis = min(axis, dst.ndim - 1)
            src_len = src.shape[eff_axis]
            if dst.shape[eff_axis] >= src_len:
                idx = [slice(None)] * dst.ndim
                idx[eff_axis] = slice(0, src_len)
                return dst[tuple(idx)]
            return dst

        def _resolve_eng_state_tensors(obj: Any) -> dict[str, torch.Tensor]:
            out_map: dict[str, torch.Tensor] = {}
            fn = getattr(obj, "state_tensors", None)
            if not callable(fn):
                return out_map
            raw_state = fn()
            if not isinstance(raw_state, dict):
                return out_map
            for sk, sv in raw_state.items():
                if isinstance(sv, torch.Tensor):
                    out_map[str(sk)] = sv
                elif isinstance(sv, tuple) and len(sv) == 2:
                    owner, field_name = sv
                    t_val = getattr(owner, field_name, None)
                    if isinstance(t_val, torch.Tensor):
                        out_map[str(sk)] = t_val
            return out_map

        for attr_names, snap_tensor, label, field_axis in (
            (("qsa_k_scale", "qsa_k_scales"), snap.qsa_k_scale_prefix, "qsa_k_scale", 2),
            (("qsa_v_scale", "qsa_v_scales"), snap.qsa_v_scale_prefix, "qsa_v_scale", 2),
            (("qsa_indexer_k_raw", "indexer_k_raw"), snap.qsa_indexer_k_raw, "qsa_indexer_k_raw", 1),
            (("qsa_indexer_k_pooled", "indexer_k_pooled", "k_pool"), snap.qsa_indexer_k_pooled, "qsa_indexer_k_pooled", 1),
            (("qsa_positions", "positions"), snap.qsa_positions, "qsa_positions", 1),
        ):
            eng_tensor = None
            for an in attr_names:
                eng_tensor = getattr(eng, an, None)
                if eng_tensor is not None:
                    break
            if snap_tensor is not None:
                if eng_tensor is None:
                    raise ValueError(f"Engine missing required state tensor {label!r} present in snapshot")
                eff_axis = (
                    2
                    if (label in ("qsa_indexer_k_raw", "qsa_indexer_k_pooled") and eng_tensor.ndim >= 4)
                    else (1 if (label in ("qsa_k_scale", "qsa_v_scale") and eng_tensor.ndim == 2) else field_axis)
                )
                cls._validate_tensor_match(label, _slice_dst_axis(eng_tensor, snap_tensor, eff_axis), snap_tensor)
            elif eng_tensor is not None:
                raise ValueError(f"Snapshot missing required state tensor {label!r} present on engine")

        eng_state = _resolve_eng_state_tensors(eng)
        snap_extra = snap.extra_state_tensors or {}
        if snap_extra or eng_state:
            snap_keys = set(snap_extra.keys())
            eng_keys = set(eng_state.keys())
            if snap_keys != eng_keys:
                missing_in_eng = sorted(snap_keys - eng_keys)
                missing_in_snap = sorted(eng_keys - snap_keys)
                raise ValueError(
                    f"state_tensors key set mismatch: missing_in_engine={missing_in_eng}, "
                    f"missing_in_snapshot={missing_in_snap}"
                )
            for sk, sv in snap_extra.items():
                cls._validate_tensor_match(f"state_tensors[{sk}]", eng_state[sk], sv)

    def restore_to_engine(
        self,
        eng: Any,
        prefix_ids: Sequence[int],
        *,
        namespace: Optional[str] = None,
        weight_fingerprint: Optional[str] = None,
    ) -> tuple[HybridPrefixSnapshot, float]:
        """Restore cached GDN + QSA + PLE state into ``eng`` with 0-diff parity."""
        t0 = time.perf_counter()
        resolved_ns = self._resolve_engine_namespace(eng, namespace, weight_fingerprint)
        key = self.make_key(prefix_ids, namespace=resolved_ns)
        stream = getattr(eng, "stream", None)
        use_engine_stream = stream is not None and torch.cuda.is_available()
        with self._lock:
            snap = self._entries.get(key)
            if snap is None:
                self.misses += 1
                raise KeyError(f"Prefix not found in HybridPrefixCache: {key[:16]}...")
            # Pre-validate target shapes BEFORE mutating engine or recording a hit.
            self._validate_restore_target(eng, snap)
            self.hits += 1
            self._entries.move_to_end(key)
            if use_engine_stream:
                with torch.cuda.stream(stream):
                    snap.prepare_consumer_stream(stream)
                    snap_copy = snap.clone()
            else:
                snap.prepare_consumer_stream()
                snap_copy = snap.clone()

        prefix_len = snap_copy.prefix_len
        valid_ple_hist = bool(snap_copy.has_ple_hist)

        def _do_copy() -> None:
            eng.gdn_states.copy_(snap_copy.gdn_states)
            eng.gdn_conv_live.copy_(snap_copy.gdn_conv_live)
            eng.ple_conv_live.copy_(snap_copy.ple_conv_live)
            if snap_copy.gdn_W_bank is not None and hasattr(eng, "gdn_W_banks"):
                eng.gdn_W_banks[:, snap_copy.prev_bank, :snap_copy.n_acc].copy_(snap_copy.gdn_W_bank)
            if snap_copy.gdn_K_bank is not None and hasattr(eng, "gdn_K_banks"):
                eng.gdn_K_banks[:, snap_copy.prev_bank, :snap_copy.n_acc].copy_(snap_copy.gdn_K_bank)
            if snap_copy.gdn_lg_bank is not None and hasattr(eng, "gdn_lg_banks"):
                eng.gdn_lg_banks[:, snap_copy.prev_bank, :snap_copy.n_acc].copy_(snap_copy.gdn_lg_bank)
            if snap_copy.d_acc_path is not None and hasattr(eng, "d_acc_path"):
                eng.d_acc_path[:snap_copy.n_acc].copy_(snap_copy.d_acc_path)
            if hasattr(eng, "d_n_acc"):
                eng.d_n_acc.fill_(snap_copy.n_acc)
            if hasattr(eng, "d_bank_idx"):
                eng.d_bank_idx.fill_(snap_copy.d_bank_idx)
            if hasattr(eng, "d_pos_gpu"):
                eng.d_pos_gpu.fill_(snap_copy.d_pos)
            if hasattr(eng, "d_old_pos"):
                eng.d_old_pos.fill_(snap_copy.d_old_pos)
            eng.qsa_k[:, :, :prefix_len, :].copy_(snap_copy.qsa_k_prefix)
            eng.qsa_v[:, :, :prefix_len, :].copy_(snap_copy.qsa_v_prefix)

            def _copy_state(attr_names: tuple[str, ...], src: Optional[torch.Tensor], field_axis: int) -> None:
                if src is None:
                    return
                for an in attr_names:
                    dst = getattr(eng, an, None)
                    if dst is not None:
                        if dst.shape == src.shape:
                            dst.copy_(src)
                        elif dst.ndim == src.ndim and dst.ndim > 0:
                            eff_axis = min(field_axis, dst.ndim - 1)
                            src_len = src.shape[eff_axis]
                            idx = [slice(None)] * dst.ndim
                            idx[eff_axis] = slice(0, src_len)
                            dst[tuple(idx)].copy_(src)
                        else:
                            dst.copy_(src)
                        return

            _copy_state(("qsa_k_scale", "qsa_k_scales"), snap_copy.qsa_k_scale_prefix, 2 if (snap_copy.qsa_k_scale_prefix is not None and snap_copy.qsa_k_scale_prefix.ndim >= 3) else 1)
            _copy_state(("qsa_v_scale", "qsa_v_scales"), snap_copy.qsa_v_scale_prefix, 2 if (snap_copy.qsa_v_scale_prefix is not None and snap_copy.qsa_v_scale_prefix.ndim >= 3) else 1)
            _copy_state(("qsa_indexer_k_raw", "indexer_k_raw"), snap_copy.qsa_indexer_k_raw, 2 if (snap_copy.qsa_indexer_k_raw is not None and snap_copy.qsa_indexer_k_raw.ndim >= 4) else 1)
            _copy_state(("qsa_indexer_k_pooled", "indexer_k_pooled", "k_pool"), snap_copy.qsa_indexer_k_pooled, 2 if (snap_copy.qsa_indexer_k_pooled is not None and snap_copy.qsa_indexer_k_pooled.ndim >= 4) else 1)
            _copy_state(("qsa_positions", "positions"), snap_copy.qsa_positions, 1)
            if snap_copy.extra_state_tensors:
                state_tensors_fn = getattr(eng, "state_tensors", None)
                raw_state = state_tensors_fn() if callable(state_tensors_fn) else None
                if isinstance(raw_state, dict):
                    for sk, sv in snap_copy.extra_state_tensors.items():
                        entry = raw_state.get(sk)
                        if isinstance(entry, torch.Tensor):
                            entry.copy_(sv)
                        elif isinstance(entry, tuple) and len(entry) == 2:
                            owner, field_name = entry
                            dst_t = getattr(owner, field_name, None)
                            if isinstance(dst_t, torch.Tensor):
                                dst_t.copy_(sv)
            if valid_ple_hist and hasattr(eng, "ple_hist_gpu"):
                eng.ple_hist_gpu[0] = snap_copy.ple_hist[0]
                eng.ple_hist_gpu[1] = snap_copy.ple_hist[1]

        if use_engine_stream:
            cur_stream = torch.cuda.current_stream(stream.device)
            stream.wait_stream(cur_stream)
            with torch.cuda.stream(stream):
                _do_copy()
            stream.synchronize()
            cur_stream.wait_stream(stream)
        else:
            _do_copy()

        if valid_ple_hist and hasattr(eng, "uva_ple_hist"):
            eng.uva_ple_hist[0] = snap_copy.ple_hist[0]
            eng.uva_ple_hist[1] = snap_copy.ple_hist[1]
        if snap_copy.ple_token_history is not None:
            if hasattr(eng, "ple_token_history"):
                eng.ple_token_history = list(snap_copy.ple_token_history)
            if hasattr(eng, "token_history"):
                eng.token_history = list(snap_copy.ple_token_history)

        restore_ms = (time.perf_counter() - t0) * 1000.0
        return snap_copy, restore_ms

    def evict(
        self,
        prefix_ids: Sequence[int],
        *,
        namespace: Optional[str] = None,
        engine: Any = None,
        weight_fingerprint: Optional[str] = None,
    ) -> bool:
        ns = self._resolve_namespace(namespace, engine=engine, weight_fingerprint=weight_fingerprint)
        key = self.make_key(prefix_ids, namespace=ns)
        with self._lock:
            snap = self._entries.pop(key, None)
            if snap is None:
                return False
            self._total_bytes -= self._entry_bytes.pop(key, snap.size_bytes())
            ev_cuda = self._entry_cuda_bytes.pop(key, snap.cuda_size_bytes())
            self._entry_namespaces.pop(key, None)
            self._total_cuda_bytes -= ev_cuda
            self.evictions += 1
        return True

    def evict_namespace(self, namespace: str) -> int:
        """Evict all cached entries belonging to ``namespace`` and return bytes freed."""
        target_ns = str(namespace)
        freed = 0
        with self._lock:
            keys_to_evict = [k for k, ns in self._entry_namespaces.items() if ns == target_ns]
            for ev_key in keys_to_evict:
                evicted = self._entries.pop(ev_key, None)
                self._entry_namespaces.pop(ev_key, None)
                if evicted is None:
                    continue
                sz = self._entry_bytes.pop(ev_key, evicted.size_bytes())
                ev_cuda = self._entry_cuda_bytes.pop(ev_key, evicted.cuda_size_bytes())
                self._total_bytes -= sz
                self._total_cuda_bytes -= ev_cuda
                freed += sz
                self.evictions += 1
        return freed

    def evict_bytes(
        self,
        target_bytes: int,
        *,
        device_type: Optional[str] = None,
        device: Optional[torch.device | int | str] = None,
    ) -> int:
        """Evict LRU entries until ``target_bytes`` are freed.

        Returns ``0`` when ``target_bytes <= 0`` (use :meth:`evict_all` to clear all).
        When ``device`` is provided, only evicts entries with tensors on that exact
        device and counts bytes freed on that device.
        When ``device_type="cuda"`` (and ``device`` is ``None``), only evicts entries
        with CUDA tensors, returns CUDA bytes freed, and calls
        ``torch.cuda.empty_cache()``.
        When ``device_type="cpu"`` (and ``device`` is ``None``), only evicts entries
        with CPU tensors and returns CPU bytes freed.
        """
        want = int(target_bytes)
        if want <= 0:
            return 0
        target_dev = _normalize_target_device(device)
        freed = 0
        freed_cuda = 0
        evicted: Optional[HybridPrefixSnapshot] = None
        with self._lock:
            if target_dev is not None:
                for ev_key in list(self._entries.keys()):
                    if freed >= want:
                        break
                    snap = self._entries[ev_key]
                    ev_dev = snap.device_size_bytes(target_dev)
                    snap = None
                    if ev_dev <= 0:
                        continue
                    evicted = self._entries.pop(ev_key)
                    sz = self._entry_bytes.pop(ev_key, evicted.size_bytes())
                    ev_cuda = self._entry_cuda_bytes.pop(ev_key, evicted.cuda_size_bytes())
                    self._entry_namespaces.pop(ev_key, None)
                    self._total_bytes -= sz
                    self._total_cuda_bytes -= ev_cuda
                    freed += ev_dev
                    freed_cuda += ev_cuda
                    self.evictions += 1
                    evicted = None
            elif device_type == "cuda":
                for ev_key in list(self._entries.keys()):
                    if freed_cuda >= want:
                        break
                    ev_cuda = self._entry_cuda_bytes.get(ev_key, 0)
                    if ev_cuda <= 0:
                        continue
                    evicted = self._entries.pop(ev_key)
                    sz = self._entry_bytes.pop(ev_key, evicted.size_bytes())
                    self._entry_cuda_bytes.pop(ev_key, None)
                    self._entry_namespaces.pop(ev_key, None)
                    self._total_bytes -= sz
                    self._total_cuda_bytes -= ev_cuda
                    freed_cuda += ev_cuda
                    self.evictions += 1
                    evicted = None
                freed = freed_cuda
            elif device_type == "cpu":
                freed_cpu = 0
                for ev_key in list(self._entries.keys()):
                    if freed_cpu >= want:
                        break
                    sz = self._entry_bytes.get(ev_key, 0)
                    ev_cuda = self._entry_cuda_bytes.get(ev_key, 0)
                    ev_cpu = max(0, sz - ev_cuda)
                    if ev_cpu <= 0:
                        continue
                    evicted = self._entries.pop(ev_key)
                    self._entry_bytes.pop(ev_key, None)
                    self._entry_cuda_bytes.pop(ev_key, None)
                    self._entry_namespaces.pop(ev_key, None)
                    self._total_bytes -= sz
                    self._total_cuda_bytes -= ev_cuda
                    freed_cpu += ev_cpu
                    freed_cuda += ev_cuda
                    self.evictions += 1
                    evicted = None
                freed = freed_cpu
            else:
                while self._entries and freed < want:
                    ev_key, evicted = self._entries.popitem(last=False)
                    sz = self._entry_bytes.pop(ev_key, evicted.size_bytes())
                    ev_cuda = self._entry_cuda_bytes.pop(ev_key, evicted.cuda_size_bytes())
                    self._entry_namespaces.pop(ev_key, None)
                    self._total_bytes -= sz
                    self._total_cuda_bytes -= ev_cuda
                    freed += sz
                    freed_cuda += ev_cuda
                    self.evictions += 1
                    evicted = None
        del evicted
        if freed_cuda > 0 and torch.cuda.is_available():
            if target_dev is not None and target_dev.type == "cuda":
                with torch.cuda.device(target_dev):
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()
        return freed

    def release_memory(
        self,
        target_bytes: int,
        *,
        device_type: Optional[str] = None,
        device: Optional[torch.device | int | str] = None,
    ) -> int:
        """Alias for :meth:`evict_bytes`."""
        return self.evict_bytes(target_bytes, device_type=device_type, device=device)

    def evict_all(self) -> int:
        """Explicitly clear all entries and release CUDA allocator cache if applicable."""
        with self._lock:
            freed = self._total_bytes
            freed_cuda = self._total_cuda_bytes
            self._entries.clear()
            self._entry_bytes.clear()
            self._entry_cuda_bytes.clear()
            self._entry_namespaces.clear()
            self._total_bytes = 0
            self._total_cuda_bytes = 0
        if freed_cuda > 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return freed

    def clear(self) -> int:
        return self.evict_all()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "total_bytes": self._total_bytes,
                "cuda_bytes": self._total_cuda_bytes,
                "cpu_bytes": self._total_bytes - self._total_cuda_bytes,
                "max_bytes": self.max_bytes,
                "max_entries": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }
