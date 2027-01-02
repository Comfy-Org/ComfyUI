import contextlib
import logging
import os
import threading
import warnings
import weakref

import comfy_kitchen as ck
import torch

import comfy_aimdo.malloc_graph
import comfy_aimdo.model_vbar
import comfy_aimdo.torch
from comfy.cli_args import args, PerformanceFeature
import comfy.memory_management
import comfy.model_management
import comfy.ops
from comfy.quant_ops import QuantizedTensor

PREFETCH_QUEUES = []
GRAPH_WARMED_MODULES = weakref.WeakSet()
GRAPH_CAPTURE_STREAMS = {}
MALLOC_GRAPHS = {}
MALLOC_GRAPH_BREAKS = 0
MALLOC_GRAPH_ROGUES = 0
MALLOC_GRAPH_USED = False
DIFFUSION_GRAPHS_WARNED = False

# Prefetch ring (lookahead MiB, min lead MiB) by device L2 MiB, measured on RTX PRO 6000
# Blackwell (128 MiB: +22.8% Qwen 3.8 27B M=1, +19.9% Muse 30B M=1, 84-87% DRAM BW, stalled=0),
# RTX 5090 (96 MiB), RTX 4090 (72 MiB, sm_89 paced default-ON), and RTX 5080 (64 MiB).
# Overshooting L2 evicts prefetched weights before their GEMV reads them; unmeasured parts stay
# off (e.g. 24 MiB RTX 5060). Pass COMFY_PREFETCH_RING_LOOKAHEAD_MIB="0" to disable.
PREFETCH_RING_LOOKAHEAD_MIB = {128: (112, 8), 96: (80, 8), 72: (44, 10), 64: (55, 8)}
PREFETCH_RING_CHUNK = 96 * 1024
# Coalesce KV descriptor refreshes so steady-state decode skips per-token H2D copy + configure()
# until a KV region grows by >= 64 KiB (speculative rollbacks / decreases always refresh immediately).
PREFETCH_RING_KV_REFRESH_STEP = 64 * 1024
PREFETCH_RING_POOL_CAPACITY = 4096
PREFETCH_RING_MAX_LOOKAHEAD_MIB = 4096
# Bumped whenever a graphed layer runs outside graph replay, weights are evicted/repacked,
# or an execution ends: the resident weight addresses a ring was built from may have moved.
PREFETCH_RING_GENERATION = 0
# Bumped on every destructive VBAR/weight/layout mutation (prefetch_ring_mutation_scope) so
# a graph captured concurrently with a mutation is discarded before its first replay/publication.
GRAPH_MUTATION_GENERATION = 0
ACTIVE_PREFETCH_RING = None
ACTIVE_PREFETCH_RING_OWNER = None
ACTIVE_PREFETCH_RING_STREAM = None
_ACTIVE_PREFETCH_RING_ENDED = False
# Devices with in-flight standalone `prefetch_once` work, tracked independently of ACTIVE_PREFETCH_RING
# so global invalidation, explicit-device retirement, and prefetch_ring_end() always drain them.
ACTIVE_ONESHOT_DEVICES = set()
# Subset of ACTIVE_ONESHOT_DEVICES whose latest one-shot has already had async prefetch_ring_end()
# issued; prevents redundant per-step/per-layer disable launches while preserving sync-drain tracking.
_ENDED_ONESHOT_DEVICES = set()
# Devices on which a compiled ring or one-shot issuer has actually been launched since the last
# host-synchronized retire; avoids no-op synchronous native retires when prefetch is unused/off.
_ISSUER_USED_DEVICES = set()
# Per-device refcount of active CUDA graph captures; protected by PREFETCH_RING_LOCK so
# no concurrent thread can launch a ring or one-shot between pre-capture retire and capture end.
ACTIVE_GRAPH_CAPTURE_DEVICES = {}
ACTIVE_GRAPH_REPLAY_STREAMS = {}
# Per-device persistent descriptor staging pools allocated OUTSIDE malloc_graph_scope so
# CompiledPrefetchRing never invokes the CUDA allocator while comfy_aimdo's malloc_graph is active.
_PREFETCH_RING_POOLS = {}
_PREFETCH_RING_POOL_OWNER = {}
_STAGED_ONESHOT_POOL_OWNER = {}
PREFETCH_RING_LOCK = threading.RLock()
PREFETCH_RING_MODULES = weakref.WeakSet()
_ORIG_CUDA_CURRENT_STREAM = torch.cuda.current_stream

# Cumulative observability counters (persist across cleanup_prefetch_queues so callers can read
# them after generate() finishes; use reset_*_stats() between runs).
GRAPH_STATS = {
    "captures": 0,
    "replays": 0,
    "graph_hits": 0,
    "warmups": 0,
    "misses": 0,
    "resets": 0,
    "malloc_breaks": 0,
    "malloc_rogues": 0,
}
PREFETCH_RING_STATS = {
    "builds": 0,
    "configures": 0,
    "starts": 0,
    "stops": 0,
    "retires": 0,
    "invalidations": 0,
    "empty_skips": 0,
    "oneshots": 0,
    "oneshot_table_builds": 0,
}


def _normalize_cuda_device(device):
    if isinstance(device, int):
        return torch.device("cuda", device)
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        try:
            return torch.device("cuda", torch.cuda.current_device())
        except Exception:
            return dev
    return dev


def _current_stream_info(device):
    dev = _normalize_cuda_device(device)
    if dev.type == "cuda":
        stream = torch.cuda.current_stream(dev)
        return stream, getattr(stream, "cuda_stream", id(stream))
    return None, 0


def _drain_stream(stream):
    if stream is not None and hasattr(stream, "synchronize"):
        stream.synchronize()


def _record_graph_replay_stream(device, stream=None):
    dev = _normalize_cuda_device(device)
    if dev.type != "cuda":
        return
    if stream is not None:
        stream_id = getattr(stream, "cuda_stream", id(stream))
        ACTIVE_GRAPH_REPLAY_STREAMS.setdefault(dev, {})[stream_id] = stream
        return
    if not torch.cuda.is_available() and torch.cuda.current_stream is _ORIG_CUDA_CURRENT_STREAM:
        return
    stream, stream_id = _current_stream_info(dev)
    if stream is not None:
        ACTIVE_GRAPH_REPLAY_STREAMS.setdefault(dev, {})[stream_id] = stream


def _drain_graph_replay_streams(device=None):
    if device is None:
        targets = list(ACTIVE_GRAPH_REPLAY_STREAMS.items())
    else:
        dev = _normalize_cuda_device(device)
        streams = ACTIVE_GRAPH_REPLAY_STREAMS.get(dev)
        targets = [(dev, streams)] if streams else []
    for dev, streams in targets:
        for sid, stream in list(streams.items()):
            _drain_stream(stream)
            streams.pop(sid, None)
        if not streams:
            ACTIVE_GRAPH_REPLAY_STREAMS.pop(dev, None)


def _prefetch_ring_is_available(device=None):
    fn = getattr(ck, "prefetch_ring_is_available", None)
    if fn is None:
        return False
    if device is not None:
        try:
            return bool(fn(device))
        except TypeError:
            return bool(fn())
        except RuntimeError:
            dev = torch.device(device) if not isinstance(device, torch.device) else device
            if dev.type == "cuda" and dev.index is None:
                return False
            raise
    return bool(fn())


def _prefetch_ring_credit(cache):
    # attention caches whose reading kernels credit the ring: flash decode K/V rows, DeltaNet state
    ring_mod = getattr(ck, "prefetch_ring", None)
    if ring_mod is None:
        return 0
    return {"kv": ring_mod.CREDIT_KV, "delta": ring_mod.CREDIT_DELTA}.get(getattr(cache, "prefetch_credit", None), 0)


def _call_prefetch_regions(cache, seq_len, device=None):
    fn = getattr(cache, "prefetch_regions", None) if cache is not None else None
    if fn is None:
        return None
    try:
        return fn(seq_len, device=device)
    except TypeError:
        return fn(seq_len)


def _ensure_prefetch_ring_pool(device):
    """Pre-allocate persistent device/pinned descriptor staging buffers outside malloc_graph_scope.

    Allocating persistent CUDA tensors while comfy_aimdo's malloc_graph is active shifts/corrupts
    earlier graph-scoped buffers (e.g. DFlash verify_tokens). Calling this from malloc_graph_begin()
    before record()/push() guarantees CompiledPrefetchRing never calls the CUDA allocator mid-scope.
    """
    dev = _normalize_cuda_device(device)
    if dev.type != "cuda":
        return None
    pool = _PREFETCH_RING_POOLS.get(dev)
    if pool is not None:
        return pool
    if not torch.cuda.is_available():
        return None
    with torch.cuda.device(dev):
        buf0 = torch.empty((PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64, device=dev)
        buf1 = torch.empty((PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64, device=dev)
        host = torch.empty((2, PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64).pin_memory()
        copied = [torch.cuda.Event(), torch.cuda.Event()]
        oneshot_dev = [
            torch.empty((PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64, device=dev),
            torch.empty((PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64, device=dev),
        ]
        oneshot_host = torch.empty((2, PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64).pin_memory()
        oneshot_copied = [torch.cuda.Event(), torch.cuda.Event()]
        staged_dev = [
            torch.empty((PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64, device=dev),
            torch.empty((PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64, device=dev),
        ]
        staged_host = torch.empty((2, PREFETCH_RING_POOL_CAPACITY, 3), dtype=torch.int64).pin_memory()
        staged_copied = [torch.cuda.Event(), torch.cuda.Event()]
    pool = {
        "dev": [buf0, buf1],
        "host": host,
        "copied": copied,
        "oneshot_dev": oneshot_dev,
        "oneshot_host": oneshot_host,
        "oneshot_copied": oneshot_copied,
        "oneshot_parity": 0,
        "staged_dev": staged_dev,
        "staged_host": staged_host,
        "staged_copied": staged_copied,
        "staged_parity": 0,
        "capacity": PREFETCH_RING_POOL_CAPACITY,
    }
    _PREFETCH_RING_POOLS[dev] = pool
    return pool


_VBAR_PAGE_SIZE = 32 << 20


def _vbar_alloc_pages_resident(v_alloc):
    """Return True iff every VBAR page covered by `v_alloc=(vbar, addr, size)` is currently resident."""
    if not (isinstance(v_alloc, tuple) and len(v_alloc) == 3):
        return True
    vbar, addr, size = v_alloc
    if size <= 0:
        return True
    base_addr = getattr(vbar, "base_addr", None)
    if base_addr is None:
        return True
    offset = int(addr) - int(base_addr)
    p0 = offset // _VBAR_PAGE_SIZE
    p1 = (offset + int(size) + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE
    if p1 <= p0:
        return True
    get_residency = getattr(vbar, "get_residency", None)
    if callable(get_residency):
        residency = get_residency()
        for p in range(p0, p1):
            if p < 0 or p >= len(residency) or (int(residency[p]) & 1) == 0:
                return False
    loaded_size_fn = getattr(vbar, "loaded_size", None)
    if callable(loaded_size_fn):
        if int(loaded_size_fn()) < (p1 - p0) * _VBAR_PAGE_SIZE:
            return False
    return True


def _vbar_slot_is_resident(mod):
    """Verify live VBAR residency (signature + page flags) for a VBAR module or CombinedLinear."""
    if isinstance(mod, comfy.ops.CombinedLinear):
        if mod._v_weight is None:
            return False
        if mod._v is not None and not _vbar_alloc_pages_resident(mod._v):
            return False
        for m in mod.linears:
            if hasattr(m, "_v"):
                if getattr(m, "_v_signature", None) is None:
                    return False
                if not _vbar_alloc_pages_resident(m._v):
                    return False
        return True
    if hasattr(mod, "_v"):
        if getattr(mod, "_v_signature", None) is None:
            return False
        if not _vbar_alloc_pages_resident(mod._v):
            return False
    return True


def collect_resident_module_regions(modules, device, *, seq_len=1):
    """Collect 16-byte aligned `(addr, size, flags)` regions for live VBAR/device-resident modules only.

    Strictly skips `_comfy_host_only`, `meta`, wrong-device, paged-out VBAR modules
    (`_v_signature is None` or non-resident VBAR page flags), and unverified CombinedLinear groups
    so bounded MoE spine / next-block `prefetch_once` never touches evicted or host-only storage.
    """
    dev = _normalize_cuda_device(device)
    ring_mod = getattr(ck, "prefetch_ring", None)
    self_credit = ring_mod.SELF_CREDIT if ring_mod is not None else 1
    regions = []
    seen = set()
    seen_groups = set()

    def _matches(t):
        return t is not None and t.device.type != "meta" and _normalize_cuda_device(t.device) == dev

    def _add_tensor(t):
        if not _matches(t):
            return
        addr = int(t.data_ptr())
        size = int(t.numel() * t.element_size())
        if addr and size > 0 and addr % 16 == 0 and size % 16 == 0 and (addr, size) not in seen:
            seen.add((addr, size))
            regions.append((addr, size, self_credit))

    def _add_weight(w):
        if isinstance(w, QuantizedTensor):
            _add_tensor(w._qdata)
        else:
            _add_tensor(w)

    def _visit(mod):
        if mod is None or getattr(mod, "_comfy_host_only", False):
            return
        if isinstance(mod, torch.Tensor):
            _add_tensor(mod)
            return
        if isinstance(mod, comfy.ops.CombinedLinear):
            if mod._v_weight is not None:
                if mod not in seen_groups:
                    seen_groups.add(mod)
                    if _vbar_slot_is_resident(mod):
                        _add_weight(mod._v_weight)
                return
            for m in mod.linears:
                _visit(m)
            return
        for s in mod.modules():
            if getattr(s, "_comfy_host_only", False):
                continue
            group = getattr(s, "_combined_linear", None)
            if group is not None and group._v_weight is not None:
                if group not in seen_groups:
                    seen_groups.add(group)
                    if _vbar_slot_is_resident(group):
                        _add_weight(group._v_weight)
                continue
            if hasattr(s, "_v"):
                if not _vbar_slot_is_resident(s):
                    continue
                w = getattr(s, "_v_weight", None)
                if w is not None:
                    _add_weight(w)
                b = getattr(s, "_v_bias", None)
                if b is not None:
                    _add_tensor(b)
                continue
            adp = getattr(s, "_dp4a_adapter", None)
            if adp is not None and getattr(adp, "qweight", None) is not None:
                _add_tensor(adp.qweight)
                continue
            w = getattr(s, "weight", None)
            if w is not None and not getattr(s, "comfy_cast_weights", False):
                _add_weight(w)
            b = getattr(s, "bias", None)
            if b is not None and not getattr(s, "comfy_cast_weights", False):
                _add_tensor(b)

    for item in modules:
        _visit(item)
    return regions


def _is_target_device_capturing(dev):
    """Check capture scope or CUDA stream capture on the target device BEFORE any probe or alloc."""
    if ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) > 0:
        return True
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


@contextlib.contextmanager
def graph_capture_scope(device):
    """Atomically retire live issuers and mark `device` in CUDA graph capture under PREFETCH_RING_LOCK.

    Retires active issuers without bumping `PREFETCH_RING_GENERATION` (CUDA graph capture does
    not move or evict VBAR allocations; actual VBAR faults/evictions bump generations via
    `prefetch_ring_mutation_scope` / `invalidate_prefetch_ring`). While active,
    `prefetch_ring_begin()`, `prefetch_once_regions()`, `prefetch_once_modules()`, and
    `launch_prefetch_once_block()` refuse to launch new issuers on `device`, making it impossible
    for another thread to launch an issuer between pre-capture retirement and capture completion.
    """
    dev = _normalize_cuda_device(device)
    with PREFETCH_RING_LOCK:
        _stop_prefetch_ring(device=dev, retire=True)
        ACTIVE_GRAPH_CAPTURE_DEVICES[dev] = ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) + 1
    try:
        yield
    finally:
        with PREFETCH_RING_LOCK:
            remaining = ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) - 1
            if remaining > 0:
                ACTIVE_GRAPH_CAPTURE_DEVICES[dev] = remaining
            else:
                ACTIVE_GRAPH_CAPTURE_DEVICES.pop(dev, None)


def _submit_prefetch_once_locked(clean, dev, *, max_bytes=0, chunk_bytes=PREFETCH_RING_CHUNK):
    """Submit filtered one-shot regions while PREFETCH_RING_LOCK is held.

    Double-buffers `oneshot_dev[0/1]` and issues stream-ordered `retire_prefetch_ring(dev, sync=False)`
    BEFORE overwriting the inactive device descriptor buffer so a previous issuer CTA can never read
    overwritten descriptors. Records `dev` in `ACTIVE_ONESHOT_DEVICES` and `_ISSUER_USED_DEVICES`
    BEFORE invoking the native launch so even a partially failing launch is always retired.
    """
    if ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) > 0:
        return False
    prefetch_once_fn = getattr(ck, "prefetch_ring_once", None)
    if prefetch_once_fn is None:
        ring_mod = getattr(ck, "prefetch_ring", None)
        prefetch_once_fn = getattr(ring_mod, "prefetch_once", None) if ring_mod is not None else None
    if prefetch_once_fn is None or not _prefetch_ring_is_available(dev):
        return False
    count = len(clean)
    if dev.type == "cuda":
        pool = _PREFETCH_RING_POOLS.get(dev)
        malloc_graph = MALLOC_GRAPHS.get(threading.get_ident())
        in_malloc_graph = malloc_graph is not None and getattr(malloc_graph, "_comfy_active", False)
        if pool is None or "oneshot_dev" not in pool:
            if in_malloc_graph:
                return False
            pool = _ensure_prefetch_ring_pool(dev)
        if pool is None or "oneshot_dev" not in pool or count > pool["capacity"]:
            return False
        next_parity = pool.get("oneshot_parity", 0) ^ 1
        oneshot_copied = pool["oneshot_copied"]
        oneshot_copied[next_parity].synchronize()
        # Stream-order inactive descriptor buffer write strictly AFTER any prior issuer retires.
        if dev in ACTIVE_ONESHOT_DEVICES or (ACTIVE_PREFETCH_RING is not None and ACTIVE_PREFETCH_RING.device == dev):
            _retire_prefetch_ring_device(dev, disable=False, sync=False)
        cpu_desc = torch.tensor(clean, dtype=torch.int64)
        host = pool["oneshot_host"][next_parity, :count]
        host.copy_(cpu_desc)
        dst = pool["oneshot_dev"][next_parity][:count]
        with torch.cuda.device(dev):
            dst.copy_(host, non_blocking=True)
            oneshot_copied[next_parity].record(torch.cuda.current_stream(dev))
            # Mark device tracked BEFORE native launch so partial failure still triggers retire.
            ACTIVE_ONESHOT_DEVICES.add(dev)
            _ENDED_ONESHOT_DEVICES.discard(dev)
            _ISSUER_USED_DEVICES.add(dev)
            prefetch_once_fn(dst.view(torch.uint64), count, int(max_bytes), int(chunk_bytes), dev)
        pool["oneshot_parity"] = next_parity
    else:
        if dev in ACTIVE_ONESHOT_DEVICES or (ACTIVE_PREFETCH_RING is not None and ACTIVE_PREFETCH_RING.device == dev):
            _retire_prefetch_ring_device(dev, disable=False, sync=False)
        desc = torch.tensor(clean, dtype=torch.int64, device=dev)
        ACTIVE_ONESHOT_DEVICES.add(dev)
        _ENDED_ONESHOT_DEVICES.discard(dev)
        _ISSUER_USED_DEVICES.add(dev)
        prefetch_once_fn(desc.view(torch.uint64), count, int(max_bytes), int(chunk_bytes), dev)
    PREFETCH_RING_STATS["oneshots"] += 1
    return True


def _resolve_prefetch_once_fn():
    fn = getattr(ck, "prefetch_ring_once", None)
    if fn is None:
        ring_mod = getattr(ck, "prefetch_ring", None)
        fn = getattr(ring_mod, "prefetch_once", None) if ring_mod is not None else None
    return fn


class StagedPrefetchOnceTable:
    """Immutable per-block disjoint descriptor slices pre-staged in device memory.

    Built ONCE per stable `(PREFETCH_RING_GENERATION, GRAPH_MUTATION_GENERATION, device, seq_len)`
    so steady-state MoE decode launches `prefetch_once` for any block `i` in O(1) with ZERO
    residency walks, ZERO H2D copies, ZERO Event.synchronize(), and ZERO per-layer retire.
    Because every block reads its own immutable disjoint slice `[offset_i : offset_i + count_i]`
    of `staged_dev[parity]`, consecutive layers can never overwrite each other's descriptors,
    and any VBAR/slab/graph mutation bumps generation and invalidates the table immediately.
    """

    __slots__ = (
        "device",
        "ring_gen",
        "mut_gen",
        "seq_len",
        "max_bytes",
        "lookahead_env",
        "slices",
        "region_count",
        "_prefetch_once_fn",
        "_uses_pool",
        "_storage",
        "_h2d_done_event",
        "_waited_stream_ids",
    )

    def __init__(
        self,
        device,
        ring_gen,
        mut_gen,
        seq_len,
        max_bytes,
        lookahead_env,
        slices,
        region_count,
        prefetch_once_fn,
        uses_pool,
        storage,
        h2d_done_event=None,
        waited_stream_ids=None,
    ):
        self.device = device
        self.ring_gen = ring_gen
        self.mut_gen = mut_gen
        self.seq_len = seq_len
        self.max_bytes = max_bytes
        self.lookahead_env = lookahead_env
        self.slices = slices
        self.region_count = region_count
        self._prefetch_once_fn = prefetch_once_fn
        self._uses_pool = uses_pool
        self._storage = storage
        self._h2d_done_event = h2d_done_event
        self._waited_stream_ids = set() if waited_stream_ids is None else set(waited_stream_ids)


def build_prefetch_once_table(
    block_modules,
    device,
    *,
    seq_len=1,
    max_bytes=0,
    chunk_bytes=PREFETCH_RING_CHUNK,
    lookahead_env="",
):
    """Pre-stage all blocks' live VBAR/device spine regions into disjoint device slices ONCE.

    Returns a `StagedPrefetchOnceTable` (which may have empty slices if no resident spine regions
    exist) or `None` when capture is active, prefetch_once is unavailable, inside malloc_graph
    without a pre-allocated pool, or total regions exceed pool capacity.
    """
    dev = _normalize_cuda_device(device)
    if _is_target_device_capturing(dev):
        return None
    with PREFETCH_RING_LOCK:
        if ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) > 0:
            return None
        prefetch_once_fn = _resolve_prefetch_once_fn()
        if prefetch_once_fn is None or not _prefetch_ring_is_available(dev):
            return None
        flat = []
        spans = []
        for mods in block_modules:
            regs = collect_resident_module_regions(mods, dev, seq_len=seq_len)
            if regs:
                offset = len(flat)
                flat.extend(regs)
                spans.append((offset, len(regs)))
            else:
                spans.append(None)
        total = len(flat)
        ring_gen = PREFETCH_RING_GENERATION
        mut_gen = GRAPH_MUTATION_GENERATION
        if total == 0:
            table = StagedPrefetchOnceTable(
                dev, ring_gen, mut_gen, seq_len, int(max_bytes), lookahead_env,
                (None,) * len(spans), 0, prefetch_once_fn, False, None,
            )
            PREFETCH_RING_STATS["oneshot_table_builds"] += 1
            return table
        h2d_done_event = None
        waited_stream_ids = None
        if dev.type == "cuda":
            pool = _PREFETCH_RING_POOLS.get(dev)
            malloc_graph = MALLOC_GRAPHS.get(threading.get_ident())
            in_malloc_graph = malloc_graph is not None and getattr(malloc_graph, "_comfy_active", False)
            if pool is None or "staged_dev" not in pool:
                if in_malloc_graph:
                    return None
                pool = _ensure_prefetch_ring_pool(dev)
            if pool is None or "staged_dev" not in pool or total > pool["capacity"]:
                return None
            next_parity = pool.get("staged_parity", 0) ^ 1
            staged_copied = pool["staged_copied"]
            staged_copied[next_parity].synchronize()
            # Synchronously retire any in-flight issuer BEFORE overwriting staged_dev[next_parity]
            # (happens ONLY once per table build/rebuild, NEVER on steady-state decode steps).
            if dev in ACTIVE_ONESHOT_DEVICES or (
                ACTIVE_PREFETCH_RING is not None and ACTIVE_PREFETCH_RING.device == dev
            ):
                _retire_prefetch_ring_device(dev, disable=False, sync=True)
                ACTIVE_ONESHOT_DEVICES.discard(dev)
                _ENDED_ONESHOT_DEVICES.discard(dev)
                _ISSUER_USED_DEVICES.discard(dev)
                PREFETCH_RING_STATS["retires"] += 1
            cpu_desc = torch.tensor(flat, dtype=torch.int64)
            host = pool["staged_host"][next_parity, :total]
            host.copy_(cpu_desc)
            dst = pool["staged_dev"][next_parity][:total]
            with torch.cuda.device(dev):
                build_stream = torch.cuda.current_stream(dev)
                dst.copy_(host, non_blocking=True)
                h2d_done_event = staged_copied[next_parity]
                h2d_done_event.record(build_stream)
            build_stream_id = getattr(build_stream, "cuda_stream", id(build_stream))
            waited_stream_ids = {build_stream_id}
            pool["staged_parity"] = next_parity
            buf_u64 = dst.view(torch.uint64)
            uses_pool = True
            storage = None
        else:
            buf_u64 = torch.tensor(flat, dtype=torch.int64, device=dev).view(torch.uint64)
            uses_pool = False
            storage = buf_u64
        mb = int(max_bytes)
        cb = int(chunk_bytes)
        slices = tuple(
            None if sp is None else (buf_u64[sp[0] : sp[0] + sp[1]], sp[1], mb, cb)
            for sp in spans
        )
        table = StagedPrefetchOnceTable(
            dev, ring_gen, mut_gen, seq_len, mb, lookahead_env,
            slices, total, prefetch_once_fn, uses_pool, storage,
            h2d_done_event=h2d_done_event,
            waited_stream_ids=waited_stream_ids,
        )
        if uses_pool:
            _STAGED_ONESHOT_POOL_OWNER[dev] = table
        PREFETCH_RING_STATS["oneshot_table_builds"] += 1
        return table


def launch_prefetch_once_block(table, block_idx):
    """O(1) steady-state launch of a pre-staged immutable disjoint slice for `block_idx`.

    Performs ZERO residency walks, ZERO H2D copies, ZERO Event.synchronize(), and ZERO
    per-layer retire calls. Orders any cross-stream first launch after `_h2d_done_event`
    and marks `dev` tracked before invoking the native launcher.
    Returns:
      - `True` if launched,
      - `False` if block is empty or capture is active on `table.device`,
      - `None` if `table` is None or stale (caller should rebuild).
    """
    if table is None:
        return None
    dev = table.device
    with PREFETCH_RING_LOCK:
        if (
            table.ring_gen != PREFETCH_RING_GENERATION
            or table.mut_gen != GRAPH_MUTATION_GENERATION
            or (table._uses_pool and _STAGED_ONESHOT_POOL_OWNER.get(dev) is not table)
        ):
            return None
        if ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) > 0:
            return False
        if block_idx < 0 or block_idx >= len(table.slices):
            return False
        entry = table.slices[block_idx]
        if entry is None:
            return False
        slice_tensor, count, max_bytes, chunk_bytes = entry
        if table._h2d_done_event is not None and dev.type == "cuda":
            caller_stream, caller_stream_id = _current_stream_info(dev)
            if caller_stream_id not in table._waited_stream_ids:
                if caller_stream is not None and hasattr(caller_stream, "wait_event"):
                    caller_stream.wait_event(table._h2d_done_event)
                table._waited_stream_ids.add(caller_stream_id)
        # Mark device tracked BEFORE native launch so partial failure still triggers retire.
        ACTIVE_ONESHOT_DEVICES.add(dev)
        _ENDED_ONESHOT_DEVICES.discard(dev)
        _ISSUER_USED_DEVICES.add(dev)
        table._prefetch_once_fn(slice_tensor, count, max_bytes, chunk_bytes, dev)
        PREFETCH_RING_STATS["oneshots"] += 1
        return True


def prefetch_once_regions(regions, device, *, max_bytes=0, chunk_bytes=PREFETCH_RING_CHUNK):
    """Launch a finite, event-ordered side-stream L2 prefetch over `regions` on `device`.

    Checks stream capture on `device` BEFORE any availability probe, lock, or pool allocation.
    Double-buffers `oneshot_dev[0/1]`, retires prior issuers before overwriting descriptors,
    and registers `device` in `ACTIVE_ONESHOT_DEVICES` for retirement and barrier tracking.
    """
    dev = _normalize_cuda_device(device)
    if _is_target_device_capturing(dev):
        return False
    clean = [
        (int(addr), int(size), int(flags))
        for addr, size, flags in (regions or ())
        if addr and size > 0 and addr % 16 == 0 and size % 16 == 0
    ]
    if not clean:
        return False
    with PREFETCH_RING_LOCK:
        return _submit_prefetch_once_locked(clean, dev, max_bytes=max_bytes, chunk_bytes=chunk_bytes)


def prefetch_once_modules(modules, device, *, seq_len=1, max_bytes=0, chunk_bytes=PREFETCH_RING_CHUNK):
    """Atomically validate residency, collect VBAR/device regions, and submit `prefetch_once`.

    Holding PREFETCH_RING_LOCK across collection and submission prevents concurrent VBAR eviction
    or dirtying between reading addresses and launching the one-shot issuer.
    """
    dev = _normalize_cuda_device(device)
    if _is_target_device_capturing(dev):
        return False
    with PREFETCH_RING_LOCK:
        if ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) > 0:
            return False
        regions = collect_resident_module_regions(modules, dev, seq_len=seq_len)
        if not regions:
            return False
        return _submit_prefetch_once_locked(regions, dev, max_bytes=max_bytes, chunk_bytes=chunk_bytes)


def _prefetch_ring_plan(layers, caches, seq_len, device=None):
    """Build `(regions, kv_rows, kv_groups, credits)` in exact decode read order.

    A layer lists its reads through `prefetch_reads(cache)` (its cache, ops modules, CombinedLinear
    groups, and stable plain tensors), otherwise its quantized weights in module order. A layer's
    attention state is listed ahead of its weights: a late credit only narrows the window, an early
    one would let the issuer skip weights. Reads no decode kernel credits are flagged for the issuer
    to credit itself. Returns `(None, None, None, 0)` while any required weight or credited cache
    is not resident on `device`.
    """
    regions = []
    kv_rows = []
    kv_groups = []
    credits = 0
    seen_groups = set()
    ring_mod = getattr(ck, "prefetch_ring", None)
    self_credit = ring_mod.SELF_CREDIT if ring_mod is not None else 1
    credit_kv = ring_mod.CREDIT_KV if ring_mod is not None else 1
    target_dev = None if device is None else _normalize_cuda_device(device)

    def _tensor_matches_device(tensor):
        if tensor is None or tensor.device.type == "meta":
            return False
        if target_dev is not None and _normalize_cuda_device(tensor.device) != target_dev:
            return False
        return True

    def add(address, size, flags=0):
        # Reject zero-size, null, or misaligned regions (bulk prefetch requires 16-byte granularity).
        if address and size > 0 and address % 16 == 0 and size % 16 == 0:
            regions.append((address, size, flags))

    def add_tensor(tensor):
        if not _tensor_matches_device(tensor):
            return
        add(tensor.data_ptr(), tensor.numel() * tensor.element_size(), self_credit)

    def add_weight(weight):
        if isinstance(weight, QuantizedTensor):
            if not _tensor_matches_device(weight._qdata):
                return False
            # only the streamed W4A8/W6A8 decode (M<=32) and the int8 GEMV (M<=2) credit the ring
            if weight._layout_cls == "AsymW4A8Int8Layout":
                if not weight._params.mma_packed or seq_len > 32:
                    return True
            elif weight._layout_cls != "TensorWiseINT8Layout" or seq_len > 2 or weight.shape[1] % 16:
                return True
            add(weight._qdata.data_ptr(), weight._qdata.numel() * weight._qdata.element_size())
            return True
        if not _tensor_matches_device(weight):
            return False
        add_tensor(weight)
        return True

    def add_module(s):
        adp = getattr(s, "_dp4a_adapter", None)
        if adp is not None and getattr(adp, "is_group32", False) and not getattr(adp, "convrot", False):
            if hasattr(s, "_v"):
                if not _vbar_slot_is_resident(s):
                    return False
                qw = getattr(s, "_v_weight", None)
            else:
                qw = getattr(adp, "qweight", None)
            if qw is None or not _tensor_matches_device(qw):
                return False
            add(qw.data_ptr(), qw.numel() * qw.element_size(), 0)
            return True
        if isinstance(s, comfy.ops.CombinedLinear):
            if s._v_weight is not None:
                if s not in seen_groups:
                    seen_groups.add(s)
                    if not _vbar_slot_is_resident(s) or not add_weight(s._v_weight):
                        return False
                return True
            return all(add_module(m) for m in s.linears)
        group = getattr(s, "_combined_linear", None)
        if group is not None and group._v_weight is not None:
            if group not in seen_groups:
                seen_groups.add(group)
                if not _vbar_slot_is_resident(group) or not add_weight(group._v_weight):
                    return False
            return True
        if hasattr(s, "_v") and not _vbar_slot_is_resident(s):
            return False
        weight = getattr(s, "_v_weight", None)
        if weight is None:
            return not isinstance(getattr(s, "weight", None), QuantizedTensor)
        if not add_weight(weight):
            return False
        bias = getattr(s, "_v_bias", None)
        if bias is not None:
            if not _tensor_matches_device(bias):
                return False
            add_tensor(bias)
        return True

    def add_cache(cache, cache_idx):
        nonlocal credits
        credit = _prefetch_ring_credit(cache)
        if not credit:
            return True
        raw_state = _call_prefetch_regions(cache, seq_len, target_dev)
        if raw_state is None:
            # Credited cache could not establish residency on target_dev: fail the entire plan
            # closed rather than silently constructing partial credit coverage.
            return False
        state = [(address, size) for address, size in raw_state if address and size > 0 and address % 16 == 0 and size % 16 == 0]
        if len(state) != len(raw_state):
            return False
        if state:
            credits |= credit
        if credit == credit_kv and state:
            indices = list(range(len(regions), len(regions) + len(state)))
            kv_rows.extend(indices)
            kv_groups.append((cache_idx, indices))
        regions.extend((address, size, 0) for address, size in state)
        return True

    if caches is None:
        caches = [None] * len(layers)
    for cache_idx, (layer, cache) in enumerate(zip(layers, caches)):
        if hasattr(layer, "prefetch_reads"):
            try:
                reads = layer.prefetch_reads(cache, seq_len)
            except TypeError:
                reads = layer.prefetch_reads(cache)
        else:
            reads = [cache] + [s for s in layer.modules() if isinstance(getattr(s, "weight", None), QuantizedTensor)]
        for read in reads:
            if read is None:
                continue
            if isinstance(read, tuple) and len(read) == 2 and isinstance(read[0], torch.Tensor):
                tensor, flags = read
                if not _tensor_matches_device(tensor):
                    return None, None, None, 0
                add(tensor.data_ptr(), tensor.numel() * tensor.element_size(), int(flags))
            elif isinstance(read, torch.Tensor):
                add_tensor(read)
            elif hasattr(read, "prefetch_credit"):
                if not add_cache(read, cache_idx):
                    return None, None, None, 0
            elif not add_module(read):
                return None, None, None, 0
    return regions, kv_rows, kv_groups, credits


def _prefetch_ring_regions(layers, caches, seq_len, device=None):
    """(address, bytes, flags) of everything the step's decode kernels read, in read order, the
    KV region indices and the credit mask."""
    regions, kv_rows, _, credits = _prefetch_ring_plan(layers, caches, seq_len, device=device)
    return regions, kv_rows, credits


class CompiledPrefetchRing:
    def __init__(self, device, key, regions, kv_rows, credits, kv_groups=None):
        total_bytes = sum(size for _, size, _ in regions) if regions else 0
        if not regions or total_bytes <= 0:
            raise ValueError("CompiledPrefetchRing requires non-empty regions with positive total bytes")
        self.device = _normalize_cuda_device(device)
        self.key = key
        self.credits = credits
        self.total_bytes = total_bytes
        self.static_bytes = sum(size for idx, (_, size, _) in enumerate(regions) if idx not in set(kv_rows or ()))
        self._count = len(regions)
        self._regions_cpu = torch.tensor(regions, dtype=torch.int64)
        # KV byte counts grow every step: rewritten into a double-buffered device descriptor pair
        # (via a pinned host double buffer) and published by configure() so refresh() never mutates
        # a descriptor buffer that a previous issuer may still read.
        self.kv_rows = torch.tensor(kv_rows, dtype=torch.int64) if kv_rows else None
        self.kv_groups = (
            [(cache_idx, torch.tensor(indices, dtype=torch.int64)) for cache_idx, indices in kv_groups]
            if kv_rows and kv_groups else []
        )
        self._initial_kv_sizes = self._extract_kv_sizes(regions)
        self._staged_kv_sizes = None if self._initial_kv_sizes is None else [list(g) for g in self._initial_kv_sizes]
        self.copied = None
        self.host = None
        self.parity = 0
        self._uses_pool = False
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            pool = _PREFETCH_RING_POOLS.get(self.device)
            malloc_graph = MALLOC_GRAPHS.get(threading.get_ident())
            in_malloc_graph = malloc_graph is not None and getattr(malloc_graph, "_comfy_active", False)
            if pool is None:
                if in_malloc_graph:
                    raise RuntimeError("Prefetch ring descriptor pool must be pre-allocated before malloc_graph_scope")
                pool = _ensure_prefetch_ring_pool(self.device)
            if pool is None or self._count > pool["capacity"]:
                raise ValueError(
                    f"Prefetch ring region count {self._count} exceeds pre-allocated pool capacity "
                    f"{0 if pool is None else pool['capacity']}"
                )
            self._pool = pool
            self._uses_pool = True
            self.stage_to_pool()
        else:
            buf0 = self._regions_cpu.to(device=self.device)
            self.descriptors_bufs = [buf0, buf0.clone()] if kv_rows else [buf0]
            self.descriptors = self.descriptors_bufs[0]
            if kv_rows:
                self.host = torch.stack((self._regions_cpu, self._regions_cpu.clone()), dim=0)
        self.lookahead, self.min_lead = prefetch_ring_lookahead(self.device)
        self._lookahead_env = os.environ.get("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "")
        logging.info("Comfy prefetch ring: %d regions (%.2f GiB), lookahead %d MiB", len(regions),
                     total_bytes / (1024 ** 3), self.lookahead >> 20)

    def stage_to_pool(self):
        """Copy this ring's descriptors into the pre-allocated per-device pool without CUDA allocation.

        Caller MUST have retired any previous active ring on `self.device` first.
        """
        if not self._uses_pool:
            return
        pool = self._pool
        count = self._count
        copied = pool["copied"]
        # Ensure any previous async H2D copy from either pinned staging slot has completed.
        copied[0].synchronize()
        copied[1].synchronize()
        host = pool["host"][:, :count, :]
        host[0].copy_(self._regions_cpu)
        dev0 = pool["dev"][0][:count]
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            dev0.copy_(host[0], non_blocking=True)
            copied[0].record(stream)
            if self.kv_rows is not None:
                host[1].copy_(self._regions_cpu)
                dev1 = pool["dev"][1][:count]
                dev1.copy_(host[1], non_blocking=True)
                copied[1].record(stream)
                self.descriptors_bufs = [dev0, dev1]
                self.host = host
            else:
                self.descriptors_bufs = [dev0]
                self.host = None
        self.copied = copied
        self.descriptors = dev0
        self.parity = 0
        self.total_bytes = int(self._regions_cpu[:, 1].sum().item())
        self._staged_kv_sizes = None if self._initial_kv_sizes is None else [list(g) for g in self._initial_kv_sizes]
        _PREFETCH_RING_POOL_OWNER[self.device] = self

    def _extract_kv_sizes(self, regions):
        if self.kv_groups:
            return [[int(regions[int(idx)][1]) for idx in indices.tolist()] for _, indices in self.kv_groups]
        if self.kv_rows is not None:
            return [[int(regions[int(idx)][1]) for idx in self.kv_rows.tolist()]]
        return None

    def needs_kv_refresh(self, kv_updates, step_bytes=PREFETCH_RING_KV_REFRESH_STEP):
        """Return True when KV sizes must be refreshed into device descriptors.

        Refreshes immediately on first staging, shape change, or any size decrease (speculative
        rollback), and coalesces upward growth below `step_bytes` to avoid per-token H2D/configure
        host overhead while keeping descriptor sizes <= actual credited bytes (never stalling).
        """
        staged = self._staged_kv_sizes
        if staged is None:
            return True
        if isinstance(kv_updates, int):
            if len(staged) != 1:
                return True
            for prev in staged[0]:
                if kv_updates < prev or kv_updates - prev >= step_bytes:
                    return True
            return False
        if len(kv_updates) != len(staged):
            return True
        for prev_group, sizes in zip(staged, kv_updates):
            if len(sizes) != len(prev_group):
                return True
            for prev, cur in zip(prev_group, sizes):
                if cur < prev or cur - prev >= step_bytes:
                    return True
        return False

    def configure(self):
        if len(self.descriptors) == 0 or self.total_bytes <= 0 or self.lookahead <= 0:
            return False
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                ck.configure_prefetch_ring(
                    self.descriptors.view(torch.uint64), len(self.descriptors),
                    self.lookahead, self.min_lead, PREFETCH_RING_CHUNK, self.credits,
                )
        else:
            ck.configure_prefetch_ring(
                self.descriptors.view(torch.uint64), len(self.descriptors),
                self.lookahead, self.min_lead, PREFETCH_RING_CHUNK, self.credits,
            )
        PREFETCH_RING_STATS["configures"] += 1
        return True

    def refresh(self, kv_updates, *, already_retired=False):
        """Update KV region sizes into the inactive device descriptor buffer.

        Caller publishes the new buffer via configure() before start(), guaranteeing no live
        issuer ever reads a buffer while it is being rewritten. Bookkeeping (parity, total_bytes,
        descriptors) is committed only after validation, retirement, and copy succeed.
        Returns False if the updated regions are empty or misaligned.
        """
        if isinstance(kv_updates, int):
            if kv_updates < 0 or kv_updates % 16 != 0:
                return False
            kv_total = kv_updates * len(self.kv_rows)
        else:
            if len(kv_updates) != len(self.kv_groups):
                return False
            kv_total = 0
            for (_, indices), sizes in zip(self.kv_groups, kv_updates):
                if len(sizes) != len(indices):
                    return False
                if any(s < 0 or s % 16 != 0 for s in sizes):
                    return False
                kv_total += sum(sizes)
        step_total = self.static_bytes + kv_total
        if step_total <= 0:
            return False

        next_parity = self.parity ^ 1
        if self.copied is not None:
            # the pinned row is reused every other step: its previous copy must have landed
            self.copied[next_parity].synchronize()
        if not already_retired and _prefetch_ring_is_available(self.device):
            # Stream-order the inactive buffer overwrite after any prior issuer retirement.
            _retire_prefetch_ring_device(self.device, disable=False, sync=False)
        host = self.host[next_parity]
        if isinstance(kv_updates, int):
            host[:, 1].index_fill_(0, self.kv_rows, kv_updates)
        else:
            for (_, indices), sizes in zip(self.kv_groups, kv_updates):
                if len(set(sizes)) == 1:
                    host[:, 1].index_fill_(0, indices, sizes[0])
                else:
                    host[indices, 1] = torch.tensor(sizes, dtype=torch.int64)
        dst = self.descriptors_bufs[next_parity]
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                dst.copy_(host, non_blocking=True)
                self.copied[next_parity].record(torch.cuda.current_stream(self.device))
        else:
            dst.copy_(host)
        self.parity = next_parity
        self.total_bytes = step_total
        self.descriptors = dst
        if isinstance(kv_updates, int):
            self._staged_kv_sizes = [[kv_updates] * len(self.kv_rows)]
        else:
            self._staged_kv_sizes = [list(sizes) for sizes in kv_updates]
        return True


def _retire_prefetch_ring_device(device, *, disable=True, sync=True):
    """Disable and/or retire the Kitchen prefetch ring side stream on `device`."""
    if disable and hasattr(ck, "disable_prefetch_ring"):
        try:
            ck.disable_prefetch_ring(device, sync=sync)
            return
        except TypeError:
            ck.disable_prefetch_ring(device)
    if hasattr(ck, "retire_prefetch_ring"):
        try:
            ck.retire_prefetch_ring(device, sync=sync)
        except TypeError:
            if sync:
                ck.retire_prefetch_ring(device)


def _retire_oneshot_devices_locked(device=None, *, retire=True, skip_device=None):
    """Retire tracked standalone one-shot devices.

    Only discards `odev` from `ACTIVE_ONESHOT_DEVICES` after a host-synchronized (`retire=True`)
    retirement succeeds; async (`retire=False`) preserves tracking for subsequent sync drains
    and cross-stream retirement checks.
    """
    if device is None:
        targets = [d for d in list(ACTIVE_ONESHOT_DEVICES) if d != skip_device]
    else:
        norm_dev = _normalize_cuda_device(device)
        targets = [norm_dev] if (norm_dev in ACTIVE_ONESHOT_DEVICES and norm_dev != skip_device) else []
    retired_any = False
    for odev in targets:
        _retire_prefetch_ring_device(odev, disable=True, sync=retire)
        if retire:
            ACTIVE_ONESHOT_DEVICES.discard(odev)
            _ENDED_ONESHOT_DEVICES.discard(odev)
            _ISSUER_USED_DEVICES.discard(odev)
            PREFETCH_RING_STATS["retires"] += 1
        else:
            _ENDED_ONESHOT_DEVICES.add(odev)
        retired_any = True
    return retired_any


def _stop_prefetch_ring(device=None, *, retire=True):
    global ACTIVE_PREFETCH_RING, ACTIVE_PREFETCH_RING_OWNER, ACTIVE_PREFETCH_RING_STREAM, _ACTIVE_PREFETCH_RING_ENDED
    with PREFETCH_RING_LOCK:
        active = ACTIVE_PREFETCH_RING
        if active is None:
            retired_oneshot = _retire_oneshot_devices_locked(device=device, retire=retire)
            if retire:
                if device is not None and not retired_oneshot:
                    norm_dev = _normalize_cuda_device(device)
                    if norm_dev in _ISSUER_USED_DEVICES and _prefetch_ring_is_available(norm_dev):
                        _retire_prefetch_ring_device(norm_dev, disable=False, sync=True)
                        _ISSUER_USED_DEVICES.discard(norm_dev)
                        PREFETCH_RING_STATS["retires"] += 1
                _drain_graph_replay_streams(device)
            return retired_oneshot
        if device is not None and active.device != _normalize_cuda_device(device):
            retired_oneshot = _retire_oneshot_devices_locked(device=device, retire=retire)
            if retire:
                _drain_graph_replay_streams(device)
            return retired_oneshot
        active_stream = ACTIVE_PREFETCH_RING_STREAM
        # Retire issuer/control and drain active consumers BEFORE clearing ownership references;
        # if retirement raises (e.g. capture rejection or CUDA error), live refs stay tracked.
        _retire_prefetch_ring_device(active.device, disable=True, sync=retire)
        if retire:
            ACTIVE_ONESHOT_DEVICES.discard(active.device)
            _ENDED_ONESHOT_DEVICES.discard(active.device)
            _ISSUER_USED_DEVICES.discard(active.device)
        if device is None:
            # Global stop also retires any standalone one-shot issuers on OTHER devices.
            _retire_oneshot_devices_locked(device=None, retire=retire, skip_device=active.device)
        if retire:
            _drain_stream(active_stream)
            # Preserve requested scope: global stop (device is None) drains ALL recorded replay
            # devices, not only active.device.
            _drain_graph_replay_streams(None if device is None else active.device)
        ACTIVE_PREFETCH_RING = None
        ACTIVE_PREFETCH_RING_OWNER = None
        ACTIVE_PREFETCH_RING_STREAM = None
        _ACTIVE_PREFETCH_RING_ENDED = False
        PREFETCH_RING_STATS["stops"] += 1
        if retire:
            PREFETCH_RING_STATS["retires"] += 1
        return True


def invalidate_prefetch_ring(device=None, *, retire=True):
    """Invalidate compiled prefetch rings and join/retire any in-flight side-stream issuer
    and pending consumers.

    Called before VBAR eviction, destructive weight repacking (CombinedLinear.prepare /
    optimize_for_gemv / optimize_for_gemm), CUDA graph miss/capture, and cleanup so
    in-flight prefetches and consumers never race memory reclamation or layout mutation.
    """
    global PREFETCH_RING_GENERATION
    with PREFETCH_RING_LOCK:
        _stop_prefetch_ring(device=device, retire=retire)
        PREFETCH_RING_GENERATION += 1
        PREFETCH_RING_STATS["invalidations"] += 1


@contextlib.contextmanager
def prefetch_ring_mutation_scope(device=None, *, retire=True):
    """Hold PREFETCH_RING_LOCK across ring retirement AND destructive VBAR/repack mutation.

    Prevents any concurrent thread from starting a new ring over storage until the eviction,
    VBAR free, CombinedLinear repacking, or graph teardown finishes, and bumps
    GRAPH_MUTATION_GENERATION so any concurrently captured graph is discarded before replay.
    """
    global GRAPH_MUTATION_GENERATION
    with PREFETCH_RING_LOCK:
        invalidate_prefetch_ring(device=device, retire=retire)
        GRAPH_MUTATION_GENERATION += 1
        yield


def invalidate_group_graphs(group):
    """Drop all cached CUDA graphs that captured `group` or its member views."""
    owners = getattr(group, "_graph_owners", None)
    if not owners:
        return
    for owner in list(owners):
        _drop_graph(owner)
    owners.clear()


def invalidate_module_graphs(module):
    """Drop all cached CUDA graphs that captured an uncombined VBAR `module`."""
    owners = getattr(module, "_graph_owners", None)
    if not owners:
        return
    for owner in list(owners):
        _drop_graph(owner)
    owners.clear()


def _collect_layout_refs(roots, owner=None):
    """Capture CombinedLinear and VBAR layout/residency generations for graph reuse validation."""
    refs = []
    seen_groups = set()
    seen_modules = set()
    for root in roots:
        if root is None:
            continue
        for s in root.modules():
            group = getattr(s, "_combined_linear", None)
            if group is not None and group not in seen_groups:
                seen_groups.add(group)
                if owner is not None and hasattr(group, "_graph_owners"):
                    group._graph_owners.add(owner)
                refs.append((group, getattr(group, "_layout_generation", 0), group._v_weight is not None, None))
            if hasattr(s, "_v") and s not in seen_modules:
                seen_modules.add(s)
                if owner is not None:
                    owners = getattr(s, "_graph_owners", None)
                    if owners is None:
                        owners = weakref.WeakSet()
                        s._graph_owners = owners
                    owners.add(owner)
                refs.append((
                    s,
                    getattr(s, "_layout_generation", 0),
                    getattr(s, "_v_weight", None) is not None,
                    getattr(s, "_v_signature", None) is not None,
                ))
    return tuple(refs)


def _layout_refs_valid(layout_refs):
    """Verify every recorded CombinedLinear / VBAR module still matches its captured layout & residency."""
    for entry in layout_refs:
        if len(entry) == 4:
            obj, gen, has_weight, had_sig = entry
        else:
            obj, gen, has_weight = entry
            had_sig = None
        if getattr(obj, "_layout_generation", 0) != gen:
            return False
        if (getattr(obj, "_v_weight", None) is not None) != has_weight:
            return False
        if had_sig is not None and (getattr(obj, "_v_signature", None) is not None) != had_sig:
            return False
    return True


def _parse_nonneg_int_token(token, raw):
    if not token or not token.isascii() or not token.isdigit():
        raise ValueError(
            f"Invalid COMFY_PREFETCH_RING_LOOKAHEAD_MIB={raw!r}; expected non-negative integer MiB values"
        )
    return int(token)


def _env_prefetch_ring_lookahead_mib():
    """Optional env override `COMFY_PREFETCH_RING_LOOKAHEAD_MIB="<lookahead>[,<min_lead>]"` (MiB).

    Returns `(lookahead_mib, min_lead_mib)` or `None` when unset. Passing `"0"` or `"0,0"` disables
    the ring explicitly (rejects `"0,1"`, negatives, non-digits, and unbounded values).
    """
    raw = os.environ.get("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) == 1:
        lookahead, min_lead = _parse_nonneg_int_token(parts[0], raw), 0
    elif len(parts) == 2:
        lookahead = _parse_nonneg_int_token(parts[0], raw)
        min_lead = _parse_nonneg_int_token(parts[1], raw)
    else:
        raise ValueError(f"Invalid COMFY_PREFETCH_RING_LOOKAHEAD_MIB={raw!r}; expected '<lookahead>' or '<lookahead>,<min_lead>'")
    if lookahead == 0:
        if min_lead != 0:
            raise ValueError(
                f"Invalid COMFY_PREFETCH_RING_LOOKAHEAD_MIB={raw!r}; use '0' or '0,0' to disable"
            )
        return 0, 0
    if lookahead > PREFETCH_RING_MAX_LOOKAHEAD_MIB or min_lead >= lookahead:
        raise ValueError(
            f"Invalid COMFY_PREFETCH_RING_LOOKAHEAD_MIB={raw!r}; require 0 <= min_lead < lookahead <= {PREFETCH_RING_MAX_LOOKAHEAD_MIB}"
        )
    return lookahead, min_lead


def prefetch_ring_lookahead(device):
    dev = _normalize_cuda_device(device)
    if dev.type != "cuda":
        return 0, 0
    l2_mib = torch.cuda.get_device_properties(dev).L2_cache_size >> 20
    override = _env_prefetch_ring_lookahead_mib()
    if override is not None:
        lookahead, min_lead = override
        if lookahead > 0 and l2_mib > 0 and lookahead > l2_mib:
            raise ValueError(
                f"Invalid COMFY_PREFETCH_RING_LOOKAHEAD_MIB: lookahead {lookahead} MiB exceeds device L2 {l2_mib} MiB"
            )
    else:
        lookahead, min_lead = PREFETCH_RING_LOOKAHEAD_MIB.get(l2_mib, (0, 0))
    return lookahead << 20, min_lead << 20


def prefetch_ring_end(device):
    """Stream-ordered disable/retire at the end of a target decode step or MoE expert barrier.

    Stops any active compiled ring OR standalone `prefetch_once` issuer on `device` and gates
    subsequent consumer credits so trailing unlisted consumers (lm_head, DFlash drafter, MTP head,
    or MoE CLOCK-slab routed experts) do not advance or race the side-stream issuer.
    """
    global _ACTIVE_PREFETCH_RING_ENDED
    dev = _normalize_cuda_device(device)
    with PREFETCH_RING_LOCK:
        active = ACTIVE_PREFETCH_RING
        has_compiled = active is not None and active.device == dev and not _ACTIVE_PREFETCH_RING_ENDED
        has_oneshot = dev in ACTIVE_ONESHOT_DEVICES and dev not in _ENDED_ONESHOT_DEVICES
        if not has_compiled and not has_oneshot:
            return False
        _retire_prefetch_ring_device(dev, disable=True, sync=False)
        if has_compiled:
            _ACTIVE_PREFETCH_RING_ENDED = True
        if dev in ACTIVE_ONESHOT_DEVICES:
            _ENDED_ONESHOT_DEVICES.add(dev)
        # Keep `dev` in ACTIVE_ONESHOT_DEVICES until host-synchronized `retire=True` completes
        # so subsequent global invalidation or cross-stream reuse always observes it.
        PREFETCH_RING_STATS["stops"] += 1
        return True


def prefetch_ring_begin(layers, device, seq_len, caches, *, require_malloc_graph=True):
    """Start the L2 prefetch ring over one graphed decode step of `layers`."""
    global ACTIVE_PREFETCH_RING, ACTIVE_PREFETCH_RING_OWNER, ACTIVE_PREFETCH_RING_STREAM, _ACTIVE_PREFETCH_RING_ENDED
    dev = _normalize_cuda_device(device)
    thread_id = threading.get_ident()
    malloc_graph = MALLOC_GRAPHS.get(thread_id)
    in_malloc_graph = malloc_graph is not None and getattr(malloc_graph, "_comfy_active", False)
    # eager layers do not bump the generation: their weights may move under a built ring
    if (require_malloc_graph and not in_malloc_graph) or args.disable_cuda_graphs or not _prefetch_ring_is_available(dev):
        _stop_prefetch_ring()
        return
    with PREFETCH_RING_LOCK:
        if ACTIVE_GRAPH_CAPTURE_DEVICES.get(dev, 0) > 0:
            return
        ring = getattr(layers, "_prefetch_ring", None)
        raw_lookahead_env = os.environ.get("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "")
        if (
            ring is not None
            and ring.key[0] == PREFETCH_RING_GENERATION
            and ring.key[1] == seq_len
            and ring.key[2] == dev
            and getattr(ring, "_lookahead_env", None) == raw_lookahead_env
        ):
            lookahead_cfg = ring.key[3]
            key = ring.key
        else:
            lookahead_cfg = prefetch_ring_lookahead(dev)
            key = (PREFETCH_RING_GENERATION, seq_len, dev, lookahead_cfg)
        if ring is None or ring.key != key:
            # build only after a full step at this generation (every layer replayed its graph), so
            # the resident weights are where _v_weight says they are
            regions = kv_rows = kv_groups = None
            credits = 0
            if getattr(layers, "_prefetch_ring_seen", None) == key and lookahead_cfg[0] > 0:
                regions, kv_rows, kv_groups, credits = _prefetch_ring_plan(layers, caches, seq_len, device=dev)
            layers._prefetch_ring_seen = key
            if not regions or sum(size for _, size, _ in regions) <= 0:
                PREFETCH_RING_STATS["empty_skips"] += 1
                _stop_prefetch_ring()
                return
            if dev.type == "cuda":
                pool = _PREFETCH_RING_POOLS.get(dev)
                if pool is None and not require_malloc_graph and not in_malloc_graph:
                    pool = _ensure_prefetch_ring_pool(dev)
                if pool is None or len(regions) > pool["capacity"]:
                    logging.warning(
                        "Comfy prefetch ring: skipping %d regions (pool=%s, cap=%d) to avoid CUDA allocation inside malloc_graph",
                        len(regions), pool is not None, 0 if pool is None else pool["capacity"],
                    )
                    PREFETCH_RING_STATS["empty_skips"] += 1
                    _stop_prefetch_ring()
                    return
                # Retire any active ring on this device BEFORE writing into its shared descriptor pool.
                if ACTIVE_PREFETCH_RING is not None:
                    _stop_prefetch_ring(retire=True)
            ring = CompiledPrefetchRing(dev, key, regions, kv_rows, credits, kv_groups=kv_groups)
            kv_group_set = {cache_idx for cache_idx, _ in ring.kv_groups}
            ring._kv_base_sigs = (
                tuple(
                    (
                        (st[0], st[1], st[2], st[4:])
                        if (
                            caches is not None
                            and cache_idx < len(caches)
                            and caches[cache_idx] is not None
                            and hasattr(caches[cache_idx], "prefetch_region_state")
                            and (st := caches[cache_idx].prefetch_region_state(seq_len, dev))
                        )
                        else None
                    )
                    for cache_idx, _ in ring.kv_groups
                )
                if ring.kv_groups
                else None
            )
            static_sigs = []
            if caches is not None:
                ring_mod = getattr(ck, "prefetch_ring", None)
                credit_kv = ring_mod.CREDIT_KV if ring_mod is not None else 1
                for cache_idx, cache in enumerate(caches):
                    if cache_idx in kv_group_set or cache is None or not hasattr(cache, "prefetch_credit"):
                        continue
                    credit_bit = _prefetch_ring_credit(cache)
                    if not credit_bit or not (credits & credit_bit) or credit_bit == credit_kv:
                        continue
                    if hasattr(cache, "prefetch_region_state"):
                        st = cache.prefetch_region_state(seq_len, dev)
                        if st:
                            static_sigs.append((cache_idx, st))
            ring._static_cache_sigs = tuple(static_sigs)
            layers._prefetch_ring = ring
            PREFETCH_RING_MODULES.add(layers)
            PREFETCH_RING_STATS["builds"] += 1
        stream, stream_id = _current_stream_info(dev)
        owner = (thread_id, stream_id)
        needs_configure = ACTIVE_PREFETCH_RING is not ring
        if ACTIVE_PREFETCH_RING is not ring:
            if ACTIVE_PREFETCH_RING is not None:
                # _stop_prefetch_ring(retire=True) retires issuer AND drains previous consumer stream.
                _stop_prefetch_ring(retire=True)
            if getattr(ring, "_uses_pool", False) and _PREFETCH_RING_POOL_OWNER.get(ring.device) is not ring:
                ring.stage_to_pool()
        elif ACTIVE_PREFETCH_RING_OWNER != owner:
            # Serialized ownership handoff across threads or streams: retire old issuer AND
            # drain the previous owner's pending consumers BEFORE transferring ownership.
            prev_stream = ACTIVE_PREFETCH_RING_STREAM
            _retire_prefetch_ring_device(ring.device, disable=False, sync=True)
            _drain_stream(prev_stream)
            PREFETCH_RING_STATS["retires"] += 1
            ACTIVE_PREFETCH_RING_OWNER = owner
            ACTIVE_PREFETCH_RING_STREAM = stream
        already_retired = (
            ACTIVE_PREFETCH_RING is None
            or (ACTIVE_PREFETCH_RING is ring and _ACTIVE_PREFETCH_RING_ENDED)
        )
        static_sigs = getattr(ring, "_static_cache_sigs", ())
        if static_sigs:
            if caches is None:
                invalidate_prefetch_ring(dev, retire=True)
                return
            for cache_idx, expected_st in static_sigs:
                if cache_idx >= len(caches):
                    invalidate_prefetch_ring(dev, retire=True)
                    return
                cache = caches[cache_idx]
                fn = getattr(cache, "prefetch_region_state", None) if cache is not None else None
                if fn is None:
                    invalidate_prefetch_ring(dev, retire=True)
                    return
                cur_st = fn(seq_len, dev)
                if cur_st != expected_st:
                    invalidate_prefetch_ring(dev, retire=True)
                    return
        refreshed = False
        if ring.kv_groups:
            kv_updates = None
            base_sigs = getattr(ring, "_kv_base_sigs", None)
            if base_sigs is not None:
                # O(1) fast path: check residency, base pointers, strides, shape/dtype, and uniform
                # row_bytes without constructing per-head tensor views or descriptor lists on steady-state steps.
                staged = ring._staged_kv_sizes
                needs_ref = staged is None or len(staged) != len(ring.kv_groups)
                uniform_sizes = []
                for g_i, (cache_idx, indices) in enumerate(ring.kv_groups):
                    if caches is None or cache_idx >= len(caches):
                        invalidate_prefetch_ring(dev, retire=True)
                        return
                    sig = base_sigs[g_i]
                    if sig is None:
                        kv_updates = []
                        break
                    cache = caches[cache_idx]
                    fn = getattr(cache, "prefetch_region_state", None) if cache is not None else None
                    if fn is None:
                        invalidate_prefetch_ring(dev, retire=True)
                        return
                    fast = fn(seq_len, dev)
                    if fast is None or not fast:
                        invalidate_prefetch_ring(dev, retire=True)
                        return
                    kptr, vptr, nreg, row_bytes = fast[0], fast[1], fast[2], fast[3]
                    if (kptr, vptr, nreg, fast[4:]) != sig or nreg != len(indices):
                        invalidate_prefetch_ring(dev, retire=True)
                        return
                    uniform_sizes.append(row_bytes)
                    if not needs_ref:
                        prev_g = staged[g_i]
                        if (
                            len(prev_g) != nreg
                            or row_bytes < prev_g[0]
                            or row_bytes - prev_g[0] >= PREFETCH_RING_KV_REFRESH_STEP
                        ):
                            needs_ref = True
                if kv_updates is None and needs_ref:
                    kv_updates = [[rb] * len(indices) for rb, (_, indices) in zip(uniform_sizes, ring.kv_groups)]
                    if not ring.refresh(kv_updates, already_retired=already_retired):
                        PREFETCH_RING_STATS["empty_skips"] += 1
                        _stop_prefetch_ring(device=dev, retire=True)
                        return
                    refreshed = True
            if base_sigs is None or kv_updates == []:
                kv_updates = []
                for cache_idx, _ in ring.kv_groups:
                    if caches is None or cache_idx >= len(caches):
                        invalidate_prefetch_ring(dev, retire=True)
                        return
                    state = _call_prefetch_regions(caches[cache_idx], seq_len, dev)
                    if state is None:
                        invalidate_prefetch_ring(dev, retire=True)
                        return
                    kv_updates.append([size for _, size in state])
                if ring.needs_kv_refresh(kv_updates):
                    if not ring.refresh(kv_updates, already_retired=already_retired):
                        PREFETCH_RING_STATS["empty_skips"] += 1
                        _stop_prefetch_ring(device=dev, retire=True)
                        return
                    refreshed = True
        elif ring.kv_rows is not None:
            kv_cache = next((c for c in (caches or ()) if getattr(c, "prefetch_credit", None) == "kv"), None)
            if kv_cache is None:
                invalidate_prefetch_ring(dev, retire=True)
                return
            state = _call_prefetch_regions(kv_cache, seq_len, dev)
            if not state:
                PREFETCH_RING_STATS["empty_skips"] += 1
                _stop_prefetch_ring(device=dev, retire=True)
                return
            if ring.needs_kv_refresh(state[0][1]):
                if not ring.refresh(state[0][1], already_retired=already_retired):
                    PREFETCH_RING_STATS["empty_skips"] += 1
                    _stop_prefetch_ring(device=dev, retire=True)
                    return
                refreshed = True
        if needs_configure or refreshed:
            # Publish the newly selected/refreshed device descriptor buffer before start().
            if not ring.configure():
                PREFETCH_RING_STATS["empty_skips"] += 1
                _stop_prefetch_ring(device=dev, retire=True)
                return
            ACTIVE_PREFETCH_RING = ring
            ACTIVE_PREFETCH_RING_OWNER = owner
            ACTIVE_PREFETCH_RING_STREAM = stream
        _ACTIVE_PREFETCH_RING_ENDED = False
        _ISSUER_USED_DEVICES.add(dev)
        ck.start_prefetch_ring(dev)
        PREFETCH_RING_STATS["starts"] += 1


def get_graph_stats():
    """Return a snapshot of real CUDA graph capture/replay/miss/reset counters."""
    return {
        **GRAPH_STATS,
        "malloc_graph_breaks": MALLOC_GRAPH_BREAKS,
        "malloc_graph_rogues": MALLOC_GRAPH_ROGUES,
        "malloc_graph_used": MALLOC_GRAPH_USED,
    }


def reset_graph_stats():
    for key in GRAPH_STATS:
        GRAPH_STATS[key] = 0


def get_prefetch_ring_stats(device=None, *, include_kitchen=True, sync=True):
    """Return Python ring lifecycle counters plus optional live Kitchen `counters()`/`stats()`."""
    with PREFETCH_RING_LOCK:
        active = ACTIVE_PREFETCH_RING
        active_dev = None if active is None else active.device
        owner = ACTIVE_PREFETCH_RING_OWNER
        out = {
            **PREFETCH_RING_STATS,
            "generation": PREFETCH_RING_GENERATION,
            "active": active is not None,
            "active_device": None if active_dev is None else str(active_dev),
            "active_owner": None if owner is None else (owner[0] if isinstance(owner, tuple) else owner),
            "active_stream": None if owner is None else (owner[1] if isinstance(owner, tuple) else 0),
            "active_regions": 0 if active is None else len(active.descriptors),
            "active_bytes": 0 if active is None else active.total_bytes,
            "kitchen_counters": None,
            "kitchen_stats": None,
        }
        query_dev = active_dev if device is None else _normalize_cuda_device(device)
    if include_kitchen and query_dev is not None and _prefetch_ring_is_available(query_dev):
        ring_mod = getattr(ck, "prefetch_ring", None)
        if ring_mod is not None:
            counters_fn = getattr(ring_mod, "counters", None)
            if counters_fn is not None:
                try:
                    out["kitchen_counters"] = counters_fn(query_dev, sync=sync)
                except TypeError:
                    out["kitchen_counters"] = counters_fn()
            stats_fn = getattr(ring_mod, "stats", None)
            if stats_fn is not None:
                try:
                    out["kitchen_stats"] = stats_fn(query_dev, sync=sync)
                except TypeError:
                    out["kitchen_stats"] = stats_fn()
    return out


def reset_prefetch_ring_stats():
    with PREFETCH_RING_LOCK:
        for key in PREFETCH_RING_STATS:
            PREFETCH_RING_STATS[key] = 0


def reset_observability_stats():
    reset_graph_stats()
    reset_prefetch_ring_stats()

def _malloc_graph_break():
    global MALLOC_GRAPH_BREAKS
    MALLOC_GRAPH_BREAKS += 1
    GRAPH_STATS["malloc_breaks"] += 1
    logging.debug("Comfy model compiler graph break")

def malloc_graph_enabled(device):
    return not args.disable_comfy_compiler and comfy.memory_management.aimdo_enabled and comfy.model_management.is_device_cuda(device)

def diffusion_graphs_enabled():
    global DIFFUSION_GRAPHS_WARNED
    if PerformanceFeature.DiffusionGraphs not in args.fast:
        return False
    # Block graphs replay into inputs that are reallocated every step. Only cudaMallocAsync routes
    # those allocations through the allocation graph that keeps their addresses stable.
    try:
        backend = torch.cuda.get_allocator_backend()
    except Exception:
        backend = None
    if backend == "cudaMallocAsync":
        return True
    if not DIFFUSION_GRAPHS_WARNED:
        DIFFUSION_GRAPHS_WARNED = True
        logging.warning("--fast diffusion_graphs requires the cudaMallocAsync allocator (--cuda-malloc), disabling it.")
    return False

class _PauseMallocGraph:
    def __init__(self, sync=False):
        self.sync = sync

    def __enter__(self):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.pause(sync=self.sync)

    def __exit__(self, *args):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.resume(sync=self.sync)

def pause_malloc_graph(sync=False):
    return _PauseMallocGraph(sync)

class _MallocGraphScope:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        malloc_graph_begin(self.device)

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            malloc_graph_end()
        else:
            with PREFETCH_RING_LOCK:
                # Only run destructive allocator/CUDA-graph teardown after native retirement
                # and consumer drain succeed; on failure, preserve/quarantine refs and propagate.
                try:
                    invalidate_prefetch_ring(self.device, retire=True)
                    cleanup_malloc_graph(_retire_ring=False)
                except Exception:
                    graph = MALLOC_GRAPHS.get(threading.get_ident())
                    if graph is not None:
                        graph._comfy_quarantined = True
                    raise

def malloc_graph_scope(device):
    return _MallocGraphScope(device)

def malloc_graph_recording():
    return threading.get_ident() in MALLOC_GRAPHS

def _warmup_blas(device):
    with torch.cuda.device(device):
        torch.cuda.current_blas_handle()
        one = torch.empty((2, 2), device=device)
        torch.addmm(one[0], one, one)

def malloc_graph_begin(device):
    global MALLOC_GRAPH_USED
    if not malloc_graph_enabled(device):
        return
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is not None and getattr(graph, "_comfy_quarantined", False):
        raise RuntimeError("Cannot reuse quarantined malloc_graph after failed teardown; recover cleanup first")
    # Pre-allocate persistent descriptor staging buffers BEFORE starting/resuming malloc_graph
    # so CompiledPrefetchRing never invokes the CUDA allocator inside an active allocation scope.
    _ensure_prefetch_ring_pool(device)
    if graph is None:
        # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
        _warmup_blas(device)
        capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is not None:
            # CUDAGraph.reset() releases workspaces even when its stream is retained.
            with torch.cuda.stream(capture_stream):
                _warmup_blas(device)
        graph = comfy_aimdo.malloc_graph.record(
            comfy.model_management.current_stream(device), args.assert_graph_breaks
        )
        graph._comfy_cuda_graph_modules = weakref.WeakSet()
        graph._comfy_quarantined = False
        MALLOC_GRAPHS[thread_id] = graph
    else:
        graph.push()
    if hasattr(ck, "set_allocation_context"):
        ck.set_allocation_context(pause_malloc_graph())
    graph._comfy_active = True
    MALLOC_GRAPH_USED = True

def malloc_graph_end():
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is not None and graph._comfy_active:
        if graph.pop():
            _malloc_graph_break()
        graph._comfy_active = False

def cleanup_malloc_graph(_retire_ring=True):
    global MALLOC_GRAPH_ROGUES

    tid = threading.get_ident()
    with PREFETCH_RING_LOCK:
        graph = MALLOC_GRAPHS.get(tid)
        if graph is None:
            return
        try:
            if _retire_ring:
                # Retire active ring AND drain all replay streams before allocator teardown.
                invalidate_prefetch_ring(retire=True)
            if graph._comfy_active:
                graph.abort()
                graph._comfy_active = False
            else:
                comfy.model_management.synchronize()
            for module in list(graph._comfy_cuda_graph_modules):
                _drop_graph(module)
        except Exception:
            # Quarantine failed recorder in MALLOC_GRAPHS so it is neither lost nor reused
            # until a subsequent recovery cleanup succeeds.
            graph._comfy_quarantined = True
            raise
        MALLOC_GRAPHS.pop(tid, None)
        MALLOC_GRAPH_ROGUES += graph.rogue_count
        GRAPH_STATS["malloc_rogues"] += graph.rogue_count
        del graph

def pin_modules(comfy_modules, device, dtype=None):
    registerable_size = 0
    for s in comfy_modules:
        registerable_size += comfy.memory_management.vram_aligned_size([s.weight, s.bias])
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                registerable_size += lowvram_fn.memory_required()

    offload_stream, fully_faulted = comfy.ops.cast_modules_with_vbar(comfy_modules, None, device, None, True, return_faulted=True)
    if not (comfy_modules and comfy_modules[0]._pin_state["fast_disk"]):
        comfy.model_management.ensure_pin_registerable(registerable_size)
    comfy.model_management.sync_stream(device, offload_stream)
    if fully_faulted and dtype is not None:
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    # A miss whose modules all have VBAR slots and no runtime weight functions is resolved
    # here rather than in the forward, so the block is combined and relaid out on its first
    # residency and the eager warm pass runs the kernels the graph captures on the next hit.
    elif dtype is not None and all(s._prefetch["signature"] is not None and not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias")):
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    else:
        return offload_stream, fully_faulted
    relayout = []
    needs_relayout = any(not s._v_relayout for s in comfy_modules)
    with (prefetch_ring_mutation_scope(device, retire=True) if needs_relayout else contextlib.nullcontext()):
        for s in comfy_modules:
            if s._v_relayout:
                continue
            s._v_relayout = True
            group = s._combined_linear
            if group is not None and s is group.linears[0]:
                group.prepare(device)
                relayout.append(group)
            relayout.append(s)
        for s in relayout:
            if isinstance(s, (comfy.ops.MixedPrecisionOp, comfy.ops.CombinedLinear)) and isinstance(s._v_weight, QuantizedTensor) and not s._full_precision_mm:
                if isinstance(s, comfy.ops.CombinedLinear):
                    invalidate_group_graphs(s)
                    s._layout_generation += 1
                else:
                    s._layout_generation = getattr(s, "_layout_generation", 0) + 1
                    group = getattr(s, "_combined_linear", None)
                    if group is not None:
                        invalidate_group_graphs(group)
                        group._layout_generation += 1
                storage = comfy_aimdo.torch.aimdo_to_tensor(s._v, device)
                if s.comfy_gemv_optimized:
                    s._v_weight = s._v_weight.optimize_for_gemv(storage)
                else:
                    s._v_weight = s._v_weight.optimize_for_gemm(storage)
    return offload_stream, fully_faulted

def cleanup_prefetched_modules(module, comfy_modules):
    # Always drop the _prefetch marker, even if unpinning fails: a stale marker makes cast_bias_weight
    # skip the fresh cast and read the old transfer state. Clean up every module, then raise the first error.
    first_error = None
    for s in comfy_modules:
        try:
            comfy.model_management.cleanup_cast_module(s)
        except Exception as e:
            if first_error is None:
                first_error = e
    for block in getattr(module, "_v_blocks_faulted", ()):
        try:
            comfy_aimdo.model_vbar.vbar_unpin(block)
        except Exception as e:
            if first_error is None:
                first_error = e
    if hasattr(module, "_v_blocks_faulted"):
        del module._v_blocks_faulted
    if first_error is not None:
        raise first_error

def fault_graph_blocks(module, blocks):
    signatures = []
    pinned = []
    with PREFETCH_RING_LOCK:
        # Serialize vbar_fault() (which may invoke vbars_free()) with PREFETCH_RING_LOCK and
        # retire any tracked standalone one-shot issuers beforehand (skipping native retire if
        # already inside CUDA graph capture).
        if ACTIVE_ONESHOT_DEVICES:
            for odev in list(ACTIVE_ONESHOT_DEVICES):
                if not _is_target_device_capturing(odev):
                    _retire_oneshot_devices_locked(device=odev, retire=True)
        try:
            for block in blocks:
                signature = comfy_aimdo.model_vbar.vbar_fault(block)
                if signature is None:
                    return None
                pinned.append(block)
                signatures.append(signature)
            module._v_blocks_faulted = pinned
            pinned = []
            return signatures
        finally:
            for block in pinned:
                comfy_aimdo.model_vbar.vbar_unpin(block)

def _drop_graph(module):
    graph = getattr(module, "_comfy_graph", None)
    if graph is None:
        return
    # reset() through the bound method surfaces the allocator's benign
    # "uncaptured free of a captured allocation" as catchable Python warnings;
    # a plain del frees from the C++ dealloc path and spams stderr instead
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph["graph"].reset()
    GRAPH_STATS["resets"] += 1
    del module._comfy_graph

def cleanup_prefetch_queues():
    global PREFETCH_QUEUES
    global MALLOC_GRAPH_BREAKS
    global MALLOC_GRAPH_ROGUES
    global MALLOC_GRAPH_USED

    tid = threading.get_ident()
    first_error = None
    with PREFETCH_RING_LOCK:
        # Prerequisites for destructive cleanup: retire active ring, drain all graph replay
        # streams, and synchronize ring devices. If ANY prerequisite fails, preserve queues,
        # pins, ring attrs, VBAR casts, and recorder in quarantine and propagate immediately.
        try:
            invalidate_prefetch_ring(retire=True)
            ring_modules = list(PREFETCH_RING_MODULES)
            if ring_modules:
                comfy.model_management.synchronize()
        except Exception:
            graph = MALLOC_GRAPHS.get(tid)
            if graph is not None:
                graph._comfy_quarantined = True
            raise

        try:
            cleanup_malloc_graph()
        except Exception as e:
            # If a live recorder failed teardown (quarantined in MALLOC_GRAPHS) or ring modules
            # exist, quarantine all pins/queues/casts/attrs instead of freeing live storage.
            if tid in MALLOC_GRAPHS or ring_modules:
                raise
            first_error = e

        queues = PREFETCH_QUEUES
        # Reset before walking once GPU retirement/sync/allocator prerequisites succeeded.
        PREFETCH_QUEUES = []
        PREFETCH_RING_MODULES.clear()

    for queue in queues:
        # Only the head can have been pinned, as (offload_stream, (module, comfy_modules)). Later
        # entries, and a head that was not reached yet, still hold the raw module or module group.
        head = queue[0] if queue else None
        if not isinstance(head, tuple) or len(head) != 2 or not isinstance(head[1], tuple):
            continue
        prefetched_module, comfy_modules = head[1]
        try:
            cleanup_prefetched_modules(prefetched_module, comfy_modules)
        except Exception as e:
            # Keep unpinning the other queues; report the first failure once they are done.
            if first_error is None:
                first_error = e
    for module in ring_modules:
        module.__dict__.pop("_prefetch_ring", None)
        module.__dict__.pop("_prefetch_ring_seen", None)
    try:
        comfy.model_management.cleanup_vbar_casts()
    except Exception as e:
        if first_error is None:
            first_error = e
    GRAPH_WARMED_MODULES.clear()
    if MALLOC_GRAPH_USED:
        logging.info("Comfy model compiler graph breaks: %d, rogues: %d", MALLOC_GRAPH_BREAKS, MALLOC_GRAPH_ROGUES)
    MALLOC_GRAPH_BREAKS = 0
    MALLOC_GRAPH_ROGUES = 0
    MALLOC_GRAPH_USED = False
    if first_error is not None:
        raise first_error

def prefetch_queue_pop(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None, malloc_close_scope=False):
    malloc_graph = MALLOC_GRAPHS.get(threading.get_ident())
    if malloc_graph is not None and not malloc_graph._comfy_active:
        malloc_graph = None
    enable_graph = enable_graph and malloc_graph is not None and not args.disable_cuda_graphs and comfy.model_management.is_device_cuda(device) and getattr(module, "_v_block", None) is not None
    if queue is None:
        if malloc_graph is not None and malloc_scope is not None:
            if malloc_close_scope and module is not None and malloc_graph.iterate(None):
                _malloc_graph_break()
            if malloc_graph.iterate(malloc_scope if module is not None else None):
                _malloc_graph_break()
        if core is not None:
            core()
        return

    capture_stream = None
    if enable_graph:
        capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is None:
            capture_stream = torch.cuda.Stream(device=device)
            # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
            malloc_graph.pause()
            with torch.cuda.stream(capture_stream):
                _warmup_blas(device)
            malloc_graph.resume()
            GRAPH_CAPTURE_STREAMS[device] = capture_stream

    prefetch = queue[1]
    prefetch_modules = prefetch if isinstance(prefetch, (list, tuple)) else (prefetch,)
    blocks = [root._v_block for root in prefetch_modules if getattr(root, "_v_block", None) is not None] if enable_graph else []
    signatures = None
    graph_hit = False
    graph = getattr(module, "_comfy_graph", None) if enable_graph else None
    if graph is not None:
        signatures = fault_graph_blocks(module, blocks)
        if signatures is not None:
            graph_hit = all(comfy_aimdo.model_vbar.vbar_signature_compare(a, b) for a, b in zip(signatures, graph["signatures"]))
            layout_refs = graph.get("layout_refs")
            if graph_hit and layout_refs:
                graph_hit = _layout_refs_valid(layout_refs)

    if malloc_graph is not None and malloc_scope is not None:
        if malloc_close_scope and module is not None and not graph_hit and malloc_graph.iterate(None):
            _malloc_graph_break()
        if malloc_graph.iterate(malloc_scope if module is not None and not graph_hit else None):
            _malloc_graph_break()

    consumed = queue.pop(0)
    if consumed is not None:
        offload_stream, prefetch_state = consumed
        if offload_stream is not None:
            offload_stream.wait_stream(comfy.model_management.current_stream(device))
        prefetched_module, comfy_modules = prefetch_state
        if comfy_modules is not None:
            cleanup_prefetched_modules(prefetched_module, comfy_modules)

    if graph_hit:
        with PREFETCH_RING_LOCK:
            # Re-validate under PREFETCH_RING_LOCK so a concurrent eviction/repack mutation
            # cannot drop or repack weights between graph_hit check and graph.replay().
            still_valid = getattr(module, "_comfy_graph", None) is graph
            layout_refs = graph.get("layout_refs") if still_valid else None
            if still_valid and layout_refs:
                still_valid = _layout_refs_valid(layout_refs)
            if still_valid:
                queue[0] = (None, (module, []))
                GRAPH_STATS["graph_hits"] += 1
                GRAPH_STATS["replays"] += 1
                _record_graph_replay_stream(device)
                graph["graph"].replay()
                return
        graph_hit = False
    if enable_graph and module is not None:
        if graph is not None:
            GRAPH_STATS["misses"] += 1
        # outside replay the layer's weights may land at new addresses, and a capture's device
        # sync would deadlock against a polling ring issuer; retire the side stream before faulting
        invalidate_prefetch_ring(device, retire=True)

    fully_faulted = False
    if prefetch is not None:
        comfy_modules = []
        for root in prefetch_modules:
            for s in root.modules():
                if hasattr(s, "_v") and not getattr(s, "_comfy_host_only", False):
                    comfy_modules.append(s)

        # Keep partially pinned groups reachable if pinning raises.
        queue[0] = (None, (module, comfy_modules))
        offload_stream, fully_faulted = pin_modules(comfy_modules, device, dtype)
        queue[0] = (offload_stream, (module, comfy_modules))

    if core is not None:
        if enable_graph and fully_faulted and module in GRAPH_WARMED_MODULES:
            if signatures is None:
                signatures = fault_graph_blocks(module, blocks)
            if signatures is not None:
                _drop_graph(module)
                malloc_graph.pause()
                if graph is not None:
                    with torch.cuda.stream(capture_stream):
                        _warmup_blas(device)
                graph = torch.cuda.CUDAGraph()
                if generator is not None:
                    graph.register_generator_state(generator)
                malloc_graph.resume()
                # Snapshot mutation generation and layout/residency state BEFORE capture starts
                # and hold graph_capture_scope(device) across capture so no concurrent thread can
                # launch a ring or one-shot issuer between pre-capture retirement and capture end.
                with graph_capture_scope(device):
                    with PREFETCH_RING_LOCK:
                        pre_capture_mut_gen = GRAPH_MUTATION_GENERATION
                        pre_capture_layout_refs = _collect_layout_refs(prefetch_modules)
                    # Capture-time VBAR eviction is safe after prior work completes.
                    comfy.model_management.synchronize()
                    capture_stream.wait_stream(comfy.model_management.current_stream(device))
                    malloc_graph.pause(sync=True)
                    with malloc_graph.use_stream(capture_stream):
                        with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                            malloc_graph.resume()
                            core()
                            malloc_graph.pause()
                    malloc_graph.resume(sync=True)
                    comfy.model_management.current_stream(device).wait_stream(capture_stream)
                stale_capture = False
                with PREFETCH_RING_LOCK:
                    if (GRAPH_MUTATION_GENERATION != pre_capture_mut_gen
                            or not _layout_refs_valid(pre_capture_layout_refs)):
                        stale_capture = True
                    else:
                        layout_refs = _collect_layout_refs(prefetch_modules, owner=module)
                        GRAPH_STATS["captures"] += 1
                        GRAPH_STATS["replays"] += 1
                        _record_graph_replay_stream(device)
                        graph.replay()
                        module._comfy_graph = {
                            "graph": graph,
                            "signatures": signatures,
                            "layout_refs": layout_refs,
                        }
                        malloc_graph._comfy_cuda_graph_modules.add(module)
                        return
                if stale_capture:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        graph.reset()
                    GRAPH_STATS["resets"] += 1
                    GRAPH_STATS["misses"] += 1
                    # Serialize stale-prefetch cleanup, fresh re-pinning, and
                    # eager fallback submission under PREFETCH_RING_LOCK so a concurrent set_dirty()
                    # cannot race between re-pin and core(), and record the fallback stream so any
                    # subsequent mutation drains it.
                    with PREFETCH_RING_LOCK:
                        if prefetch is not None:
                            offload_stream, (_, stale_mods) = queue[0]
                            if offload_stream is not None:
                                offload_stream.wait_stream(comfy.model_management.current_stream(device))
                            cleanup_prefetched_modules(module, stale_mods)
                            queue[0] = (None, (module, comfy_modules))
                            offload_stream, _ = pin_modules(comfy_modules, device, dtype)
                            queue[0] = (offload_stream, (module, comfy_modules))
                        if capture_stream is None:
                            _record_graph_replay_stream(device)
                            core()
                        else:
                            # Record capture_stream BEFORE executing core() and join in finally
                            # so an exception after GPU submission never leaves capture_stream untracked.
                            _record_graph_replay_stream(device, stream=capture_stream)
                            capture_stream.wait_stream(comfy.model_management.current_stream(device))
                            try:
                                with torch.cuda.stream(capture_stream), malloc_graph.use_stream(capture_stream):
                                    core()
                            finally:
                                comfy.model_management.current_stream(device).wait_stream(capture_stream)
                            _record_graph_replay_stream(device)
                            GRAPH_WARMED_MODULES.add(module)
                            GRAPH_STATS["warmups"] += 1
                        return
        if capture_stream is None:
            core()
        else:
            capture_stream.wait_stream(comfy.model_management.current_stream(device))
            with torch.cuda.stream(capture_stream), malloc_graph.use_stream(capture_stream):
                core()
            comfy.model_management.current_stream(device).wait_stream(capture_stream)
            GRAPH_WARMED_MODULES.add(module)
            GRAPH_STATS["warmups"] += 1

def make_prefetch_queue(queue, device, transformer_options):
    if (not transformer_options.get("prefetch_dynamic_vbars", False)
        or comfy.model_management.NUM_STREAMS == 0
        or comfy.model_management.is_device_cpu(device)
        or not comfy.model_management.device_supports_non_blocking(device)):
        return None

    queue = [None] + queue + [None]
    PREFETCH_QUEUES.append(queue)
    return queue
