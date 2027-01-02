import contextlib
import importlib.util
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_prefetch as prefetch
from comfy.text_encoders.llama import get_graph_owner


def test_dummy_owners_share_one_allocation_recorder(monkeypatch):
    created, released = [], []

    class AllocationGraph:
        rogue_count = 0

        def __init__(self):
            self.pushes = 0
            created.append(self)

        def push(self):
            self.pushes += 1

        def pop(self):
            return False

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy_aimdo.malloc_graph, "record", lambda *args: AllocationGraph())
    module = torch.nn.Module()
    owners = {key: {} for key in (8, 16)}
    for key in (8, 16, 8, 16):
        with prefetch.malloc_graph_scope(torch.device("cuda")):
            graph = prefetch.MALLOC_GRAPHS[threading.get_ident()]
            owner = get_graph_owner(module, owners[key])
            if not hasattr(owner, "_comfy_graph"):
                owner._comfy_graph = {
                    "graph": SimpleNamespace(reset=lambda key=key: released.append(key))}
                graph._comfy_cuda_graph_modules.add(owner)
    assert len(created) == 1
    assert created[0].pushes == 3
    prefetch.cleanup_malloc_graph()
    assert sorted(released) == [8, 16]
    assert all(not hasattr(owners[key][module], "_comfy_graph") for key in owners)
    assert prefetch.MALLOC_GRAPHS == {}


def test_dummy_owner_tracks_real_allocation_without_registering_weights():
    module = torch.nn.Linear(2, 2)
    owners = {}
    owner = get_graph_owner(module, owners)
    assert owner._v_block is None
    module._v_block = object()
    assert get_graph_owner(module, owners) is owner
    assert owner._v_block is module._v_block
    module._v_block = object()
    assert get_graph_owner(module, owners)._v_block is module._v_block
    assert list(owner.parameters()) == []
    assert list(owner.children()) == []
    assert get_graph_owner(module, None) is module
    assert get_graph_owner(module, {}) is not owner


@pytest.mark.parametrize("active", [False, True])
def test_dummy_owners_warm_replay_invalidate_and_cleanup_independently(monkeypatch, active):
    device = torch.device("cuda")
    module = torch.nn.Module()
    module._v_block = "weights"
    owners = {key: get_graph_owner(module, {}) for key in (8, 16)}
    captured, executed, released = [], [], []
    residency = ["original"]
    stream = SimpleNamespace(wait_stream=lambda other: None)
    allocation = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0, abort=lambda: None,
        iterate=lambda scope: False, pause=lambda **kwargs: None, resume=lambda **kwargs: None,
        use_stream=lambda stream: contextlib.nullcontext())

    def capture():
        graph = SimpleNamespace(replays=0, resets=0)

        def replay():
            graph.replays += 1

        def reset():
            graph.resets += 1

        graph.replay, graph.reset = replay, reset
        captured.append(graph)
        return graph

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "GRAPH_WARMED_MODULES", weakref.WeakSet())
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {device: stream})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: stream)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "pin_modules", lambda *args: (None, True))
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "CUDAGraph", capture)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda block: residency[0])
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", released.append)

    def run(key):
        queue = [None, module, None]
        prefetch.prefetch_queue_pop(queue, device, owners[key], core=lambda: executed.append(key),
                                   enable_graph=True, malloc_scope="block")
        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")
        assert not hasattr(owners[key], "_v_block_faulted")

    for key in (8, 16):
        run(key)
        assert len(captured) == 0
    assert set(prefetch.GRAPH_WARMED_MODULES) == set(owners.values())
    for key in (8, 16, 8, 16):
        run(key)
    assert executed == [8, 16, 8, 16]
    assert [graph.replays for graph in captured] == [2, 2]

    residency[0] = "changed"
    run(16)
    assert [graph.resets for graph in captured] == [0, 1, 0]
    assert owners[8]._comfy_graph["graph"] is captured[0]
    assert owners[16]._comfy_graph["graph"] is captured[2]
    run(8)
    assert [graph.resets for graph in captured] == [1, 1, 0, 0]
    assert released == ["weights"] * 6
    allocation._comfy_active = active
    prefetch.cleanup_prefetch_queues()
    assert [graph.resets for graph in captured] == [1, 1, 1, 1]
    assert all(not hasattr(owner, "_comfy_graph") for owner in owners.values())
    assert not prefetch.GRAPH_WARMED_MODULES
    assert not prefetch.MALLOC_GRAPHS


def test_graph_stats_track_warmups_captures_replays_misses_and_resets(monkeypatch):
    device = torch.device("cuda")
    module = torch.nn.Module()
    module._v_block = "weights"
    residency = ["sig0"]
    stream = SimpleNamespace(wait_stream=lambda other: None)
    allocation = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0, abort=lambda: None,
        iterate=lambda scope: False, pause=lambda **kwargs: None, resume=lambda **kwargs: None,
        use_stream=lambda stream: contextlib.nullcontext(),
    )

    def make_graph():
        return SimpleNamespace(replay=lambda: None, reset=lambda: None)

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "GRAPH_WARMED_MODULES", weakref.WeakSet())
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {device: stream})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: stream)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "pin_modules", lambda *args: (None, True))
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "CUDAGraph", make_graph)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda block: residency[0])
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda block: None)

    prefetch.reset_observability_stats()

    def step():
        queue = [None, module, None]
        prefetch.prefetch_queue_pop(queue, device, module, core=lambda: None, enable_graph=True, malloc_scope="block")
        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")

    step()  # warmup
    step()  # capture + initial replay
    step()  # graph hit replay
    residency[0] = "sig1"
    step()  # miss -> reset old graph + recapture + initial replay
    prefetch.cleanup_prefetch_queues()  # cleanup resets surviving graph, stats persist for caller

    stats = prefetch.get_graph_stats()
    assert stats["warmups"] == 1
    assert stats["captures"] == 2
    assert stats["graph_hits"] == 1
    assert stats["replays"] == 3
    assert stats["misses"] == 1
    assert stats["resets"] == 2


def test_prefetch_ring_empty_and_zero_region_guards(monkeypatch):
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)

    # Zero-size tensors and unaligned tensors are filtered out.
    zero_t = torch.empty((0, 16), dtype=torch.float32)
    tiny_t = torch.zeros((1,), dtype=torch.float32)  # 4 bytes, not 16-byte aligned size

    class EmptyLayer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [zero_t, tiny_t, None]

    regions, kv_rows, credits = prefetch._prefetch_ring_regions([EmptyLayer()], [None], 1)
    assert regions == [] and kv_rows == [] and credits == 0

    # CompiledPrefetchRing rejects empty or all-zero regions directly.
    with pytest.raises(ValueError, match="non-empty"):
        prefetch.CompiledPrefetchRing(torch.device("cpu"), (0, 1, torch.device("cpu")), [], [], 0)
    with pytest.raises(ValueError, match="non-empty"):
        prefetch.CompiledPrefetchRing(torch.device("cpu"), (0, 1, torch.device("cpu")), [(64, 0, 1)], [], 0)

    # prefetch_ring_begin short-circuits empty regions and never calls configure/start.
    calls = []
    allocation = SimpleNamespace(_comfy_active=True)
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda device=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda *a, **kw: calls.append(("configure", a)), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda *a, **kw: calls.append(("start", a)), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda dev, sync=False: calls.append(("disable", dev, sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda dev, sync=True: calls.append(("retire", dev, sync)), raising=False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda dev: (60 << 20, 16 << 20))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    prefetch.reset_prefetch_ring_stats()

    layers = torch.nn.ModuleList([EmptyLayer()])
    prefetch.prefetch_ring_begin(layers, torch.device("cpu"), 1, [None])
    prefetch.prefetch_ring_begin(layers, torch.device("cpu"), 1, [None])
    assert not any(c[0] in ("configure", "start") for c in calls)
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert prefetch.get_prefetch_ring_stats(include_kitchen=False)["empty_skips"] == 2


def test_prefetch_ring_serialized_ownership_and_device_consistency(monkeypatch):
    events = []
    allocation = SimpleNamespace(_comfy_active=True, pause=lambda **kw: None, resume=lambda **kw: None)
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda device=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda desc, count, *a: events.append(("configure", count)), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda dev: events.append(("start", str(dev))), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda dev, sync=False: events.append(("disable", str(dev), sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda dev, sync=True: events.append(("retire", str(dev), sync)), raising=False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda dev: (60 << 20, 16 << 20))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "PREFETCH_RING_MODULES", weakref.WeakSet())
    prefetch.reset_prefetch_ring_stats()

    # Build a fake CUDA-device ring without touching real CUDA by overriding tensor creation device in CompiledPrefetchRing.
    class FakeRing:
        def __init__(self, device, key, regions, kv_rows, credits, kv_groups=None):
            self.device = prefetch._normalize_cuda_device(device)
            self.key = key
            self.descriptors = torch.tensor(regions, dtype=torch.int64)
            self.total_bytes = sum(s for _, s, _ in regions)
            self.kv_rows = None
            self.kv_groups = []

        def configure(self):
            events.append(("configure", str(self.device), len(self.descriptors)))
            prefetch.PREFETCH_RING_STATS["configures"] += 1
            return True

    monkeypatch.setattr(prefetch, "CompiledPrefetchRing", FakeRing)
    monkeypatch.setattr(prefetch, "_prefetch_ring_plan", lambda layers, caches, seq_len, device=None: ([(4096, 1024, 1)], [], [], 0))
    monkeypatch.setattr(
        prefetch, "_PREFETCH_RING_POOLS",
        {torch.device("cuda", 0): {"capacity": 8}, torch.device("cuda", 1): {"capacity": 8}},
    )

    weight = torch.zeros(16, 16)

    class SimpleLayer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [weight]

    layers_a = torch.nn.ModuleList([SimpleLayer()])
    layers_b = torch.nn.ModuleList([SimpleLayer()])
    main_tid = threading.get_ident()
    prefetch.MALLOC_GRAPHS[main_tid] = allocation

    queried_devices = []
    fake_stream_a = SimpleNamespace(cuda_stream=101, synchronize=lambda: events.append(("drain_stream", 101)))
    fake_stream_b = SimpleNamespace(cuda_stream=202, synchronize=lambda: events.append(("drain_stream", 202)))

    def fake_current_stream(dev=None):
        queried_devices.append(dev)
        return fake_stream_a if threading.get_ident() == main_tid else fake_stream_b

    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", fake_current_stream)

    # Two steps on cuda:0 build and activate ring A.
    prefetch.prefetch_ring_begin(layers_a, torch.device("cuda", 0), 1, [None])
    prefetch.prefetch_ring_begin(layers_a, torch.device("cuda", 0), 1, [None])
    ring_a = prefetch.ACTIVE_PREFETCH_RING
    assert ring_a is not None and ring_a.device == torch.device("cuda", 0)
    assert prefetch.ACTIVE_PREFETCH_RING_OWNER == (main_tid, 101)
    assert queried_devices[-1] == torch.device("cuda", 0)

    # Calling layers_a with cuda:1 does NOT reuse cuda:0 ring (device is part of key).
    prefetch.prefetch_ring_begin(layers_a, torch.device("cuda", 1), 1, [None])
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert ("disable", "cuda:0", True) in events
    assert ("drain_stream", 101) in events

    # Re-activate ring A on cuda:0, then hand off same ring to a worker thread: previous owner retired
    # and previous owner's consumer stream synchronized before handoff.
    events.clear()
    prefetch.prefetch_ring_begin(layers_a, torch.device("cuda", 0), 1, [None])
    prefetch.prefetch_ring_begin(layers_a, torch.device("cuda", 0), 1, [None])
    assert prefetch.ACTIVE_PREFETCH_RING is not None and prefetch.ACTIVE_PREFETCH_RING_OWNER == (main_tid, 101)

    events.clear()
    worker_tid = []

    def worker():
        tid = threading.get_ident()
        worker_tid.append(tid)
        prefetch.MALLOC_GRAPHS[tid] = allocation
        try:
            prefetch.prefetch_ring_begin(layers_a, torch.device("cuda", 0), 1, [None])
        finally:
            prefetch.MALLOC_GRAPHS.pop(tid, None)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert prefetch.ACTIVE_PREFETCH_RING_OWNER == (worker_tid[0], 202)
    assert events == [("retire", "cuda:0", True), ("drain_stream", 101), ("start", "cuda:0")]

    # Switching from ring A (cuda:0) to ring B (cuda:1) retires cuda:0 and drains stream 202 BEFORE configuring cuda:1.
    events.clear()
    prefetch.prefetch_ring_begin(layers_b, torch.device("cuda", 1), 1, [None])
    prefetch.prefetch_ring_begin(layers_b, torch.device("cuda", 1), 1, [None])
    disable_idx = events.index(("disable", "cuda:0", True))
    drain_idx = events.index(("drain_stream", 202))
    config_idx = events.index(("configure", "cuda:1", 1))
    assert disable_idx < drain_idx < config_idx
    assert prefetch.ACTIVE_PREFETCH_RING.device == torch.device("cuda", 1)
    assert queried_devices[-1] == torch.device("cuda", 1)

    prefetch._stop_prefetch_ring(retire=True)


def test_prefetch_ring_invalidation_drain_on_eviction_and_repacking(monkeypatch):
    events = []
    device = torch.device("cuda", 0)

    def make_active():
        ring = SimpleNamespace(device=device, descriptors=torch.zeros((1, 3), dtype=torch.int64), total_bytes=256)
        prefetch.ACTIVE_PREFETCH_RING = ring
        prefetch.ACTIVE_PREFETCH_RING_OWNER = threading.get_ident()
        return ring

    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda dev, sync=False: events.append(("disable", str(dev), sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda dev, sync=True: events.append(("retire", str(dev), sync)), raising=False)

    # 1. DynamicVRAM eviction (ModelPatcherDynamic.partially_unload) retires ring BEFORE vbar.free_memory().
    import comfy.model_patcher as mp_mod

    make_active()
    gen_before = prefetch.PREFETCH_RING_GENERATION
    events.clear()
    fake_vbar = SimpleNamespace(free_memory=lambda n: events.append(("vbar_free", n)) or n)
    patcher = object.__new__(mp_mod.ModelPatcherDynamic)
    patcher.load_device = device
    patcher.model = SimpleNamespace(__class__=SimpleNamespace(__name__="FakeModel"))
    patcher._vbar_get = lambda create=False: fake_vbar
    patcher.restore_loaded_backups = lambda: 0
    assert patcher.partially_unload(None, 4096) == 4096
    assert events == [("disable", "cuda:0", True), ("vbar_free", 4096)]
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1

    # 2. CombinedLinear.prepare() retires ring BEFORE cat_gathered overwrites VBAR storage.
    import comfy.ops as ops_mod
    from comfy.quant_ops import QuantizedTensor

    make_active()
    gen_before = prefetch.PREFETCH_RING_GENERATION
    events.clear()
    q = QuantizedTensor.from_float(torch.randn(32, 256), "AsymW4A8Int8Layout")
    m1 = ops_mod.MixedPrecisionOp()
    m2 = ops_mod.MixedPrecisionOp()
    for i, m in enumerate((m1, m2)):
        m.quant_format = "asym_w4a8_int8"
        m._full_precision_mm = False
        m.comfy_force_forward = False
        m.bias = None
        m._v = ("vbar", i * 1024, 1024)
        m._v_weight = q
    group = ops_mod.CombinedLinear((m1, m2))
    monkeypatch.setattr(ops_mod.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, dev: torch.empty(1))
    monkeypatch.setattr(ops_mod.comfy.memory_management, "cat_gathered", lambda ws, dst: events.append(("cat_gathered",)) or q)
    group.prepare(device)
    assert events == [("disable", "cuda:0", True), ("cat_gathered",)]
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1

    # 3. pin_modules() retires ring BEFORE destructive relayout (group.prepare / optimize_for_gemv).
    make_active()
    gen_before = prefetch.PREFETCH_RING_GENERATION
    events.clear()

    s = ops_mod.MixedPrecisionOp()
    s.weight = torch.zeros(4, 4)
    s.bias = None
    s._v = "slot"
    s._v_relayout = False
    s._combined_linear = None
    s._full_precision_mm = False
    s.comfy_gemv_optimized = True
    s._pin_state = {"fast_disk": True}
    s._v_weight = QuantizedTensor.from_float(torch.randn(32, 256), "AsymW4A8Int8Layout")
    monkeypatch.setattr(QuantizedTensor, "optimize_for_gemv", lambda self, storage: events.append(("optimize_for_gemv",)) or self)
    monkeypatch.setattr(prefetch.comfy.ops, "cast_modules_with_vbar", lambda *a, **kw: (None, True))
    monkeypatch.setattr(prefetch.comfy.ops, "resolve_cast_module_with_vbar", lambda *a, **kw: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "sync_stream", lambda *a, **kw: None)
    monkeypatch.setattr(prefetch.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, dev: torch.empty(1))
    prefetch.pin_modules([s], device, torch.bfloat16)
    assert events == [("disable", "cuda:0", True), ("optimize_for_gemv",)]
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1


def test_prefetch_ring_observability_and_heterogeneous_kv_refresh(monkeypatch):
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(
        CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1,
        counters=lambda dev=None, sync=True: (4096, 4096, 0),
        stats=lambda dev=None, sync=True: {"total": 4096, "consumed": 4096, "stalled": 0, "generation": 3, "launches": 2, "enabled": 1, "count": 4},
    ), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: True, raising=False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda dev: (60 << 20, 16 << 20))

    class FakeKVCache:
        prefetch_credit = "kv"

        def __init__(self, ptr, size):
            self.ptr = ptr
            self.size = size

        def prefetch_regions(self, seq_len):
            return [(self.ptr, self.size), (self.ptr + 1024, self.size)]

    c_global = FakeKVCache(4096, 512)
    c_swa = FakeKVCache(8192, 256)

    class Layer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    regions, kv_rows, kv_groups, credits = prefetch._prefetch_ring_plan([Layer(), Layer()], [c_global, c_swa], 1)
    assert kv_rows == [0, 1, 2, 3] and len(kv_groups) == 2 and credits == 1
    ring = prefetch.CompiledPrefetchRing(torch.device("cpu"), (0, 1, torch.device("cpu")), regions, kv_rows, credits, kv_groups=kv_groups)
    # Heterogeneous refresh: Global grows to 1024 while SWA stays capped at 256.
    assert ring.refresh([[1024, 1024], [256, 256]]) is True
    assert ring.descriptors[:, 1].tolist() == [1024, 1024, 256, 256]
    assert ring.total_bytes == 2560
    # Zero total bytes rejected safely.
    assert ring.refresh([[0, 0], [0, 0]]) is False

    # Observability returns live Kitchen counters/stats when available.
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", ring)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", threading.get_ident())
    obs = prefetch.get_prefetch_ring_stats(device=torch.device("cpu"), include_kitchen=True, sync=False)
    assert obs["active"] is True
    assert obs["active_regions"] == 4
    assert obs["active_bytes"] == 2560
    assert obs["kitchen_counters"] == (4096, 4096, 0)
    assert obs["kitchen_stats"]["launches"] == 2

    # Clean None when Kitchen ring is unavailable.
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: False, raising=False)
    obs_off = prefetch.get_prefetch_ring_stats(device=torch.device("cpu"), include_kitchen=True, sync=False)
    assert obs_off["kitchen_counters"] is None and obs_off["kitchen_stats"] is None
    prefetch.ACTIVE_PREFETCH_RING = None
    prefetch.ACTIVE_PREFETCH_RING_OWNER = None


def test_suffix_draft_module_removed():
    assert importlib.util.find_spec("comfy.text_encoders.suffix_draft") is None


def test_prefetch_ring_double_buffered_descriptor_refresh_and_configure(monkeypatch):
    """refresh() writes to an inactive descriptor buffer and publishes via configure() before start()."""
    events = []
    allocation = SimpleNamespace(_comfy_active=True, pause=lambda **kw: None, resume=lambda **kw: None)
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda desc, count, *a: events.append(("configure", desc.data_ptr(), desc[:, 1].tolist())), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda dev: events.append(("start", str(dev))), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda dev, sync=False: events.append(("disable", str(dev), sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda dev, sync=True: events.append(("retire", str(dev), sync)), raising=False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda dev: (60 << 20, 16 << 20))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "PREFETCH_RING_MODULES", weakref.WeakSet())

    class GrowingKV:
        prefetch_credit = "kv"

        def __init__(self):
            self.size = 256

        def prefetch_regions(self, seq_len):
            return [(4096, self.size), (8192, self.size)]

    class Layer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    kv = GrowingKV()
    layers = torch.nn.ModuleList([Layer()])

    # Step 1: mark seen; Step 2: build (size=512) -> already staged in buf0, configures buf0 directly, then starts.
    step = prefetch.PREFETCH_RING_KV_REFRESH_STEP
    prefetch.prefetch_ring_begin(layers, torch.device("cpu"), 1, [kv])
    kv.size = 512
    prefetch.prefetch_ring_begin(layers, torch.device("cpu"), 1, [kv])
    ring = prefetch.ACTIVE_PREFETCH_RING
    assert len(ring.descriptors_bufs) == 2
    ptr0 = ring.descriptors_bufs[0].data_ptr()
    ptr1 = ring.descriptors_bufs[1].data_ptr()
    assert ptr0 != ptr1
    assert ring.descriptors_bufs[0][:, 1].tolist() == [512, 512]
    assert events[-2:] == [("configure", ptr0, [512, 512]), ("start", "cpu")]

    # Step 3: grow by >= PREFETCH_RING_KV_REFRESH_STEP -> writes to inactive buf1 (leaving live buf0=512 untouched!), configures buf1, then starts.
    events.clear()
    kv.size = 512 + step
    prefetch.prefetch_ring_begin(layers, torch.device("cpu"), 1, [kv])
    assert ring.descriptors_bufs[0][:, 1].tolist() == [512, 512]
    assert ring.descriptors_bufs[1][:, 1].tolist() == [512 + step, 512 + step]
    assert events == [("retire", "cpu", False), ("configure", ptr1, [512 + step, 512 + step]), ("start", "cpu")]

    # Step 4: grow by >= PREFETCH_RING_KV_REFRESH_STEP -> writes to inactive buf0 (leaving live buf1 untouched!), configures buf0, then starts.
    events.clear()
    kv.size = 512 + 2 * step
    prefetch.prefetch_ring_begin(layers, torch.device("cpu"), 1, [kv])
    assert ring.descriptors_bufs[1][:, 1].tolist() == [512 + step, 512 + step]
    assert ring.descriptors_bufs[0][:, 1].tolist() == [512 + 2 * step, 512 + 2 * step]
    assert events == [("retire", "cpu", False), ("configure", ptr0, [512 + 2 * step, 512 + 2 * step]), ("start", "cpu")]

    prefetch._stop_prefetch_ring(retire=True)


def test_combined_linear_layout_invalidation_forces_graph_recapture(monkeypatch):
    """CombinedLinear drop/prepare/repack invalidates cached graphs even when VBAR residency stays unchanged."""
    import comfy.ops as ops_mod
    from comfy.quant_ops import QuantizedTensor

    device = torch.device("cuda")
    q = QuantizedTensor.from_float(torch.randn(32, 256, dtype=torch.bfloat16), "AsymW4A8Int8Layout")

    class QuantLinear(ops_mod.MixedPrecisionOp, torch.nn.Module):
        def __init__(self):
            torch.nn.Module.__init__(self)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m1 = QuantLinear()
            self.m2 = QuantLinear()
            for i, m in enumerate((self.m1, self.m2)):
                m.quant_format = "asym_w4a8_int8"
                m._full_precision_mm = False
                m.comfy_force_forward = False
                m.bias = None
                m._v = ("vbar", i * 1024, 1024)
                m._v_signature = "same"
                m._v_relayout = True
                m._v_weight = None
            self.group = ops_mod.CombinedLinear((self.m1, self.m2))
            self.group._v = ("vbar", 0, 2048)
            self.group._v_weight = q
            self._v_block = "block"

    block = Block()
    captured = []
    stream = SimpleNamespace(wait_stream=lambda other: None)
    allocation = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0, abort=lambda: None,
        iterate=lambda scope: False, pause=lambda **kwargs: None, resume=lambda **kwargs: None,
        use_stream=lambda s: contextlib.nullcontext(),
    )

    def make_graph():
        g = SimpleNamespace(replays=0, resets=0)
        g.replay = lambda: setattr(g, "replays", g.replays + 1)
        g.reset = lambda: setattr(g, "resets", g.resets + 1)
        captured.append(g)
        return g

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda dev: None)
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "GRAPH_WARMED_MODULES", weakref.WeakSet())
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {device: stream})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda dev: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda dev: stream)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "pin_modules", lambda *a: (None, True))
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "graph", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "CUDAGraph", make_graph)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda blk: "same")
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda blk: None)
    monkeypatch.setattr(ops_mod.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, dev: torch.empty(1))
    monkeypatch.setattr(ops_mod.comfy.memory_management, "cat_gathered", lambda ws, dst: q)

    def step():
        queue = [None, block, None]
        prefetch.prefetch_queue_pop(queue, device, block, core=lambda: None, enable_graph=True, malloc_scope="block")
        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")

    step()  # warmup
    step()  # capture #0 (combined)
    step()  # hit on graph #0
    assert len(captured) == 1 and captured[0].replays == 2 and captured[0].resets == 0

    # Even with identical VBAR signature "same", dropping the combined group invalidates graph #0 immediately
    # AND clears every member's _v_signature so split faulting cannot hit with _v_weight=None.
    block.group.invalidate()
    assert captured[0].resets == 1
    assert not hasattr(block, "_comfy_graph")
    assert block.m1._v_signature is None and block.m2._v_signature is None
    assert block.m1._v_relayout is False and block.m2._v_relayout is False

    # Exercise genuine split fault/resolve via cast_modules_with_vbar + resolve_cast_module_with_vbar
    # against unchanged VBAR signature "same" (NO manual weight restoration).
    for m in (block.m1, block.m2):
        m.weight = torch.nn.Parameter(q, requires_grad=False)
        m._pin_state = {"fast_disk": False}
    gathered = {
        m._v: torch.empty(ops_mod.comfy.memory_management.vram_aligned_size([q, None]), dtype=torch.uint8)
        for m in (block.m1, block.m2)
    }
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_fault", lambda v: "same")
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a is not None and a == b)
    monkeypatch.setattr(ops_mod.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, dev: gathered[v])
    monkeypatch.setattr(ops_mod.comfy.pinned_memory, "get_pin", lambda *a, **kw: None)
    monkeypatch.setattr(ops_mod.comfy.pinned_memory, "pin_memory", lambda *a, **kw: None)
    monkeypatch.setattr(ops_mod.comfy.model_management, "get_offload_stream", lambda dev: None)
    _, fully_faulted = ops_mod.cast_modules_with_vbar([block.m1, block.m2], None, torch.device("cpu"), None, False, return_faulted=True)
    assert fully_faulted is False
    assert block.m1._prefetch["resident"] is False and block.m2._prefetch["resident"] is False
    for m in (block.m1, block.m2):
        w, _ = ops_mod.resolve_cast_module_with_vbar(m, torch.bfloat16, torch.device("cpu"), torch.bfloat16, None, False)
        assert isinstance(w, QuantizedTensor) and m._v_weight is w
        assert m._v_signature == "same"
        del m._prefetch

    step()  # recapture #1 (split)
    assert len(captured) == 2 and captured[1].replays == 1

    # Even if a stale graph entry were preserved, layout_refs rejects reuse after layout_generation bump.
    monkeypatch.setattr(ops_mod.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, dev: torch.empty(1))
    saved_graph = block._comfy_graph
    block.group.prepare(device)
    assert captured[1].resets == 1
    assert not hasattr(block, "_comfy_graph")
    # Put stale graph back without resetting to prove layout_refs independently blocks replay!
    block._comfy_graph = saved_graph
    step()  # must miss on layout_refs and capture #2 (combined)
    assert len(captured) == 3

    prefetch.cleanup_prefetch_queues()


def test_malloc_graph_scope_exception_retires_ring_and_mutation_scope_serializes(monkeypatch):
    """_MallocGraphScope retires ring before cleanup_malloc_graph on exception, and
    prefetch_ring_mutation_scope blocks concurrent prefetch_ring_begin until mutation completes."""
    events = []
    device = torch.device("cuda", 0)
    ring = SimpleNamespace(device=device, descriptors=torch.zeros((1, 3), dtype=torch.int64), total_bytes=256)
    allocation = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0,
        abort=lambda: events.append("malloc_abort"),
        push=lambda: None, pop=lambda: False,
    )
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda dev: True)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", ring)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", (threading.get_ident(), 0))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda dev, sync=False: events.append(("disable", str(dev), sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda dev, sync=True: events.append(("retire", str(dev), sync)), raising=False)

    # 1. Exception inside malloc_graph_scope retires ring BEFORE malloc_graph abort.
    with pytest.raises(RuntimeError, match="decode boom"):
        with prefetch.malloc_graph_scope(device):
            raise RuntimeError("decode boom")
    assert events == [("disable", "cuda:0", True), "malloc_abort"]
    assert prefetch.ACTIVE_PREFETCH_RING is None

    # 2. Concurrent thread calling prefetch_ring_begin cannot enter while mutation_scope holds lock.
    order = []
    entered_mutation = threading.Event()
    worker_ready = threading.Event()
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda dev: (60 << 20, 16 << 20))
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)

    class EmptyLayer(torch.nn.Module):
        def prefetch_reads(self, cache):
            order.append("worker_plan")
            return []

    layers = torch.nn.ModuleList([EmptyLayer()])
    layers._prefetch_ring_seen = None

    def worker():
        tid = threading.get_ident()
        prefetch.MALLOC_GRAPHS[tid] = SimpleNamespace(_comfy_active=True)
        try:
            entered_mutation.wait(timeout=2.0)
            worker_ready.set()
            # This must block on PREFETCH_RING_LOCK until mutation_scope exits!
            prefetch.prefetch_ring_begin(layers, torch.device("cpu"), 1, [None])
            order.append("worker_done")
        finally:
            prefetch.MALLOC_GRAPHS.pop(tid, None)

    t = threading.Thread(target=worker)
    t.start()
    with prefetch.prefetch_ring_mutation_scope(device, retire=True):
        order.append("mutate_start")
        entered_mutation.set()
        worker_ready.wait(timeout=2.0)
        # Brief yield to verify worker is blocked while we mutate.
        threading.Event().wait(0.05)
        order.append("mutate_end")
    t.join(timeout=2.0)
    assert order == ["mutate_start", "mutate_end", "worker_done"]


def test_retire_failure_preserves_bookkeeping_and_scope_unwinds(monkeypatch):
    """Native retire/disable errors keep parity/active/recorder refs intact, while
    _MallocGraphScope.__exit__ still cleans up the allocation recorder via try/finally."""
    device = torch.device("cuda", 0)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: True, raising=False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda dev: (60 << 20, 16 << 20))

    # 1. CompiledPrefetchRing.refresh() preserves parity/descriptors/total_bytes when retire raises.
    ring = prefetch.CompiledPrefetchRing(torch.device("cpu"), (0, 1, torch.device("cpu")), [(4096, 256, 0)], [0], 1, kv_groups=[(0, [0])])
    orig_parity = ring.parity
    orig_desc = ring.descriptors
    orig_total = ring.total_bytes
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda dev, sync=True: (_ for _ in ()).throw(RuntimeError("capturing")), raising=False)
    with pytest.raises(RuntimeError, match="capturing"):
        ring.refresh([[512]])
    assert ring.parity == orig_parity
    assert ring.descriptors is orig_desc
    assert ring.total_bytes == orig_total

    # 2. _stop_prefetch_ring / invalidate_prefetch_ring / direct cleanup_malloc_graph preserve live refs on retire failure.
    events = []
    fake_stream = SimpleNamespace(cuda_stream=77, synchronize=lambda: events.append("drain"))
    active_ring = SimpleNamespace(device=device, descriptors=torch.zeros((1, 3), dtype=torch.int64), total_bytes=256)
    allocation = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0,
        abort=lambda: events.append("malloc_abort"),
        push=lambda: None, pop=lambda: False,
    )
    tid = threading.get_ident()
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: allocation})
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda dev: True)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", active_ring)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", (tid, 77))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", fake_stream)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda dev, sync=False: (_ for _ in ()).throw(RuntimeError("retire failed")), raising=False)
    gen_before = prefetch.PREFETCH_RING_GENERATION

    with pytest.raises(RuntimeError, match="retire failed"):
        prefetch.invalidate_prefetch_ring(device, retire=True)
    assert prefetch.ACTIVE_PREFETCH_RING is active_ring
    assert prefetch.ACTIVE_PREFETCH_RING_OWNER == (tid, 77)
    assert prefetch.ACTIVE_PREFETCH_RING_STREAM is fake_stream
    assert prefetch.PREFETCH_RING_GENERATION == gen_before

    with pytest.raises(RuntimeError, match="retire failed"):
        prefetch.cleanup_malloc_graph()
    assert tid in prefetch.MALLOC_GRAPHS
    assert prefetch.ACTIVE_PREFETCH_RING is active_ring
    assert events == []

    # 3. _MallocGraphScope.__exit__ on exception quarantines recorder/ring (no abort) when retire fails.
    allocation._comfy_quarantined = False
    with pytest.raises(RuntimeError, match="retire failed"):
        with prefetch.malloc_graph_scope(device):
            raise RuntimeError("outer boom")
    assert events == []
    assert tid in prefetch.MALLOC_GRAPHS
    assert allocation._comfy_quarantined is True
    assert prefetch.ACTIVE_PREFETCH_RING is active_ring

    prefetch.MALLOC_GRAPHS.pop(tid, None)
    prefetch.ACTIVE_PREFETCH_RING = None
    prefetch.ACTIVE_PREFETCH_RING_OWNER = None
    prefetch.ACTIVE_PREFETCH_RING_STREAM = None


def test_mutation_drains_consumers_serializes_replay_and_queries_explicit_device(monkeypatch):
    """mutation_scope drains consumer stream before mutating and blocks concurrent graph_hit replay;
    _current_stream_info queries torch.cuda.current_stream(dev) explicitly without swallowing errors."""
    events = []
    device = torch.device("cuda", 1)
    seen_devs = []
    fake_stream = SimpleNamespace(cuda_stream=999, synchronize=lambda: events.append("drain_consumer_999"))
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda dev=None: seen_devs.append(dev) or fake_stream)

    stream, sid = prefetch._current_stream_info(device)
    assert stream is fake_stream and sid == 999
    assert seen_devs == [torch.device("cuda", 1)]

    # Errors from torch.cuda.current_stream(dev) propagate rather than returning (None, 0).
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda dev=None: (_ for _ in ()).throw(RuntimeError("bad dev")))
    with pytest.raises(RuntimeError, match="bad dev"):
        prefetch._current_stream_info(device)
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda dev=None: seen_devs.append(dev) or fake_stream)

    # Mutation scope retires native ring AND drains consumer stream BEFORE yielding to destructive mutation.
    active_ring = SimpleNamespace(device=device, descriptors=torch.zeros((1, 3), dtype=torch.int64), total_bytes=256)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", active_ring)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", (threading.get_ident(), 999))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", fake_stream)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda dev, sync=False: events.append(("disable", str(dev), sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda dev, sync=True: events.append(("retire", str(dev), sync)), raising=False)

    with prefetch.prefetch_ring_mutation_scope(device, retire=True):
        events.append("destructive_mutate")
    assert events == [("disable", "cuda:1", True), "drain_consumer_999", "destructive_mutate"]

    # Concurrent graph_hit replay waits on PREFETCH_RING_LOCK and observes invalidation instead of replaying stale graph.
    module = torch.nn.Module()
    module._v_block = "blk"
    replayed = []
    fake_graph = SimpleNamespace(replay=lambda: replayed.append(True), reset=lambda: None)
    module._comfy_graph = {"graph": fake_graph, "signatures": ["sig"], "layout_refs": ()}
    alloc = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0,
        iterate=lambda scope: False, pause=lambda **kw: None, resume=lambda **kw: None,
        use_stream=lambda s: contextlib.nullcontext(),
    )
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda dev: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda dev: SimpleNamespace(wait_stream=lambda o: None))
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {device: SimpleNamespace(wait_stream=lambda o: None)})
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda b: "sig")
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda b: None)
    monkeypatch.setattr(prefetch, "pin_modules", lambda *a: (None, False))
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda s: contextlib.nullcontext())

    in_mutation = threading.Event()
    worker_started = threading.Event()
    core_ran = []

    def replay_worker():
        tid = threading.get_ident()
        prefetch.MALLOC_GRAPHS[tid] = alloc
        try:
            in_mutation.wait(timeout=2.0)
            worker_started.set()
            prefetch.prefetch_queue_pop([None, module, None], device, module, core=lambda: core_ran.append(True), enable_graph=True)
        finally:
            prefetch.MALLOC_GRAPHS.pop(tid, None)

    t = threading.Thread(target=replay_worker)
    t.start()
    with prefetch.prefetch_ring_mutation_scope(device, retire=True):
        in_mutation.set()
        worker_started.wait(timeout=2.0)
        threading.Event().wait(0.05)
        # Drop the graph while holding mutation lock before replay worker acquires lock.
        prefetch._drop_graph(module)
    t.join(timeout=2.0)
    assert replayed == []
    assert core_ran == [True]

    # Graph replay with NO active prefetch ring still tracks its consumer stream and drains it
    # before destructive mutation (including CombinedLinear.invalidate()).
    events.clear()
    prefetch.ACTIVE_PREFETCH_RING = None
    prefetch.ACTIVE_PREFETCH_RING_OWNER = None
    prefetch.ACTIVE_PREFETCH_RING_STREAM = None
    prefetch.ACTIVE_GRAPH_REPLAY_STREAMS.clear()
    ringless_stream = SimpleNamespace(cuda_stream=555, synchronize=lambda: events.append("drain_ringless_555"))
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda dev=None: ringless_stream)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda dev=None: False, raising=False)

    mod2 = torch.nn.Module()
    mod2._v_block = "blk2"
    mod2._comfy_graph = {"graph": SimpleNamespace(replay=lambda: events.append("replay_ringless"), reset=lambda: None), "signatures": ["sig"], "layout_refs": ()}
    tid = threading.get_ident()
    prefetch.MALLOC_GRAPHS[tid] = alloc
    try:
        prefetch.prefetch_queue_pop([None, mod2, None], device, mod2, core=lambda: None, enable_graph=True)
    finally:
        prefetch.MALLOC_GRAPHS.pop(tid, None)
    assert device in prefetch.ACTIVE_GRAPH_REPLAY_STREAMS

    with prefetch.prefetch_ring_mutation_scope(device, retire=True):
        events.append("mutate_ringless")
    assert events == ["replay_ringless", "drain_ringless_555", "mutate_ringless"]
    assert device not in prefetch.ACTIVE_GRAPH_REPLAY_STREAMS


def test_prefetch_ring_env_lookahead_override_and_end_scope(monkeypatch):
    """COMFY_PREFETCH_RING_LOOKAHEAD_MIB override + prefetch_ring_end scope isolation."""
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(prefetch.torch.cuda, "get_device_properties", lambda d: SimpleNamespace(L2_cache_size=72 << 20))

    # 72 MiB (RTX 4090) defaults to ON with (44, 10) MiB when env var is unset.
    monkeypatch.delenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", raising=False)
    assert prefetch.prefetch_ring_lookahead(dev) == (44 << 20, 10 << 20)

    # Valid env overrides (including "0" / "0,0" explicit disable for A/B).
    monkeypatch.setenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "44,10")
    assert prefetch.prefetch_ring_lookahead(dev) == (44 << 20, 10 << 20)
    monkeypatch.setenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "72,16")
    assert prefetch.prefetch_ring_lookahead(dev) == (72 << 20, 16 << 20)
    monkeypatch.setenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "48")
    assert prefetch.prefetch_ring_lookahead(dev) == (48 << 20, 0)
    monkeypatch.setenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "0")
    assert prefetch.prefetch_ring_lookahead(dev) == (0, 0)
    monkeypatch.setenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "0,0")
    assert prefetch.prefetch_ring_lookahead(dev) == (0, 0)

    # Invalid env overrides fail fast (reject "0,1", exceeds L2, huge int, non-digit tokens).
    for bad in ("0,1", "10,10", "10,20", "-4,0", "1,2,3", "73,0", "17592186044415", "10garbage", "+10", "1_0"):
        monkeypatch.setenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", bad)
        with pytest.raises(ValueError, match="COMFY_PREFETCH_RING_LOOKAHEAD_MIB"):
            prefetch.prefetch_ring_lookahead(dev)
    monkeypatch.delenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", raising=False)

    # prefetch_ring_end issues stream-ordered disable(sync=False) while keeping compiled ring bound.
    calls = []
    ring = SimpleNamespace(device=dev, descriptors=torch.zeros((1, 3), dtype=torch.int64), total_bytes=256)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", ring)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", (threading.get_ident(), 1))
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: calls.append((str(d), sync)), raising=False)
    assert prefetch.prefetch_ring_end(dev) is True
    assert calls == [("cuda:0", False)]
    assert prefetch.ACTIVE_PREFETCH_RING is ring
    # Non-matching device is a no-op.
    assert prefetch.prefetch_ring_end(torch.device("cuda", 1)) is False
    assert calls == [("cuda:0", False)]
    prefetch.ACTIVE_PREFETCH_RING = None
    prefetch.ACTIVE_PREFETCH_RING_OWNER = None


def test_preallocated_pool_zero_cuda_alloc_and_ring_switch(monkeypatch):
    """malloc_graph_begin pre-allocates descriptor pools before record(); CompiledPrefetchRing
    stages into the pool with zero CUDA allocations and skips cleanly if pool is missing or too small."""
    dev = torch.device("cuda", 0)
    events = []
    fake_stream = SimpleNamespace(cuda_stream=42, synchronize=lambda: events.append("sync_stream"))

    class FakeEvent:
        def __init__(self, idx):
            self.idx = idx

        def record(self, stream):
            events.append(("record", self.idx))

        def synchronize(self):
            events.append(("ev_sync", self.idx))

    # 1. malloc_graph_begin calls _ensure_prefetch_ring_pool BEFORE comfy_aimdo.malloc_graph.record().
    order = []
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda d: True)
    monkeypatch.setattr(prefetch, "_ensure_prefetch_ring_pool", lambda d: order.append("ensure_pool"))
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda d: order.append("warmup_blas"))
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda d: fake_stream)
    monkeypatch.setattr(
        prefetch.comfy_aimdo.malloc_graph, "record",
        lambda s, a: order.append("record") or SimpleNamespace(
            _comfy_active=False, _comfy_cuda_graph_modules=weakref.WeakSet(),
            push=lambda: order.append("push"), pop=lambda: False, abort=lambda: None, rogue_count=0,
        ),
    )
    tid = threading.get_ident()
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})
    prefetch.malloc_graph_begin(dev)
    assert order == ["ensure_pool", "warmup_blas", "record"]
    prefetch.MALLOC_GRAPHS.pop(tid, None)

    # 2. Pre-allocated pool stages descriptors with ZERO pause_malloc_graph calls and retires prior ring on switch.
    fake_pool = {
        "dev": [torch.zeros((8, 3), dtype=torch.int64), torch.zeros((8, 3), dtype=torch.int64)],
        "host": torch.zeros((2, 8, 3), dtype=torch.int64),
        "copied": [FakeEvent(0), FakeEvent(1)],
        "capacity": 8,
    }
    monkeypatch.setattr(prefetch, "_PREFETCH_RING_POOLS", {dev: fake_pool})
    monkeypatch.setattr(prefetch, "_PREFETCH_RING_POOL_OWNER", {})
    monkeypatch.setattr(prefetch.torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda d=None: fake_stream)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda d: (60 << 20, 16 << 20))
    monkeypatch.setattr(prefetch, "pause_malloc_graph", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not pause malloc_graph")))
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda *a: events.append(("configure", int(a[1]))), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda d: events.append("start"), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: events.append(("disable", sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: events.append(("retire", sync)), raising=False)
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)

    gen = prefetch.PREFETCH_RING_GENERATION
    ring_a = prefetch.CompiledPrefetchRing(dev, (gen, 1, dev, (60 << 20, 16 << 20)), [(4096, 256, 1)], [], 0)
    assert ring_a._uses_pool is True
    assert fake_pool["dev"][0][0].tolist() == [4096, 256, 1]
    assert prefetch._PREFETCH_RING_POOL_OWNER[dev] is ring_a

    # 3. Oversized region plan inside active malloc_graph skips cleanly instead of allocating mid-scope.
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: SimpleNamespace(_comfy_active=True)})
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "_prefetch_ring_plan", lambda l, c, s, device=None: ([(4096 + i * 256, 256, 1) for i in range(10)], [], [], 0))
    layers = torch.nn.ModuleList([torch.nn.Module()])
    key = (prefetch.PREFETCH_RING_GENERATION, 1, dev, (60 << 20, 16 << 20))
    layers._prefetch_ring_seen = key
    skips_before = prefetch.PREFETCH_RING_STATS["empty_skips"]
    prefetch.prefetch_ring_begin(layers, dev, 1, [None])
    assert prefetch.PREFETCH_RING_STATS["empty_skips"] == skips_before + 1
    assert not hasattr(layers, "_prefetch_ring")

    # 4. Switching between two compiled rings on the same device retires ring_b before ring_a stages into the pool.
    gen_now = prefetch.PREFETCH_RING_GENERATION
    ring_a.key = (gen_now, 1, dev, (60 << 20, 16 << 20))
    ring_b = prefetch.CompiledPrefetchRing(dev, (gen_now, 8, dev, (60 << 20, 16 << 20)), [(8192, 512, 1), (16384, 512, 1)], [], 0)
    layers_a = torch.nn.ModuleList([torch.nn.Module()])
    layers_a._prefetch_ring = ring_a
    layers_a._prefetch_ring_seen = ring_a.key
    layers_b = torch.nn.ModuleList([torch.nn.Module()])
    layers_b._prefetch_ring = ring_b
    layers_b._prefetch_ring_seen = ring_b.key
    prefetch.ACTIVE_PREFETCH_RING = ring_b
    prefetch.ACTIVE_PREFETCH_RING_OWNER = (tid, 42)
    prefetch.ACTIVE_PREFETCH_RING_STREAM = fake_stream
    events.clear()
    prefetch.prefetch_ring_begin(layers_a, dev, 1, [None])
    # Must disable/retire ring_b BEFORE recording ring_a's pool H2D copy and configuring ring_a!
    disable_idx = next(i for i, e in enumerate(events) if e == ("disable", True))
    record_idx = next(i for i, e in enumerate(events) if e == ("record", 0))
    config_idx = next(i for i, e in enumerate(events) if e == ("configure", 1))
    assert disable_idx < record_idx < config_idx
    assert fake_pool["dev"][0][0].tolist() == [4096, 256, 1]
    assert prefetch._PREFETCH_RING_POOL_OWNER[dev] is ring_a
    prefetch.ACTIVE_PREFETCH_RING = None
    prefetch.ACTIVE_PREFETCH_RING_OWNER = None
    prefetch.ACTIVE_PREFETCH_RING_STREAM = None


def test_failed_retirement_quarantines_full_cleanup_and_recovers(monkeypatch):
    """Failed retirement/sync/abort quarantines ALL destructive cleanup (no unpin, no
    ring-attr drop, no VBAR cast cleanup, no queue discard, no MALLOC_GRAPHS pop) and blocks
    recorder reuse until recovery cleanup succeeds."""
    dev = torch.device("cuda", 0)
    tid = threading.get_ident()
    actions = []
    fail_retire = [True]
    fail_abort = [False]

    def maybe_disable(d, sync=False):
        if fail_retire[0]:
            raise RuntimeError("retire failed")
        actions.append(("disable", str(d), sync))

    def maybe_abort():
        if fail_abort[0]:
            raise RuntimeError("abort failed")
        actions.append("abort")

    mod = torch.nn.Linear(4, 4)
    mod._v = "vbar_slot"
    mod._prefetch = {"signature": "sig"}
    mod._v_blocks_faulted = ["blk"]
    ring_owner = torch.nn.ModuleList([mod])
    ring_owner._prefetch_ring = SimpleNamespace(device=dev, descriptors=torch.zeros((1, 3), dtype=torch.int64), total_bytes=256)
    ring_owner._prefetch_ring_seen = (0, 1, dev, (60 << 20, 16 << 20))
    alloc = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), _comfy_quarantined=False,
        rogue_count=0, abort=maybe_abort, push=lambda: actions.append("push"), pop=lambda: False,
    )

    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [[(None, (mod, [mod])), None]])
    monkeypatch.setattr(prefetch, "PREFETCH_RING_MODULES", weakref.WeakSet([ring_owner]))
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: alloc})
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", ring_owner._prefetch_ring)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", (tid, 1))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda d: True)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", maybe_disable, raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: actions.append(("retire", str(d), sync)), raising=False)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: actions.append("sync"))
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_vbar_casts", lambda: actions.append("cleanup_vbar_casts"))
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_cast_module", lambda m: actions.append("cleanup_cast_module"))
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda b: actions.append(("unpin", b)))

    # 1. Retire failure -> FULL quarantine: zero destructive side effects!
    with pytest.raises(RuntimeError, match="retire failed"):
        prefetch.cleanup_prefetch_queues()
    assert actions == []
    assert len(prefetch.PREFETCH_QUEUES) == 1
    assert hasattr(mod, "_prefetch") and hasattr(mod, "_v_blocks_faulted")
    assert hasattr(ring_owner, "_prefetch_ring") and ring_owner in prefetch.PREFETCH_RING_MODULES
    assert tid in prefetch.MALLOC_GRAPHS and alloc._comfy_quarantined is True

    # 2. Cannot reuse quarantined recorder until recovery succeeds.
    with pytest.raises(RuntimeError, match="quarantined"):
        prefetch.malloc_graph_begin(dev)

    # 3. Retire succeeds, but graph.abort() fails -> recorder stays in MALLOC_GRAPHS & queues stay quarantined!
    fail_retire[0] = False
    fail_abort[0] = True
    with pytest.raises(RuntimeError, match="abort failed"):
        prefetch.cleanup_prefetch_queues()
    assert tid in prefetch.MALLOC_GRAPHS and alloc._comfy_quarantined is True
    assert len(prefetch.PREFETCH_QUEUES) == 1
    assert hasattr(ring_owner, "_prefetch_ring")
    assert "cleanup_vbar_casts" not in actions and "cleanup_cast_module" not in actions

    # 4. Recovery succeeds -> full teardown runs cleanly and removes recorder.
    fail_abort[0] = False
    prefetch.cleanup_prefetch_queues()
    assert tid not in prefetch.MALLOC_GRAPHS
    assert prefetch.PREFETCH_QUEUES == []
    assert not hasattr(ring_owner, "_prefetch_ring")
    assert "abort" in actions and "cleanup_cast_module" in actions and "cleanup_vbar_casts" in actions
    assert ("unpin", "blk") in actions


def test_global_invalidation_drains_other_device_replay_streams(monkeypatch):
    """Global invalidate_prefetch_ring(device=None) drains ALL devices in
    ACTIVE_GRAPH_REPLAY_STREAMS even when an active ring exists on a different device."""
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    drained = []
    s0 = SimpleNamespace(cuda_stream=100, synchronize=lambda: drained.append("cuda:0:100"))
    s1 = SimpleNamespace(cuda_stream=200, synchronize=lambda: drained.append("cuda:1:200"))
    active_ring = SimpleNamespace(device=dev0, descriptors=torch.zeros((1, 3), dtype=torch.int64), total_bytes=256)

    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", active_ring)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", (threading.get_ident(), 100))
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", s0)
    monkeypatch.setattr(prefetch, "ACTIVE_GRAPH_REPLAY_STREAMS", {dev0: {100: s0}, dev1: {200: s1}})
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: drained.append(("disable", str(d), sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: drained.append(("retire", str(d), sync)), raising=False)

    prefetch.invalidate_prefetch_ring(device=None, retire=True)
    assert ("disable", "cuda:0", True) in drained
    assert "cuda:0:100" in drained
    assert "cuda:1:200" in drained
    assert prefetch.ACTIVE_GRAPH_REPLAY_STREAMS == {}
    assert prefetch.ACTIVE_PREFETCH_RING is None


def test_capture_to_publication_mutation_discards_stale_graph(monkeypatch):
    """A destructive mutation occurring during CUDA graph capture discards the
    newly captured graph before its first replay/publication AND clears/re-pins stale _prefetch
    residency so the eager fallback loads the UPDATED weight value (never reusing stale _v_weight)."""
    dev = torch.device("cuda", 0)
    tid = threading.get_ident()
    events = []
    module = torch.nn.Linear(4, 4)
    module._v = "v"
    module._v_block = "blk"
    old_weight = torch.full((4, 4), 1.0)
    new_weight = torch.full((4, 4), 7.0)
    module._v_weight = old_weight
    module._v_signature = "sig0"
    module._prefetch = {"resident": True, "signature": "sig0"}

    alloc = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0,
        iterate=lambda scope: False, pause=lambda **kw: None, resume=lambda **kw: None,
        use_stream=lambda s: contextlib.nullcontext(),
    )

    class FakeCUDAGraph:
        def replay(self):
            events.append("graph_replay")

        def reset(self):
            events.append("graph_reset")

    @contextlib.contextmanager
    def fake_cuda_graph(g, stream=None, capture_error_mode=None):
        events.append("capture_enter")
        yield
        # Intervening destructive set_dirty() mutation right before publication lock!
        with prefetch.prefetch_ring_mutation_scope(dev, retire=True):
            module._v_signature = None
            module._layout_generation = getattr(module, "_layout_generation", 0) + 1
            events.append("intervening_mutation")

    pin_calls = []

    def fake_pin_modules(mods, d, dt):
        pin_calls.append(len(pin_calls))
        for m in mods:
            # First pin marks resident with old weight; re-pin after set_dirty() sees _v_signature=None
            # and marks resident=False so eager fallback resolves the updated weight instead of stale _v_weight!
            is_resident = getattr(m, "_v_signature", None) is not None
            m._prefetch = {"resident": is_resident, "signature": getattr(m, "_v_signature", None)}
        return None, True

    def fake_cleanup_cast_module(m):
        events.append("cleanup_stale_prefetch")
        m.__dict__.pop("_prefetch", None)

    fake_stream = SimpleNamespace(cuda_stream=7, wait_stream=lambda o: None, synchronize=lambda: None)
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: alloc})
    monkeypatch.setattr(prefetch, "GRAPH_WARMED_MODULES", weakref.WeakSet([module]))
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {dev: fake_stream})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda d: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda d: fake_stream)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_cast_module", fake_cleanup_cast_module)
    monkeypatch.setattr(prefetch, "pin_modules", fake_pin_modules)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda b: "sig0")
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda b: None)
    monkeypatch.setattr(prefetch.torch.cuda, "CUDAGraph", FakeCUDAGraph)
    monkeypatch.setattr(prefetch.torch.cuda, "graph", fake_cuda_graph)
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda d=None: fake_stream)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: False, raising=False)

    observed_outputs = []
    pin_order = []
    second_mut_thread = []

    def fake_pin_with_residency_check(mods, d, dt):
        res = fake_pin_modules(mods, d, dt)
        if len(pin_calls) == 2:
            # Spawn a concurrent thread attempting a second destructive mutation right after re-pin;
            # it MUST block on PREFETCH_RING_LOCK until eager fallback core() finishes!
            started = threading.Event()

            def second_mut():
                started.set()
                with prefetch.prefetch_ring_mutation_scope(dev, retire=True):
                    pin_order.append("second_mutation")

            t = threading.Thread(target=second_mut)
            t.start()
            started.wait(timeout=2.0)
            threading.Event().wait(0.03)
            second_mut_thread.append(t)
        return res

    monkeypatch.setattr(prefetch, "pin_modules", fake_pin_with_residency_check)

    def core():
        # Mimic resolve_cast_module_with_vbar: trusts _prefetch["resident"] when True, otherwise loads new_weight.
        w = module._v_weight if module._prefetch.get("resident") else new_weight
        observed_outputs.append(float(w[0, 0].item()))
        if len(observed_outputs) == 2:
            pin_order.append("fallback_core")

    prefetch.prefetch_queue_pop([None, module, None], dev, module, core=core, enable_graph=True)
    for t in second_mut_thread:
        t.join(timeout=2.0)

    assert "graph_replay" not in events
    assert "graph_reset" in events
    assert "cleanup_stale_prefetch" in events
    assert len(pin_calls) == 2
    assert not hasattr(module, "_comfy_graph")
    # Capture observed old weight (1.0), stale graph was discarded + re-pinned, eager fallback observed NEW weight (7.0)!
    assert observed_outputs == [1.0, 7.0]
    # Second concurrent mutation was serialized strictly AFTER eager fallback core().
    assert pin_order == ["fallback_core", "second_mutation"]

    # Exception path: If fallback core() submits work on capture_stream and raises,
    # capture_stream is ALREADY registered in ACTIVE_GRAPH_REPLAY_STREAMS and joined in finally!
    cap_events = []
    cap_stream = SimpleNamespace(
        cuda_stream=707,
        wait_stream=lambda o: cap_events.append("cap_wait_caller"),
        synchronize=lambda: cap_events.append("cap_sync"),
    )
    caller_stream = SimpleNamespace(
        cuda_stream=808,
        wait_stream=lambda o: cap_events.append(("caller_wait", getattr(o, "cuda_stream", None))),
        synchronize=lambda: cap_events.append("caller_sync"),
    )
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {dev: cap_stream})
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda d: caller_stream)
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda d=None: caller_stream)
    monkeypatch.setattr(prefetch, "ACTIVE_GRAPH_REPLAY_STREAMS", {})
    monkeypatch.setattr(prefetch, "pin_modules", fake_pin_modules)
    # Live-CUDA isolation: mock Kitchen retire/disable hooks before calling invalidate_prefetch_ring
    # with fake cuda_stream integers (707/808) so live CUDA runs never pass fake stream handles to C++.
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: None, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: None, raising=False)
    if getattr(prefetch.ck, "prefetch_ring", None) is not None:
        monkeypatch.setattr(prefetch.ck.prefetch_ring, "retire", lambda d, sync=True: None, raising=False)
        monkeypatch.setattr(prefetch.ck.prefetch_ring, "disable", lambda d, sync=False: None, raising=False)
    module._v_signature = "sig0"
    calls_exc = [0]

    def exploding_fallback_core():
        calls_exc[0] += 1
        if calls_exc[0] == 2:
            raise RuntimeError("fallback_core_boom")

    with pytest.raises(RuntimeError, match="fallback_core_boom"):
        prefetch.prefetch_queue_pop([None, module, None], dev, module, core=exploding_fallback_core, enable_graph=True)
    assert 707 in prefetch.ACTIVE_GRAPH_REPLAY_STREAMS.get(dev, {})
    assert ("caller_wait", 707) in cap_events
    prefetch.invalidate_prefetch_ring(dev, retire=True)
    assert "cap_sync" in cap_events

    # cast_modules_with_vbar enters prefetch_ring_mutation_scope BEFORE vbar_fault() on cold miss.
    import comfy.ops as ops_mod

    capture_order = []
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", {dev})
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: capture_order.append(("retire_before_fault", str(d), sync)), raising=False)
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_fault", lambda v: capture_order.append("vbar_fault") or "sig")
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: True)
    cold_mod = torch.nn.Linear(4, 4, bias=False)
    cold_mod._v = ("fake_vbar", 0, 16)
    cold_mod._v_signature = None
    cold_mod._combined_linear = None
    cold_mod.weight_lowvram_function = None
    cold_mod.bias_lowvram_function = None
    cold_mod.weight_function = []
    cold_mod.bias_function = []
    cold_mod._pin_state = {"fast_disk": False}
    ops_mod.cast_modules_with_vbar([cold_mod], None, dev, None, True, return_faulted=True)
    assert capture_order[0] == ("retire_before_fault", "cuda:0", True)
    assert capture_order[1] == "vbar_fault"
    assert dev not in prefetch.ACTIVE_ONESHOT_DEVICES

    # Hot-resident fast path: when ALL modules are already resident (_v_signature != None and
    # VBAR page flags resident) while ACTIVE_ONESHOT_DEVICES is non-empty, cast_modules_with_vbar
    # MUST NOT retire, MUST NOT bump PREFETCH_RING_GENERATION / GRAPH_MUTATION_GENERATION, and
    # MUST NOT invalidate StagedPrefetchOnceTable!
    hot_retires = []
    hot_vbar = SimpleNamespace(base_addr=0x1000000, get_residency=lambda: [1], loaded_size=lambda: 32 << 20)
    hot_mod = torch.nn.Linear(4, 4, bias=False)
    hot_mod._v = (hot_vbar, 0x1000000, 16)
    hot_mod._v_signature = "hot_sig"
    hot_mod._combined_linear = None
    hot_mod.weight_lowvram_function = None
    hot_mod.bias_lowvram_function = None
    hot_mod.weight_function = []
    hot_mod.bias_function = []
    hot_mod._pin_state = {"fast_disk": False}
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", {dev})
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: hot_retires.append((str(d), sync)), raising=False)
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_fault", lambda v: "hot_sig")
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    # Build a CPU StagedPrefetchOnceTable to confirm zero generation bumps / zero invalidations!
    hot_probe = torch.nn.Linear(8, 8, bias=False)
    hot_probe.comfy_cast_weights = False
    hot_launches = []
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_once", lambda *a: hot_launches.append(a), raising=False)
    hot_tbl = prefetch.build_prefetch_once_table([[hot_probe]], torch.device("cpu"), seq_len=1, max_bytes=1024)
    assert hot_tbl is not None
    ring_gen_before = prefetch.PREFETCH_RING_GENERATION
    mut_gen_before = prefetch.GRAPH_MUTATION_GENERATION
    ops_mod.cast_modules_with_vbar([hot_mod], None, dev, None, True, return_faulted=True)
    assert hot_retires == []
    assert dev in prefetch.ACTIVE_ONESHOT_DEVICES
    assert prefetch.PREFETCH_RING_GENERATION == ring_gen_before
    assert prefetch.GRAPH_MUTATION_GENERATION == mut_gen_before
    assert prefetch.launch_prefetch_once_block(hot_tbl, 0) is True
    assert len(hot_launches) == 1
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: True)

    # Capture-safety: During CUDA graph capture, _guard_vbar_fault holds PREFETCH_RING_LOCK
    # without calling synchronous native retire (which CUDA stream capture would reject).
    orig_is_capturing = prefetch._is_target_device_capturing
    cap_fault_events = []
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", {dev})
    monkeypatch.setattr(prefetch, "_is_target_device_capturing", lambda d: True)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: cap_fault_events.append(("disable", sync)), raising=False)
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_fault", lambda v: cap_fault_events.append("cap_vbar_fault") or "sig")
    ops_mod.cast_modules_with_vbar([cold_mod], None, dev, None, True, return_faulted=True)
    assert cap_fault_events == ["cap_vbar_fault"]

    # fault_graph_blocks holds PREFETCH_RING_LOCK and retires standalone one-shots BEFORE vbar_fault().
    blk_events = []
    monkeypatch.setattr(prefetch, "_is_target_device_capturing", orig_is_capturing)
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", {dev})
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: blk_events.append(("blk_retire", str(d), sync)), raising=False)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda b: blk_events.append(("blk_fault", b)) or "sig_blk")
    blk_mod = torch.nn.Module()
    sigs = prefetch.fault_graph_blocks(blk_mod, ["blk0"])
    assert sigs == ["sig_blk"]
    assert blk_events == [("blk_retire", "cuda:0", True), ("blk_fault", "blk0")]
    assert dev not in prefetch.ACTIVE_ONESHOT_DEVICES

    # Capture-window exclusion: genuinely discriminating concurrency test!
    # Proves prefetch_once_modules() SUCCEEDS on a resident module outside graph_capture_scope,
    # is blocked SOLELY by graph_capture_scope between pre-capture retire and vbar_fault(),
    # and SUCCEEDS again after exiting graph_capture_scope!
    cap_scope_events = []
    cap_dev = torch.device("cpu")
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", {cap_dev})
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "ACTIVE_GRAPH_CAPTURE_DEVICES", {})
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: cap_scope_events.append(("retire", str(d), sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_once", lambda *a: cap_scope_events.append("oneshot_launched"), raising=False)
    monkeypatch.setattr(ops_mod.comfy_aimdo.model_vbar, "vbar_fault", lambda v: cap_scope_events.append("vbar_fault_in_capture") or "sig")

    probe_mod = torch.nn.Linear(16, 16, bias=False)
    probe_mod.comfy_cast_weights = False
    # 1. Discriminating baseline: submission SUCCEEDS outside graph_capture_scope!
    assert prefetch.prefetch_once_modules([probe_mod], cap_dev, max_bytes=1024) is True
    assert "oneshot_launched" in cap_scope_events
    cap_scope_events.clear()

    # 2. Inside graph_capture_scope(cap_dev): concurrent worker is blocked solely by capture scope!
    worker_results = []
    entered_scope = threading.Event()
    worker_done = threading.Event()

    def concurrent_oneshot_worker():
        entered_scope.wait(timeout=2.0)
        worker_results.append(prefetch.prefetch_once_modules([probe_mod], cap_dev, max_bytes=1024))
        worker_done.set()

    wt = threading.Thread(target=concurrent_oneshot_worker)
    wt.start()
    with prefetch.graph_capture_scope(cap_dev):
        assert prefetch.ACTIVE_GRAPH_CAPTURE_DEVICES.get(cap_dev) == 1
        assert cap_dev not in prefetch.ACTIVE_ONESHOT_DEVICES
        entered_scope.set()
        worker_done.wait(timeout=2.0)
        ops_mod.cast_modules_with_vbar([cold_mod], None, cap_dev, None, True, return_faulted=True)
    wt.join(timeout=2.0)
    assert cap_dev not in prefetch.ACTIVE_GRAPH_CAPTURE_DEVICES
    assert worker_results == [False]
    assert "oneshot_launched" not in cap_scope_events
    assert cap_scope_events == [("retire", "cpu", True), "vbar_fault_in_capture"]

    # 3. After exiting graph_capture_scope(cap_dev): submission SUCCEEDS again!
    cap_scope_events.clear()
    assert prefetch.prefetch_once_modules([probe_mod], cap_dev, max_bytes=1024) is True
    assert cap_scope_events == ["oneshot_launched"]
    prefetch.ACTIVE_ONESHOT_DEVICES.clear()
    prefetch._ENDED_ONESHOT_DEVICES.clear()


def test_dirty_uncombined_weight_invalidates_graph_replay(monkeypatch):
    """Marking an uncombined VBAR weight dirty (clearing _v_signature / bumping
    _layout_generation / invalidate_module_graphs) prevents stale CUDA graph replay."""
    dev = torch.device("cuda", 0)
    tid = threading.get_ident()
    layer = torch.nn.Module()
    layer.proj = torch.nn.Linear(4, 4)
    layer.proj._v = "v"
    layer.proj._v_weight = torch.zeros(4, 4)
    layer.proj._v_signature = "sig"
    layer._v_block = "blk"

    replayed = []
    fake_graph = SimpleNamespace(replay=lambda: replayed.append(True), reset=lambda: None)
    layer._comfy_graph = {
        "graph": fake_graph,
        "signatures": ["blk_sig"],
        "layout_refs": prefetch._collect_layout_refs((layer,), owner=layer),
    }

    alloc = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0,
        iterate=lambda scope: False, pause=lambda **kw: None, resume=lambda **kw: None,
        use_stream=lambda s: contextlib.nullcontext(),
    )
    fake_stream = SimpleNamespace(cuda_stream=9, wait_stream=lambda o: None, synchronize=lambda: None)
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: alloc})
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {dev: fake_stream})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda d: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda d: fake_stream)
    monkeypatch.setattr(prefetch, "pin_modules", lambda mods, d, dt: (None, False))
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda b: "blk_sig")
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda b: None)
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda d=None: fake_stream)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: False, raising=False)

    # Case 1: Writable VBAR pageout clears ONLY _v_signature (without dropping _comfy_graph).
    layer.proj._v_signature = None
    core_calls = []
    prefetch.prefetch_queue_pop([None, layer, None], dev, layer, core=lambda: core_calls.append("core1"), enable_graph=True)
    assert replayed == []
    assert core_calls == ["core1"]

    # Case 2: set_dirty path bumps _layout_generation and calls invalidate_module_graphs.
    layer.proj._v_signature = "sig"
    layer._comfy_graph = {
        "graph": fake_graph,
        "signatures": ["blk_sig"],
        "layout_refs": prefetch._collect_layout_refs((layer,), owner=layer),
    }
    with prefetch.prefetch_ring_mutation_scope(dev, retire=True):
        layer.proj._v_signature = None
        layer.proj._layout_generation = getattr(layer.proj, "_layout_generation", 0) + 1
        prefetch.invalidate_module_graphs(layer.proj)
    assert not hasattr(layer, "_comfy_graph")
    prefetch.prefetch_queue_pop([None, layer, None], dev, layer, core=lambda: core_calls.append("core2"), enable_graph=True)
    assert replayed == []
    assert core_calls == ["core1", "core2"]


def test_live_tensor_residency_device_and_plan_fail_closed(monkeypatch):
    """_live_tensor rejects paged-out VBAR slots (_v_signature=None), meta tensors, and
    wrong-device tensors; _prefetch_ring_plan fails the entire plan closed rather than building
    partial KV credits."""
    from comfy.text_encoders.llama import FixedKVCache

    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    shared = FixedKVCache.shared(1, torch.device("cpu"))
    kv0 = FixedKVCache.zeros(1, 2, 16, 64, torch.device("cpu"), torch.bfloat16, shared)
    kv1 = FixedKVCache.zeros(1, 2, 16, 64, torch.device("cpu"), torch.bfloat16, shared)
    kv0.index = 4
    kv1.index = 4

    # 1. Meta tensor slices have non-zero storage offsets in PyTorch ([0, ...]) — must still be rejected!
    meta_kv = FixedKVCache.zeros(1, 4, 32, 64, torch.device("meta"), torch.bfloat16, shared)
    meta_kv.index = 4
    assert meta_kv.key[0, 1].data_ptr() != 0
    assert meta_kv._live_tensor("key") is None
    assert meta_kv.prefetch_regions(1) is None

    # 2. Paged-out WritableWeight retains _v_weight while clearing _v_signature -> must return None!
    slot_k = SimpleNamespace(_v="v", _v_weight=kv1.key, _v_signature=None, comfy_cast_weights=True)
    slot_v = SimpleNamespace(_v="v", _v_weight=kv1.value, _v_signature="sig", comfy_cast_weights=True)
    kv1.storage = {"key": slot_k, "value": slot_v}
    assert kv1._live_tensor("key") is None
    assert kv1.prefetch_regions(1) is None

    # 3. _prefetch_ring_plan must skip the ENTIRE plan when ANY credited cache lacks residency!
    class Layer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    layers = torch.nn.ModuleList([Layer(), Layer()])
    regions, kv_rows, kv_groups, credits = prefetch._prefetch_ring_plan(layers, [kv0, kv1], 1, device=torch.device("cpu"))
    assert regions is None and credits == 0

    # Once residency is restored (_v_signature non-None), both caches enter the plan cleanly.
    slot_k._v_signature = "sig"
    regions, kv_rows, kv_groups, credits = prefetch._prefetch_ring_plan(layers, [kv0, kv1], 1, device=torch.device("cpu"))
    assert regions is not None and credits == 1 and len(kv_groups) == 2

    # 4. Wrong device (CPU backing when planning for CUDA:0) fails the entire plan closed.
    assert kv0._live_tensor("key", device=torch.device("cuda", 0)) is None
    regions_bad, _, _, credits_bad = prefetch._prefetch_ring_plan(layers, [kv0, kv1], 1, device=torch.device("cuda", 0))
    assert regions_bad is None and credits_bad == 0


def test_kv_refresh_coalescing_rollback_and_skip_redundant_retire(monkeypatch):
    """Coalesce upward KV growth < 64 KiB, refresh immediately on
    >= 64 KiB growth or any decrease (speculative rollback), and skip redundant retire in refresh()
    when prefetch_ring_end() already retired the prior step."""
    dev = torch.device("cpu")
    events = []
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda *a: events.append("configure"), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda d: events.append("start"), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: events.append(("disable", sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: events.append(("retire", sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: events.append(("retire", sync)), raising=False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda d: (60 << 20, 16 << 20))
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)

    cur_size = [4096]

    class FakeKVCache:
        prefetch_credit = "kv"

        def prefetch_regions(self, seq_len, device=None):
            return [(0x10000, cur_size[0]), (0x20000, cur_size[0])]

    class Layer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    layers = torch.nn.ModuleList([Layer()])
    caches = [FakeKVCache()]
    tid = threading.get_ident()
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: SimpleNamespace(_comfy_active=True)})
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "_ACTIVE_PREFETCH_RING_ENDED", False)

    # Step 1 (seen), Step 2 (build + configure + start, NO extra refresh since initial sizes match!).
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    events.clear()
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert events == ["configure", "start"]
    prefetch.prefetch_ring_end(dev)
    assert prefetch._ACTIVE_PREFETCH_RING_ENDED is True

    # Step 3: +512 B (< 64 KiB) -> coalesced! Only start(), zero retire/configure!
    events.clear()
    cur_size[0] = 4096 + 512
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert events == ["start"]
    prefetch.prefetch_ring_end(dev)

    # Step 4: +64 KiB -> refreshes + configures, and skips redundant retire because prefetch_ring_end() ran!
    events.clear()
    cur_size[0] = 4096 + prefetch.PREFETCH_RING_KV_REFRESH_STEP
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert ("retire", False) not in events
    assert events == ["configure", "start"]
    assert layers._prefetch_ring.descriptors[0, 1].item() == 4096 + prefetch.PREFETCH_RING_KV_REFRESH_STEP

    # Step 5: Speculative rollback (decrease by 256 B) WITHOUT prior prefetch_ring_end -> refreshes
    # immediately AND issues stream-ordered retire before overwriting descriptors!
    events.clear()
    cur_size[0] -= 256
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert events == [("retire", False), "configure", "start"]
    assert layers._prefetch_ring.descriptors[0, 1].item() == 4096 + prefetch.PREFETCH_RING_KV_REFRESH_STEP - 256
    prefetch.ACTIVE_PREFETCH_RING = None
    prefetch.ACTIVE_PREFETCH_RING_OWNER = None
    prefetch.ACTIVE_PREFETCH_RING_STREAM = None
    prefetch._ACTIVE_PREFETCH_RING_ENDED = False


def test_dense_m1_zero_sync_no_redundant_disable_or_prop_query(monkeypatch):
    """Steady-state dense M=1 prefetch_ring_begin/end performs
    ZERO Event.synchronize(), ZERO get_device_properties() queries, and suppresses redundant
    back-to-back disable_prefetch_ring() calls while retaining single prefetch_ring_end()."""
    dev = torch.device("cuda", 0)
    tid = threading.get_ident()
    events = []
    prop_queries = []

    class FakeEv:
        def synchronize(self):
            events.append("ev_sync")

        def record(self, stream):
            events.append("ev_record")

    fake_pool = {
        "dev": [torch.zeros((8, 3), dtype=torch.int64), torch.zeros((8, 3), dtype=torch.int64)],
        "host": torch.zeros((2, 8, 3), dtype=torch.int64),
        "copied": [FakeEv(), FakeEv()],
        "capacity": 8,
    }
    monkeypatch.setattr(prefetch, "_PREFETCH_RING_POOLS", {dev: fake_pool})
    monkeypatch.setattr(prefetch, "_PREFETCH_RING_POOL_OWNER", {})
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "_ACTIVE_PREFETCH_RING_ENDED", False)
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: SimpleNamespace(_comfy_active=True)})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(prefetch.torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "current_stream", lambda d=None: SimpleNamespace(cuda_stream=1))
    monkeypatch.setattr(
        prefetch.torch.cuda,
        "get_device_properties",
        lambda d: prop_queries.append(d) or SimpleNamespace(L2_cache_size=96 << 20),
    )
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda *a: events.append("configure"), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda d: events.append("start"), raising=False)
    monkeypatch.setattr(
        prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: events.append(("disable", sync)), raising=False,
    )
    monkeypatch.setattr(
        prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: events.append(("retire", sync)), raising=False,
    )

    cur_size = [4096]
    kv_cache = SimpleNamespace(
        prefetch_credit="kv",
        prefetch_regions=lambda seq_len, device=None: [(0x20000, cur_size[0])],
    )

    class _FakeLayer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    layers = torch.nn.ModuleList([_FakeLayer()])
    caches = [kv_cache]

    # Warmup + build step.
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert prefetch.prefetch_ring_end(dev) is True
    # Redundant second prefetch_ring_end() MUST be suppressed!
    assert prefetch.prefetch_ring_end(dev) is False

    # Steady-state dense M=1 decode steps: ZERO ev_sync, ZERO get_device_properties, ZERO configure,
    # single start + single async disable per step, and redundant end() suppressed.
    events.clear()
    prop_queries.clear()
    for step in range(5):
        cur_size[0] = 4096 + step * 512
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        assert prefetch.prefetch_ring_end(dev) is True
        assert prefetch.prefetch_ring_end(dev) is False
    assert prop_queries == []
    assert "ev_sync" not in events
    assert "configure" not in events
    assert events == ["start", ("disable", False)] * 5

    prefetch.ACTIVE_PREFETCH_RING = None
    prefetch.ACTIVE_PREFETCH_RING_OWNER = None
    prefetch.ACTIVE_PREFETCH_RING_STREAM = None
    prefetch._ACTIVE_PREFETCH_RING_ENDED = False

    # Verify 128 MiB (112, 8) and 96 MiB (80, 8) L2 defaults (both table and device-property lookup)
    # and that _stop_prefetch_ring() skips no-op native retire when no ring or one-shot was launched
    # on `dev`, while still retiring when an issuer WAS used on `dev`.
    assert prefetch.PREFETCH_RING_LOOKAHEAD_MIB[128] == (112, 8)
    assert prefetch.PREFETCH_RING_LOOKAHEAD_MIB[96] == (80, 8)
    monkeypatch.delenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", raising=False)
    monkeypatch.setattr(
        prefetch.torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(L2_cache_size=128 << 20),
    )
    assert prefetch.prefetch_ring_lookahead(dev) == (112 << 20, 8 << 20)
    noop_retires = []
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ISSUER_USED_DEVICES", set())
    monkeypatch.setattr(
        prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: noop_retires.append((str(d), sync)), raising=False,
    )
    prefetch._stop_prefetch_ring(device=dev, retire=True)
    assert noop_retires == []
    with prefetch.graph_capture_scope(dev):
        pass
    assert noop_retires == []
    # Once `dev` has actually launched an issuer, explicit-device stop MUST retire it!
    prefetch._ISSUER_USED_DEVICES.add(dev)
    prefetch._stop_prefetch_ring(device=dev, retire=True)
    assert noop_retires == [("cuda:0", True)]
    assert dev not in prefetch._ISSUER_USED_DEVICES


def test_kv_stride_regions_parity_and_zero_view_steady_state(monkeypatch):
    """Exact byte-address parity between stride-computed prefetch_regions() and t[b, h].data_ptr()
    (including non-contiguous sliced views with non-zero storage_offset and custom strides),
    plus O(1) prefetch_region_state() fast path with 0 tensor view allocations on steady-state steps,
    base-pointer change invalidation, and >= 64 KiB refresh."""
    from comfy.text_encoders.llama import FixedKVCache, _kv_head_regions
    from comfy.text_encoders.muse_glimmer import MuseRingKV

    # 1. Exact byte-address parity on non-contiguous sliced views with non-zero storage_offset & custom strides.
    base_k = torch.empty((3, 10, 40, 64), dtype=torch.bfloat16)
    base_v = torch.empty((3, 10, 40, 64), dtype=torch.bfloat16)
    # Slice with non-zero storage_offset (1:, 2::2, 5:25, :) -> non-default stride(0), stride(1), stride(2), stride(-1)==1.
    key_view = base_k[1:, 2::2, 5:25, :]
    val_view = base_v[1:, 2::2, 5:25, :]
    assert key_view.storage_offset() > 0 and not key_view.is_contiguous()
    row_bytes = 8 * 64 * key_view.element_size()
    got = _kv_head_regions(key_view, val_view, row_bytes)
    expected = [
        (t[b, h].data_ptr(), row_bytes)
        for t in (key_view, val_view)
        for b in range(t.shape[0])
        for h in range(t.shape[1])
    ]
    assert got == expected

    # Verify FixedKVCache and MuseRingKV both match exact expected addresses, strides, shape & dtype.
    pos = torch.zeros(4, dtype=torch.long)
    seqlen = torch.zeros(1, dtype=torch.int32)
    expected_strides = (key_view.stride(), val_view.stride())
    expected_meta = (key_view.shape, val_view.shape, key_view.dtype, val_view.dtype)
    fk = FixedKVCache(key_view, val_view, 7, pos, seqlen, tracker={"step": None, "tree": None})
    assert fk.prefetch_regions(1) == expected
    assert fk.prefetch_region_state(1) == (
        key_view.data_ptr(), val_view.data_ptr(), len(expected), row_bytes, expected_strides, expected_meta,
    )

    mrk = MuseRingKV(key_view, val_view, 7, pos, seqlen, tracker={"step": None, "tree": None}, window=20)
    assert mrk.prefetch_regions(1) == expected
    assert mrk.prefetch_region_state(1) == (
        key_view.data_ptr(), val_view.data_ptr(), len(expected), row_bytes, expected_strides, expected_meta,
    )
    row_bytes_2 = 9 * 64 * key_view.element_size()
    assert mrk.prefetch_region_state(2) == (
        key_view.data_ptr(), val_view.data_ptr(), len(expected), row_bytes_2, expected_strides, expected_meta,
    )

    # Unsupported layouts fail closed (None): non-packed sequence stride, broadcast strides,
    # non-unit inner stride, and non-4D tensors never emit invalid packed byte extents.
    strided_k = base_k[1:, 2::2, 5:25:2, :]
    strided_v = base_v[1:, 2::2, 5:25:2, :]
    assert strided_k.stride(2) != strided_k.shape[3]
    assert _kv_head_regions(strided_k, strided_v, row_bytes, rows=8) is None
    bcast_seq = torch.zeros((1, 2, 1, 64), dtype=torch.bfloat16).expand((1, 2, 16, 64))
    assert bcast_seq.stride(2) == 0
    assert _kv_head_regions(bcast_seq, bcast_seq, row_bytes, rows=8) is None
    bcast_inner = torch.zeros((1, 2, 16, 1), dtype=torch.bfloat16).expand((1, 2, 16, 64))
    assert bcast_inner.stride(3) == 0
    assert _kv_head_regions(bcast_inner, bcast_inner, row_bytes, rows=8) is None
    non_unit_inner = base_k[:1, :2, :16, ::2]
    assert non_unit_inner.stride(3) != 1
    assert _kv_head_regions(non_unit_inner, non_unit_inner, 8 * 32 * 2, rows=8) is None
    flat_1d = torch.empty((64,), dtype=torch.bfloat16)
    assert _kv_head_regions(flat_1d, flat_1d, 128) is None

    # 2. Steady-state prefetch_ring_begin() uses prefetch_region_state() with ZERO prefetch_regions() calls,
    # ZERO t[b, h] tensor views, triggers refresh on >= 64 KiB growth, and invalidates on base-pointer change.
    dev = torch.device("cpu")
    tid = threading.get_ident()
    events = []
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "_ACTIVE_PREFETCH_RING_ENDED", False)
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ISSUER_USED_DEVICES", set())
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: SimpleNamespace(_comfy_active=True)})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda d: (44 << 20, 10 << 20))
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda *a: events.append("configure"), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda d: events.append("start"), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: events.append(("disable", sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: events.append(("retire", sync)), raising=False)

    k_buf = torch.zeros((1, 4, 1024, 128), dtype=torch.bfloat16)
    v_buf = torch.zeros((1, 4, 1024, 128), dtype=torch.bfloat16)
    kv = FixedKVCache(k_buf, v_buf, 16, pos, seqlen, tracker={"step": None, "tree": None})
    region_calls = [0]
    orig_prefetch_regions = kv.prefetch_regions

    def _counting_regions(sl, device=None):
        region_calls[0] += 1
        return orig_prefetch_regions(sl, device=device)

    kv.prefetch_regions = _counting_regions

    class _KVLayer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    layers = torch.nn.ModuleList([_KVLayer()])
    caches = [kv]

    # Warmup + build step (calls prefetch_regions once during _prefetch_ring_plan).
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert region_calls[0] == 1
    prefetch.prefetch_ring_end(dev)

    # Steady-state growth below 64 KiB (16 -> 20 rows = +1024 B): ZERO prefetch_regions() calls, ZERO configure!
    events.clear()
    region_calls[0] = 0
    for step_idx in range(17, 21):
        kv.index = step_idx
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        prefetch.prefetch_ring_end(dev)
    assert region_calls[0] == 0
    assert events == ["start", ("disable", False)] * 4

    # Growth >= 64 KiB (+256 rows = +65536 B): triggers refresh + configure STILL with ZERO prefetch_regions() calls!
    events.clear()
    kv.index = 16 + 256
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert region_calls[0] == 0
    assert events == ["configure", "start"]
    assert layers._prefetch_ring.descriptors[0, 1].item() == (16 + 256 + 1) * 128 * 2

    # Same-pointer stride/layout view change invalidates immediately.
    gen_before = prefetch.PREFETCH_RING_GENERATION
    kv.key = k_buf.as_strided((1, 4, 512, 128), (k_buf.stride(0), k_buf.stride(1), k_buf.stride(2) * 2, 1))
    assert kv.key.data_ptr() == k_buf.data_ptr()
    events.clear()
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert "start" not in events

    # Rebuild on original buffer, then test base-pointer relocation (new KV buffer allocated).
    kv.key = k_buf
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    gen_before = prefetch.PREFETCH_RING_GENERATION
    kv.key = torch.zeros_like(k_buf)
    events.clear()
    prefetch.prefetch_ring_begin(layers, dev, 1, caches)
    assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert "start" not in events

    # 3. Mixed LinearKV (GatedDeltaNet) + FixedKVCache list hits the exact same O(1) fast path
    # with ZERO prefetch_regions() calls on steady-state steps and fails closed on LinearKV OR FixedKVCache relocation!
    from comfy.text_encoders.qwen35 import LinearKV

    conv_buf = torch.zeros((1, 8, 4), dtype=torch.bfloat16)
    rec_buf = torch.zeros((1, 4, 32, 32), dtype=torch.float32)
    ctl_buf = torch.zeros((16,), dtype=torch.int32)
    lin_kv = LinearKV(conv_buf, rec_buf, 16, pos, seqlen, ctl=ctl_buf)
    assert lin_kv.prefetch_region_state(1) == (
        rec_buf.data_ptr(), 0, 1, rec_buf.numel() * rec_buf.element_size(), rec_buf.stride(),
        (rec_buf.shape, rec_buf.dtype),
    )
    assert LinearKV(conv_buf, rec_buf, 16, pos, seqlen, ctl=None).prefetch_region_state(1) == ()

    fk_mixed = FixedKVCache(k_buf, v_buf, 16, pos, seqlen, tracker={"step": None, "tree": None})
    mixed_calls = [0, 0]
    orig_lin_regions = lin_kv.prefetch_regions
    orig_fk_regions = fk_mixed.prefetch_regions
    lin_kv.prefetch_regions = lambda sl, device=None: (mixed_calls.__setitem__(0, mixed_calls[0] + 1) or orig_lin_regions(sl, device=device))
    fk_mixed.prefetch_regions = lambda sl, device=None: (mixed_calls.__setitem__(1, mixed_calls[1] + 1) or orig_fk_regions(sl, device=device))

    mixed_layers = torch.nn.ModuleList([_KVLayer(), _KVLayer()])
    mixed_caches = [lin_kv, fk_mixed]
    prefetch.prefetch_ring_begin(mixed_layers, dev, 1, mixed_caches)
    prefetch.prefetch_ring_begin(mixed_layers, dev, 1, mixed_caches)
    assert mixed_calls == [1, 1]
    assert all(sig is not None for sig in mixed_layers._prefetch_ring._kv_base_sigs)
    assert len(mixed_layers._prefetch_ring._static_cache_sigs) == 1
    prefetch.prefetch_ring_end(dev)

    mixed_calls[:] = [0, 0]
    events.clear()
    for step_idx in range(17, 21):
        lin_kv.index = step_idx
        fk_mixed.index = step_idx
        prefetch.prefetch_ring_begin(mixed_layers, dev, 1, mixed_caches)
        prefetch.prefetch_ring_end(dev)
    assert mixed_calls == [0, 0]
    assert events == ["start", ("disable", False)] * 4

    # Relocating LinearKV recurrent state (CREDIT_DELTA) invalidates immediately!
    gen_before = prefetch.PREFETCH_RING_GENERATION
    lin_kv.value = torch.zeros_like(rec_buf)
    events.clear()
    prefetch.prefetch_ring_begin(mixed_layers, dev, 1, mixed_caches)
    assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert "start" not in events

    # Rebuild mixed ring, then confirm FixedKVCache key relocation also invalidates immediately!
    prefetch.prefetch_ring_begin(mixed_layers, dev, 1, mixed_caches)
    prefetch.prefetch_ring_begin(mixed_layers, dev, 1, mixed_caches)
    gen_before = prefetch.PREFETCH_RING_GENERATION
    fk_mixed.key = torch.zeros_like(k_buf)
    events.clear()
    prefetch.prefetch_ring_begin(mixed_layers, dev, 1, mixed_caches)
    assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert "start" not in events


def test_prefetch_ring_cache_replacement_and_metadata_mismatch_invalidate(monkeypatch):
    """Replacing static or KV caches with None or incompatible objects invalidates cleanly with
    no AttributeError; shape/dtype metadata changes with identical (kptr, vptr, nreg, strides)
    also trigger clean invalidation."""
    from comfy.text_encoders.llama import FixedKVCache
    from comfy.text_encoders.qwen35 import LinearKV

    dev = torch.device("cpu")
    tid = threading.get_ident()
    events = []
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "_ACTIVE_PREFETCH_RING_ENDED", False)
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ISSUER_USED_DEVICES", set())
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: SimpleNamespace(_comfy_active=True)})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda d: (44 << 20, 10 << 20))
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda *a: events.append("configure"), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda d: events.append("start"), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: events.append(("disable", sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: events.append(("retire", sync)), raising=False)

    pos = torch.zeros(4, dtype=torch.long)
    seqlen = torch.zeros(1, dtype=torch.int32)
    conv_buf = torch.zeros((1, 8, 4), dtype=torch.bfloat16)
    rec_buf = torch.zeros((1, 4, 32, 32), dtype=torch.float32)
    ctl_buf = torch.zeros((16,), dtype=torch.int32)
    k_buf = torch.zeros((1, 4, 64, 128), dtype=torch.bfloat16)
    v_buf = torch.zeros((1, 4, 64, 128), dtype=torch.bfloat16)

    class _Layer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    def _build_mixed():
        lin = LinearKV(conv_buf, rec_buf, 16, pos, seqlen, ctl=ctl_buf)
        fk = FixedKVCache(k_buf, v_buf, 16, pos, seqlen, tracker={"step": None, "tree": None})
        layers = torch.nn.ModuleList([_Layer(), _Layer()])
        caches = [lin, fk]
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        assert prefetch.ACTIVE_PREFETCH_RING is not None
        return layers, caches

    # 1. Replacing LinearKV (static_sigs) with None or an object lacking prefetch_region_state.
    for replacement in (None, object()):
        layers, caches = _build_mixed()
        gen_before = prefetch.PREFETCH_RING_GENERATION
        events.clear()
        caches[0] = replacement
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1
        assert prefetch.ACTIVE_PREFETCH_RING is None
        assert ("disable", True) in events
        assert "start" not in events

    # 2. Replacing FixedKVCache (ring.kv_groups) with None or an object lacking prefetch_region_state.
    for replacement in (None, object()):
        layers, caches = _build_mixed()
        gen_before = prefetch.PREFETCH_RING_GENERATION
        events.clear()
        caches[1] = replacement
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1
        assert prefetch.ACTIVE_PREFETCH_RING is None
        assert ("disable", True) in events
        assert "start" not in events

    # 3. Shape or dtype mismatch with identical (kptr, vptr, nreg, strides) invalidates cleanly.
    meta_state = [((1, 4, 64, 128), (1, 4, 64, 128), torch.bfloat16, torch.bfloat16)]

    class _MockKVCache:
        prefetch_credit = "kv"

        def prefetch_regions(self, sl, device=None):
            return [(0x10000, 4096), (0x20000, 4096)]

        def prefetch_region_state(self, sl, device=None):
            return (0x10000, 0x20000, 2, 4096, ((1, 1, 128, 1), (1, 1, 128, 1)), meta_state[0])

    for mutated_meta in (
        ((1, 4, 32, 128), (1, 4, 64, 128), torch.bfloat16, torch.bfloat16),
        ((1, 4, 64, 128), (1, 4, 64, 128), torch.float16, torch.bfloat16),
    ):
        meta_state[0] = ((1, 4, 64, 128), (1, 4, 64, 128), torch.bfloat16, torch.bfloat16)
        layers = torch.nn.ModuleList([_Layer()])
        caches = [_MockKVCache()]
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        assert prefetch.ACTIVE_PREFETCH_RING is not None
        gen_before = prefetch.PREFETCH_RING_GENERATION
        events.clear()
        meta_state[0] = mutated_meta
        prefetch.prefetch_ring_begin(layers, dev, 1, caches)
        assert prefetch.PREFETCH_RING_GENERATION == gen_before + 1
        assert prefetch.ACTIVE_PREFETCH_RING is None
        assert ("disable", True) in events
        assert "start" not in events


def test_unsupported_kv_and_linear_layouts_fail_closed_in_plan_and_begin(monkeypatch):
    """Broadcast KV, strided sequence, non-unit inner stride, 1D tensor, and non-contiguous
    LinearKV state all fail closed (None) from prefetch_regions()/prefetch_region_state() and
    cause _prefetch_ring_plan() / prefetch_ring_begin() to skip safely."""
    from comfy.text_encoders.llama import FixedKVCache
    from comfy.text_encoders.muse_glimmer import MuseRingKV
    from comfy.text_encoders.qwen35 import LinearKV

    dev = torch.device("cpu")
    tid = threading.get_ident()
    events = []
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(prefetch, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(prefetch, "_ACTIVE_PREFETCH_RING_ENDED", False)
    monkeypatch.setattr(prefetch, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(prefetch, "_ISSUER_USED_DEVICES", set())
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {tid: SimpleNamespace(_comfy_active=True)})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch, "prefetch_ring_lookahead", lambda d: (44 << 20, 10 << 20))
    monkeypatch.setattr(prefetch.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(prefetch.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(prefetch.ck, "configure_prefetch_ring", lambda *a: events.append("configure"), raising=False)
    monkeypatch.setattr(prefetch.ck, "start_prefetch_ring", lambda d: events.append("start"), raising=False)
    monkeypatch.setattr(prefetch.ck, "disable_prefetch_ring", lambda d, sync=False: events.append(("disable", sync)), raising=False)
    monkeypatch.setattr(prefetch.ck, "retire_prefetch_ring", lambda d, sync=True: events.append(("retire", sync)), raising=False)

    pos = torch.zeros(4, dtype=torch.long)
    seqlen = torch.zeros(1, dtype=torch.int32)
    base = torch.zeros((1, 2, 32, 64), dtype=torch.bfloat16)

    bad_tensors = [
        base[:, :, :1, :].expand((1, 2, 32, 64)),  # broadcast stride(2)==0
        base[:, :, :, :1].expand((1, 2, 32, 64)),  # broadcast stride(3)==0
        base[:, :, ::2, :],                         # strided sequence stride(2)!=head_dim
        base[:, :, :16, ::2],                       # non-unit inner stride(3)!=1
        torch.zeros((64,), dtype=torch.bfloat16),   # 1D non-4D tensor
    ]

    class _Layer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    for bad_t in bad_tensors:
        for cache in (
            FixedKVCache(bad_t, bad_t, 8, pos, seqlen, tracker={"step": None, "tree": None}),
            MuseRingKV(bad_t, bad_t, 8, pos, seqlen, tracker={"step": None, "tree": None}, window=16),
        ):
            assert cache.prefetch_regions(1, device=dev) is None
            assert cache.prefetch_region_state(1, device=dev) is None
            regions, _, _, credits = prefetch._prefetch_ring_plan([_Layer()], [cache], 1, device=dev)
            assert regions is None and credits == 0
            layers = torch.nn.ModuleList([_Layer()])
            events.clear()
            prefetch.prefetch_ring_begin(layers, dev, 1, [cache])
            prefetch.prefetch_ring_begin(layers, dev, 1, [cache])
            assert prefetch.ACTIVE_PREFETCH_RING is None
            assert "configure" not in events and "start" not in events

    # Out-of-bounds value capacity (rows > value.shape[2]) also fails closed.
    short_v = torch.zeros((1, 2, 4, 64), dtype=torch.bfloat16)
    oob_kv = FixedKVCache(base, short_v, 8, pos, seqlen, tracker={"step": None, "tree": None})
    assert oob_kv.prefetch_regions(1, device=dev) is None
    assert oob_kv.prefetch_region_state(1, device=dev) is None

    # Non-contiguous LinearKV recurrent state also fails closed in both methods, plan, and begin.
    conv_buf = torch.zeros((1, 8, 4), dtype=torch.bfloat16)
    non_contig_rec = torch.zeros((1, 4, 32, 32), dtype=torch.float32).transpose(2, 3)
    assert not non_contig_rec.is_contiguous()
    ctl_buf = torch.zeros((16,), dtype=torch.int32)
    bad_lin = LinearKV(conv_buf, non_contig_rec, 8, pos, seqlen, ctl=ctl_buf)
    assert bad_lin.prefetch_regions(1, device=dev) is None
    assert bad_lin.prefetch_region_state(1, device=dev) is None
    regions, _, _, credits = prefetch._prefetch_ring_plan([_Layer()], [bad_lin], 1, device=dev)
    assert regions is None and credits == 0
    layers = torch.nn.ModuleList([_Layer()])
    events.clear()
    prefetch.prefetch_ring_begin(layers, dev, 1, [bad_lin])
    prefetch.prefetch_ring_begin(layers, dev, 1, [bad_lin])
    assert prefetch.ACTIVE_PREFETCH_RING is None
    assert "configure" not in events and "start" not in events


def test_kv_pair_row_width_and_row_bytes_fail_closed():
    """Mismatched key/value head width, mismatched key/value dtype/element_size, and oversized
    (or negative) explicit row_bytes fail closed (None) across _kv_head_regions(), FixedKVCache,
    and MuseRingKV."""
    from comfy.text_encoders.llama import FixedKVCache, _kv_head_regions
    from comfy.text_encoders.muse_glimmer import MuseRingKV

    dev = torch.device("cpu")
    pos = torch.zeros(4, dtype=torch.long)
    seqlen = torch.zeros(1, dtype=torch.int32)

    # 1. Mismatched key/value head width (bf16 (1, 1, 2, 128) vs (1, 1, 2, 64), both orientations).
    wide_bf16 = torch.zeros((1, 1, 2, 128), dtype=torch.bfloat16)
    narrow_bf16 = torch.zeros((1, 1, 2, 64), dtype=torch.bfloat16)

    # 2. Mismatched key/value dtype/element_size (float32 vs bfloat16 with identical (1, 1, 2, 64)).
    fp32_64 = torch.zeros((1, 1, 2, 64), dtype=torch.float32)
    bf16_64 = torch.zeros((1, 1, 2, 64), dtype=torch.bfloat16)

    mismatched_pairs = [
        (wide_bf16, narrow_bf16),
        (narrow_bf16, wide_bf16),
        (fp32_64, bf16_64),
        (bf16_64, fp32_64),
    ]
    for k, v in mismatched_pairs:
        row_bytes = 2 * k.shape[3] * k.element_size()
        assert _kv_head_regions(k, v, row_bytes) is None
        assert _kv_head_regions(k, v, row_bytes, rows=2) is None
        assert _kv_head_regions(k, v, k.shape[3] * k.element_size(), rows=1) is None
        for cache in (
            FixedKVCache(k, v, 1, pos, seqlen, tracker={"step": None, "tree": None}),
            MuseRingKV(k, v, 1, pos, seqlen, tracker={"step": None, "tree": None}, window=2),
        ):
            assert cache.prefetch_regions(1, device=dev) is None
            assert cache.prefetch_region_state(1, device=dev) is None

    # 3. Oversized (or negative) explicit row_bytes in _kv_head_regions() fails closed,
    # while exact capacity boundary succeeds.
    k_ok = torch.zeros((1, 1, 2, 64), dtype=torch.bfloat16)
    v_ok = torch.zeros((1, 1, 2, 64), dtype=torch.bfloat16)
    max_bytes_2 = 2 * 64 * k_ok.element_size()
    max_bytes_1 = 1 * 64 * k_ok.element_size()
    assert _kv_head_regions(k_ok, v_ok, max_bytes_2) is not None
    assert _kv_head_regions(k_ok, v_ok, max_bytes_2 + 1) is None
    assert _kv_head_regions(k_ok, v_ok, max_bytes_1, rows=1) is not None
    assert _kv_head_regions(k_ok, v_ok, max_bytes_1 + 1, rows=1) is None
    assert _kv_head_regions(k_ok, v_ok, -1, rows=1) is None
