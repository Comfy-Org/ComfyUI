"""Bounded prefetch queue and interleaved VBAR priority."""
import pytest
import torch

import comfy.model_management as mm
import comfy.model_prefetch as mp
import comfy.ops
import comfy.pinned_memory
import comfy_aimdo.model_vbar
import comfy_aimdo.torch


class _FakeEvent:
    def __init__(self, stream_id, seq):
        self.stream_id = stream_id
        self.seq = seq


class _FakeStream:
    def __init__(self, sid):
        self.sid = sid
        self.waits = []
        self.seq = 0

    def record_event(self):
        self.seq += 1
        return _FakeEvent(self.sid, self.seq)

    def wait_stream(self, other):
        self.waits.append(("wait_stream", other))

    def wait_event(self, ev):
        self.waits.append(("wait_event", ev.stream_id, ev.seq))


class _FakeBlock(torch.nn.Module):
    def __init__(self, idx, offloaded=False):
        super().__init__()
        self.idx = idx
        self.offloaded = offloaded
        self._v = ("fake_vbar", idx * 1024, 1024)


def test_interleave_units_balances_triples():
    layers = list(range(9))
    assert mp.interleave_units(layers, group_size=3) == [0, 3, 6, 1, 4, 7, 2, 5, 8]
    # Non-multiple of 3 (e.g. 52 layers) preserves all items with 3rd of each triple last
    l52 = list(range(52))
    out = mp.interleave_units(l52, group_size=3)
    assert len(out) == 52 and sorted(out) == l52
    # Bottom 17 items (first 33% evicted) are exactly 2, 5, 8, ..., 50
    assert out[-17:] == list(range(2, 52, 3))
    assert mp.interleave_units(layers, group_size=1) == layers


def test_prefetch_depth_defaults_to_single_block():
    assert mp.get_prefetch_depth(None) == 1
    assert mp.get_prefetch_depth({}) == 1
    assert mp.get_prefetch_depth({"prefetch_depth": 3}) == 3


def test_bounded_prefetch_3x_overlap_cap_and_cleanup(monkeypatch):
    # Pattern: R, R, O, R, R, O (33% offloaded)
    blocks = [_FakeBlock(i, offloaded=(i % 3 == 2)) for i in range(6)]
    cur_stream = _FakeStream("cur")
    off_streams = [_FakeStream("S0"), _FakeStream("S1")]
    stream_idx = [0]

    events_log = []
    live_pins = set()
    max_live_pins = [0]
    block_streams = {}
    max_live_offloaded = [0]

    def _make_get_offload_stream():
        def _get(device):
            s = off_streams[stream_idx[0] % len(off_streams)]
            stream_idx[0] += 1
            return s
        return _get

    def fake_start_pin(comfy_modules, device, dtype=None, get_stream=None):
        blk = comfy_modules[0]
        live_pins.add(blk.idx)
        max_live_pins[0] = max(max_live_pins[0], len(live_pins))
        if blk.offloaded:
            s = get_stream()
            assert s.sid not in block_streams.values(), f"cast buffer collision on {s.sid}!"
            block_streams[blk.idx] = s.sid
            max_live_offloaded[0] = max(max_live_offloaded[0], len(block_streams))
            ev = s.record_event()
            events_log.append(("start_h2d", blk.idx, s.sid))
            return s, ev, False
        events_log.append(("pin_res", blk.idx))
        return None, None, True

    def fake_finish_pin(comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted):
        blk = comfy_modules[0]
        if ready_event is not None:
            cur_stream.wait_event(ready_event)
            events_log.append(("wait_h2d", blk.idx, ready_event.stream_id))
        return offload_stream, fully_faulted

    def fake_cleanup(mod, comfy_modules):
        for s in comfy_modules:
            live_pins.discard(s.idx)
            block_streams.pop(s.idx, None)
        events_log.append(("unpin", mod.idx))

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda d: False)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda d: True)
    monkeypatch.setattr(mm, "current_stream", lambda d: cur_stream)
    monkeypatch.setattr(mm, "get_offload_stream", _make_get_offload_stream())
    monkeypatch.setattr(mm, "sync_stream", lambda d, s: cur_stream.wait_stream(s) if s is not None else None)
    monkeypatch.setattr(mp, "start_pin_modules", fake_start_pin)
    monkeypatch.setattr(mp, "finish_pin_modules", fake_finish_pin)
    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup)
    monkeypatch.setattr(mp, "PREFETCH_QUEUES", [])

    q = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})
    assert isinstance(q, mp._PrefetchQueue)

    for blk in blocks:
        def core(b=blk):
            events_log.append(("core", b.idx))
        mp.prefetch_queue_pop(q, torch.device("cpu"), blk, torch.bfloat16, core=core)
    mp.prefetch_queue_pop(q, torch.device("cpu"), None)

    # Hard ceiling of 3 pinned blocks simultaneously
    assert max_live_pins[0] == 3
    assert max_live_offloaded[0] <= 2
    assert len(live_pins) == 0
    assert len(block_streams) == 0
    # L2 H2D must have started BEFORE L0's core() ran!
    idx_start_h2d_2 = events_log.index(("start_h2d", 2, "S0"))
    idx_core_0 = events_log.index(("core", 0))
    idx_wait_h2d_2 = events_log.index(("wait_h2d", 2, "S0"))
    idx_core_1 = events_log.index(("core", 1))
    assert idx_start_h2d_2 < idx_core_0 < idx_core_1 < idx_wait_h2d_2

    # L5 H2D must have started BEFORE L3's core() ran!
    idx_start_h2d_5 = events_log.index(("start_h2d", 5, "S1"))
    idx_core_3 = events_log.index(("core", 3))
    assert idx_start_h2d_5 < idx_core_3


@pytest.mark.parametrize("num_streams", [1, 2])
def test_bounded_prefetch_all_offloaded_respects_stream_cap(monkeypatch, num_streams):
    blocks = [_FakeBlock(i, offloaded=True) for i in range(6)]
    cur_stream = _FakeStream("cur")
    off_streams = [_FakeStream(f"S{i}") for i in range(num_streams)]
    stream_idx = [0]

    live_pins = set()
    max_live_pins = [0]
    block_streams = {}
    max_live_offloaded = [0]
    executed = []

    def fake_get_offload_stream(device):
        s = off_streams[stream_idx[0] % num_streams]
        stream_idx[0] += 1
        return s

    def fake_start_pin(comfy_modules, device, dtype=None, get_stream=None):
        blk = comfy_modules[0]
        live_pins.add(blk.idx)
        max_live_pins[0] = max(max_live_pins[0], len(live_pins))
        s = get_stream()
        assert s.sid not in block_streams.values(), f"cast buffer collision on {s.sid}!"
        block_streams[blk.idx] = s.sid
        max_live_offloaded[0] = max(max_live_offloaded[0], len(block_streams))
        return s, s.record_event(), False

    def fake_finish_pin(comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted):
        if ready_event is not None:
            cur_stream.wait_event(ready_event)
        return offload_stream, fully_faulted

    def fake_cleanup(mod, comfy_modules):
        for s in comfy_modules:
            live_pins.discard(s.idx)
            block_streams.pop(s.idx, None)

    monkeypatch.setattr(mm, "NUM_STREAMS", num_streams)
    monkeypatch.setattr(mm, "is_device_cpu", lambda d: False)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda d: True)
    monkeypatch.setattr(mm, "current_stream", lambda d: cur_stream)
    monkeypatch.setattr(mm, "get_offload_stream", fake_get_offload_stream)
    monkeypatch.setattr(mm, "sync_stream", lambda d, s: cur_stream.wait_stream(s) if s is not None else None)
    monkeypatch.setattr(mp, "start_pin_modules", fake_start_pin)
    monkeypatch.setattr(mp, "finish_pin_modules", fake_finish_pin)
    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup)
    monkeypatch.setattr(mp, "PREFETCH_QUEUES", [])

    q = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})
    for blk in blocks:
        mp.prefetch_queue_pop(q, torch.device("cpu"), blk, torch.bfloat16, core=lambda b=blk: executed.append(b.idx))
    mp.prefetch_queue_pop(q, torch.device("cpu"), None)

    assert executed == [0, 1, 2, 3, 4, 5]
    assert max_live_offloaded[0] == num_streams
    assert max_live_pins[0] <= 3
    assert not live_pins
    assert not block_streams
    assert len(q.live_streams) == 0


def test_bounded_prefetch_exception_cleans_all_pinned(monkeypatch):
    blocks = [_FakeBlock(i, offloaded=(i == 2)) for i in range(5)]
    cleaned = []

    def fake_start_pin(comfy_modules, device, dtype=None, get_stream=None):
        return None, None, True

    def fake_finish_pin(comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted):
        return offload_stream, fully_faulted

    def fake_cleanup(mod, comfy_modules):
        cleaned.extend(s.idx for s in comfy_modules)

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda d: False)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda d: True)
    monkeypatch.setattr(mm, "current_stream", lambda d: None)
    monkeypatch.setattr(mp, "start_pin_modules", fake_start_pin)
    monkeypatch.setattr(mp, "finish_pin_modules", fake_finish_pin)
    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup)
    monkeypatch.setattr(mp, "PREFETCH_QUEUES", [])

    q = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})

    def boom():
        raise RuntimeError("boom in L0")

    with pytest.raises(RuntimeError, match="boom in L0"):
        mp.prefetch_queue_pop(q, torch.device("cpu"), blocks[0], torch.bfloat16, core=boom)

    # All 3 blocks (0, 1, 2) were pinned before boom; cleanup_prefetch_queues must release all 3!
    mp.cleanup_prefetch_queues()
    assert sorted(cleaned) == [0, 1, 2]
    assert mp.PREFETCH_QUEUES == []


def test_bounded_prefetch_partial_pin_failure_cleans_all_pinned(monkeypatch):
    blocks = [_FakeBlock(i, offloaded=(i == 0)) for i in range(5)]
    stream = _FakeStream("S0")
    cleaned = []

    def fake_start_pin(comfy_modules, device, dtype=None, get_stream=None):
        blk = comfy_modules[0]
        if blk.idx == 2:
            raise RuntimeError("pin failed on L2")
        if blk.offloaded:
            s = get_stream()
            return s, s.record_event(), False
        return None, None, True

    def fake_cleanup(mod, comfy_modules):
        cleaned.extend(s.idx for s in comfy_modules)

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda d: False)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda d: True)
    monkeypatch.setattr(mm, "current_stream", lambda d: _FakeStream("cur"))
    monkeypatch.setattr(mm, "get_offload_stream", lambda d: stream)
    monkeypatch.setattr(mm, "sync_stream", lambda d, s: None)
    monkeypatch.setattr(mp, "start_pin_modules", fake_start_pin)
    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup)
    monkeypatch.setattr(mp, "PREFETCH_QUEUES", [])

    q = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})
    with pytest.raises(RuntimeError, match="pin failed on L2"):
        mp.prefetch_queue_pop(q, torch.device("cpu"), blocks[0], torch.bfloat16, core=lambda: None)

    # L0 (active), L1 (pinned), and partially pinned L2 must all be cleaned up.
    mp.cleanup_prefetch_queues()
    assert sorted(cleaned) == [0, 1, 2]
    assert mp.PREFETCH_QUEUES == []


def test_bounded_prefetch_cleanup_failure_drains_remaining(monkeypatch):
    blocks = [_FakeBlock(i, offloaded=(i in (0, 2))) for i in range(4)]
    streams = {0: _FakeStream("S0"), 2: _FakeStream("S1")}
    cur_stream = _FakeStream("cur")
    cleaned = []

    stream_iter = iter([streams[0], streams[2]])

    def fake_start_pin(comfy_modules, device, dtype=None, get_stream=None):
        blk = comfy_modules[0]
        if blk.idx in streams:
            s = get_stream()
            return s, s.record_event(), False
        return None, None, True

    def fake_finish_pin(comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted):
        return offload_stream, fully_faulted

    def fake_cleanup(mod, comfy_modules):
        cleaned.extend(s.idx for s in comfy_modules)
        if mod.idx == 0:
            raise RuntimeError("cleanup boom on L0")

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda d: False)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda d: True)
    monkeypatch.setattr(mm, "current_stream", lambda d: cur_stream)
    monkeypatch.setattr(mm, "get_offload_stream", lambda d: next(stream_iter))
    monkeypatch.setattr(mm, "sync_stream", lambda d, s: None)
    monkeypatch.setattr(mp, "start_pin_modules", fake_start_pin)
    monkeypatch.setattr(mp, "finish_pin_modules", fake_finish_pin)
    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup)
    monkeypatch.setattr(mp, "PREFETCH_QUEUES", [])

    # First check tail pop drains all pinned entries even when active cleanup fails.
    q = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})
    mp.prefetch_queue_pop(q, torch.device("cpu"), blocks[0], torch.bfloat16, core=lambda: None)
    with pytest.raises(RuntimeError, match="cleanup boom on L0"):
        mp.prefetch_queue_pop(q, torch.device("cpu"), None)
    # Active L0 failed before tail loop, so L1 and L2 (offloaded) remain in q.pinned until cleanup_prefetch_queues.
    assert len(q.live_streams) == 1
    assert sorted(cleaned) == [0]
    mp.cleanup_prefetch_queues()
    assert len(q.live_streams) == 0
    assert sorted(cleaned) == [0, 1, 2]

    # Now check tail pop itself drains L2 even when L1 fails.
    cleaned.clear()
    stream_iter = iter([streams[0], streams[2]])

    def fake_cleanup_l1(mod, comfy_modules):
        cleaned.extend(s.idx for s in comfy_modules)
        if mod.idx == 1:
            raise RuntimeError("cleanup boom on L1")

    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup_l1)
    q2 = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})
    mp.prefetch_queue_pop(q2, torch.device("cpu"), blocks[0], torch.bfloat16, core=lambda: None)
    with pytest.raises(RuntimeError, match="cleanup boom on L1"):
        mp.prefetch_queue_pop(q2, torch.device("cpu"), None)
    assert sorted(cleaned) == [0, 1, 2]
    assert len(q2.live_streams) == 0


def test_cast_modules_with_vbar_get_stream_skips_largest_weight_rotation(monkeypatch):
    class _FakeCastBuffer:
        def size(self):
            return 0  # smaller than required_size so check_largest would rotate without get_stream

        def get(self, size, offset):
            return ("buf", size, offset)

    class _FakeLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32))
            self.bias = None
            self.weight_function = []
            self.bias_function = []
            self.weight_lowvram_function = None
            self.bias_lowvram_function = None
            self._v = ("fake_vbar", 0, 64)
            self._v_signature = ("old",)
            self._combined_linear = None
            self._pin_state = {"fast_disk": False}

    mod = _FakeLinear()
    s0, s1 = _FakeStream("S0"), _FakeStream("S1")
    mm_stream_calls = []
    caller_stream_calls = []

    def fake_mm_get_stream(device):
        s = s0 if len(mm_stream_calls) == 0 else s1
        mm_stream_calls.append(s)
        return s

    def fake_caller_get_stream():
        caller_stream_calls.append(s0)
        return s0

    monkeypatch.setattr(mm, "LARGEST_AIMDO_CASTED_WEIGHT", (mod, 1))
    monkeypatch.setattr(mm, "get_offload_stream", fake_mm_get_stream)
    monkeypatch.setattr(mm, "get_aimdo_cast_buffer", lambda s, d: _FakeCastBuffer())
    monkeypatch.setattr(mm, "cast_to_gathered", lambda *a, **kw: None)
    monkeypatch.setattr(comfy.pinned_memory, "get_pin", lambda *a, **kw: None)
    monkeypatch.setattr(comfy.pinned_memory, "pin_memory", lambda *a, **kw: None)
    monkeypatch.setattr(comfy_aimdo.model_vbar, "vbar_fault", lambda v: None)
    monkeypatch.setattr(comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(comfy_aimdo.torch, "aimdo_to_tensor", lambda v, d: torch.empty(64, dtype=torch.uint8))

    # Bounded prefetch path: get_stream is called once; mm.get_offload_stream is never called (no rotation to S1).
    out_stream, _ = comfy.ops.cast_modules_with_vbar(
        [mod], None, torch.device("cpu"), None, True, return_faulted=True, get_stream=fake_caller_get_stream
    )
    assert out_stream is s0
    assert caller_stream_calls == [s0]
    assert mm_stream_calls == []

    # Default path (get_stream=None): unchanged — rotates onto a second stream (S1).
    out_stream_default, _ = comfy.ops.cast_modules_with_vbar(
        [mod], None, torch.device("cpu"), None, True, return_faulted=True
    )
    assert out_stream_default is s1
    assert mm_stream_calls == [s0, s1]


def test_bounded_prefetch_intervening_get_offload_stream_no_collision(monkeypatch):
    blocks = [_FakeBlock(i, offloaded=True) for i in range(4)]
    cur_stream = _FakeStream("cur")
    off_streams = [_FakeStream("S0"), _FakeStream("S1")]
    counter = [0]

    def rr_get_offload_stream(device):
        s = off_streams[counter[0] % len(off_streams)]
        counter[0] += 1
        return s

    live_by_block = {}
    cleaned = []

    def fake_start_pin(comfy_modules, device, dtype=None, get_stream=None):
        blk = comfy_modules[0]
        s = get_stream()
        # No two simultaneously live blocks may share a stream object.
        assert s not in live_by_block.values(), f"stream collision on {s.sid} for block {blk.idx}!"
        live_by_block[blk.idx] = s
        return s, s.record_event(), False

    def fake_finish_pin(comfy_modules, device, dtype, offload_stream, ready_event, fully_faulted):
        return offload_stream, fully_faulted

    def fake_cleanup(mod, comfy_modules):
        for b in comfy_modules:
            cleaned.append(b.idx)
            live_by_block.pop(b.idx, None)

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda d: False)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda d: True)
    monkeypatch.setattr(mm, "current_stream", lambda d: cur_stream)
    monkeypatch.setattr(mm, "get_offload_stream", rr_get_offload_stream)
    monkeypatch.setattr(mm, "sync_stream", lambda d, s: None)
    monkeypatch.setattr(mp, "start_pin_modules", fake_start_pin)
    monkeypatch.setattr(mp, "finish_pin_modules", fake_finish_pin)
    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup)
    monkeypatch.setattr(mp, "PREFETCH_QUEUES", [])

    q = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})

    # Prime block 0 on S0, then simulate an intervening caller advancing counter back to S0.
    mp.prefetch_queue_pop(
        q, torch.device("cpu"), blocks[0], torch.bfloat16,
        core=lambda: None,
    )
    assert live_by_block[0] is off_streams[0]
    assert live_by_block[1] is off_streams[1]

    # Advance round-robin counter and verify remaining pops never collide on live streams.
    assert mm.get_offload_stream(torch.device("cpu")) is off_streams[0]
    mp.prefetch_queue_pop(q, torch.device("cpu"), blocks[1], torch.bfloat16, core=lambda: None)
    mp.prefetch_queue_pop(q, torch.device("cpu"), blocks[2], torch.bfloat16, core=lambda: None)
    mp.prefetch_queue_pop(q, torch.device("cpu"), blocks[3], torch.bfloat16, core=lambda: None)
    mp.prefetch_queue_pop(q, torch.device("cpu"), None)
    assert len(q.live_streams) == 0
    assert sorted(cleaned) == [0, 1, 2, 3]

    # Now verify exhausted probes (get_offload_stream stuck returning already-live S0) break out cleanly.
    cleaned.clear()
    live_by_block.clear()
    stuck_calls = [0]

    def stuck_get_stream(device):
        stuck_calls[0] += 1
        return off_streams[0]

    monkeypatch.setattr(mm, "get_offload_stream", stuck_get_stream)
    q2 = mp.make_prefetch_queue(blocks[:2], torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})
    mp.prefetch_queue_pop(q2, torch.device("cpu"), blocks[0], torch.bfloat16, core=lambda: None)
    # Block 0 reserved S0; block 1 saw S0 on both probes, cleaned up its partial slot, and stayed unprimed.
    assert list(live_by_block.keys()) == [0]
    assert q2.next_idx == 1
    assert len(q2.pinned) == 0
    assert q2.live_streams == {off_streams[0]}
    # After block 0 drains, block 1 can acquire S0 and complete normally.
    # cleaned records: rollback cleanup of partial slot 1, drain of 0, final drain of 1.
    mp.prefetch_queue_pop(q2, torch.device("cpu"), blocks[1], torch.bfloat16, core=lambda: None)
    mp.prefetch_queue_pop(q2, torch.device("cpu"), None)
    assert len(q2.live_streams) == 0
    assert cleaned == [1, 0, 1]


def test_bounded_prefetch_exception_after_copy_syncs_reserved_stream_before_unpin(monkeypatch):
    blocks = [_FakeBlock(i, offloaded=True) for i in range(2)]
    cur_stream = _FakeStream("cur")
    reserved = _FakeStream("S0")
    events = []

    def fake_start_pin(comfy_modules, device, dtype=None, get_stream=None):
        s = get_stream()
        events.append(("copy_submitted", s.sid))
        raise RuntimeError("mid-copy failure after submission")

    def fake_sync_stream(device, stream):
        events.append(("sync_stream", stream.sid if stream is not None else None))

    def fake_cleanup(mod, comfy_modules):
        events.append(("unpin", mod.idx))

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda d: False)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda d: True)
    monkeypatch.setattr(mm, "current_stream", lambda d: cur_stream)
    monkeypatch.setattr(mm, "get_offload_stream", lambda d: reserved)
    monkeypatch.setattr(mm, "sync_stream", fake_sync_stream)
    monkeypatch.setattr(mp, "start_pin_modules", fake_start_pin)
    monkeypatch.setattr(mp, "cleanup_prefetched_modules", fake_cleanup)
    monkeypatch.setattr(mp, "PREFETCH_QUEUES", [])

    q = mp.make_prefetch_queue(blocks, torch.device("cpu"), {"prefetch_dynamic_vbars": True, "prefetch_depth": 3})
    with pytest.raises(RuntimeError, match="mid-copy failure after submission"):
        mp.prefetch_queue_pop(q, torch.device("cpu"), blocks[0], torch.bfloat16, core=lambda: None)

    assert q.live_streams == {reserved}
    mp.cleanup_prefetch_queues()

    assert q.live_streams == set()
    assert events == [
        ("copy_submitted", "S0"),
        ("sync_stream", "S0"),
        ("unpin", 0),
    ]
