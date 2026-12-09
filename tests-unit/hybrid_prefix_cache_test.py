"""CPU unit tests for comfy.hybrid_prefix_cache.

Runs under ``CUDA_VISIBLE_DEVICES=""`` and verifies:
  - 0-diff bit-exact snapshot & restore for GDN recurrent + conv + optional lazy WY banks
    + QSA paged KV + PLE conv & 2-token history
  - Deterministic ``namespace``-isolated blake2b keys (including arbitrary-precision token IDs)
  - Immutability of cached snapshots (returned clones)
  - LRU eviction, entry & byte caps, thread safety, and cooperative memory-pressure release
"""

from __future__ import annotations

import threading

import pytest
import torch

from comfy.hybrid_prefix_cache import (
    HybridPrefixCache,
    HybridPrefixSnapshot,
    prefix_blake2b_key,
    prefix_caches_evict_all,
    prefix_caches_release_memory,
)

MIB = 1024 * 1024


class _FakeHybridEngine:
    def __init__(self, max_seq: int = 32):
        self.dev = torch.device("cpu")
        self.stream = None
        self.gdn_states = torch.zeros((4, 2, 8, 8), dtype=torch.float32)
        self.gdn_conv_live = torch.zeros((4, 16, 4), dtype=torch.float32)
        self.ple_conv_live = torch.zeros((4, 16, 4), dtype=torch.float32)
        self.gdn_W_banks = torch.zeros((4, 2, 8, 4), dtype=torch.float32)
        self.gdn_K_banks = torch.zeros((4, 2, 8, 4), dtype=torch.float32)
        self.gdn_lg_banks = torch.zeros((4, 2, 8), dtype=torch.float32)
        self.d_acc_path = torch.zeros((8,), dtype=torch.int32)
        self.d_n_acc = torch.tensor(0, dtype=torch.int32)
        self.d_bank_idx = torch.tensor(0, dtype=torch.int32)
        self.d_pos_gpu = torch.tensor(0, dtype=torch.int32)
        self.d_old_pos = torch.tensor(0, dtype=torch.int32)
        self.qsa_k = torch.zeros((2, 2, max_seq, 16), dtype=torch.float32)
        self.qsa_v = torch.zeros((2, 2, max_seq, 16), dtype=torch.float32)
        self.ple_hist_gpu = torch.tensor([-1, -1], dtype=torch.int64)
        self.uva_ple_hist = torch.tensor([-1, -1], dtype=torch.int64)

    def populate(self, seed: int, prefix_len: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.gdn_states.copy_(torch.randn(self.gdn_states.shape, generator=g))
        self.gdn_conv_live.copy_(torch.randn(self.gdn_conv_live.shape, generator=g))
        self.ple_conv_live.copy_(torch.randn(self.ple_conv_live.shape, generator=g))
        self.gdn_W_banks.copy_(torch.randn(self.gdn_W_banks.shape, generator=g))
        self.gdn_K_banks.copy_(torch.randn(self.gdn_K_banks.shape, generator=g))
        self.gdn_lg_banks.copy_(torch.randn(self.gdn_lg_banks.shape, generator=g))
        self.d_acc_path[:4].copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
        self.d_n_acc.fill_(4)
        self.d_bank_idx.fill_(1)
        self.d_pos_gpu.fill_(prefix_len)
        self.d_old_pos.fill_(prefix_len - 4)
        self.qsa_k[:, :, :prefix_len, :].copy_(torch.randn((2, 2, prefix_len, 16), generator=g))
        self.qsa_v[:, :, :prefix_len, :].copy_(torch.randn((2, 2, prefix_len, 16), generator=g))
        self.ple_hist_gpu[0] = 1000 + seed
        self.ple_hist_gpu[1] = 2000 + seed
        self.uva_ple_hist.copy_(self.ple_hist_gpu)


def test_hybrid_prefix_cache_exact_restore_lru_and_immutability():
    eng = _FakeHybridEngine(max_seq=32)
    p1 = [101, 202, 303, 404, 505, 606, 707, 808]
    p2 = [11, 22, 33, 44, 55, 66, 77, 88]
    p3 = [91, 92, 93, 94, 95, 96, 97, 98]

    # Deterministic blake2b keying
    assert prefix_blake2b_key(p1) == prefix_blake2b_key(list(p1))
    assert prefix_blake2b_key(p1) != prefix_blake2b_key(p2)
    assert len(prefix_blake2b_key(p1)) == 64  # blake2b-256 hex

    cache = HybridPrefixCache(max_entries=2, max_bytes=10 * MIB)
    eng.populate(seed=42, prefix_len=len(p1))
    expected_gdn = eng.gdn_states.clone()
    expected_gdn_conv = eng.gdn_conv_live.clone()
    expected_ple_conv = eng.ple_conv_live.clone()
    expected_qsa_k = eng.qsa_k[:, :, : len(p1), :].clone()
    expected_qsa_v = eng.qsa_v[:, :, : len(p1), :].clone()
    expected_W = eng.gdn_W_banks[:, 0, :4].clone()

    snap1 = cache.snapshot_from_engine(eng, p1)
    assert isinstance(snap1, HybridPrefixSnapshot)
    assert snap1.footprint_breakdown_mib()["total_snapshot_mib"] > 0.0

    # Mutate live engine AND mutate a restored copy -> cached snapshot must remain untouched
    eng.gdn_states.fill_(999.0)
    eng.gdn_conv_live.fill_(-999.0)
    eng.ple_conv_live.fill_(777.0)
    eng.qsa_k.zero_()
    eng.qsa_v.zero_()
    eng.uva_ple_hist.fill_(-1)

    eng_ns = cache.namespace_for(eng)
    restored_copy = cache.restore(p1, namespace=eng_ns)
    assert restored_copy is not None
    restored_copy.gdn_states.fill_(-12345.0)
    restored_copy.qsa_k_prefix.fill_(54321.0)

    # Restore directly into engine -> exact 0-diff bit parity
    _, restore_ms = cache.restore_to_engine(eng, p1)
    assert restore_ms >= 0.0
    assert torch.equal(eng.gdn_states, expected_gdn)
    assert torch.equal(eng.gdn_conv_live, expected_gdn_conv)
    assert torch.equal(eng.ple_conv_live, expected_ple_conv)
    assert torch.equal(eng.qsa_k[:, :, : len(p1), :], expected_qsa_k)
    assert torch.equal(eng.qsa_v[:, :, : len(p1), :], expected_qsa_v)
    assert torch.equal(eng.gdn_W_banks[:, 0, :4], expected_W)
    assert tuple(int(x) for x in eng.uva_ple_hist.tolist()) == (1042, 2042)

    # Insert p2, touch p1 so p2 becomes LRU, then insert p3 -> evicts p2
    eng.populate(seed=7, prefix_len=len(p2))
    cache.snapshot_from_engine(eng, p2)
    assert cache.restore(p1, namespace=eng_ns) is not None  # p1 becomes MRU
    eng.populate(seed=9, prefix_len=len(p3))
    cache.snapshot_from_engine(eng, p3)
    assert cache.contains(p1, namespace=eng_ns) and cache.contains(p3, namespace=eng_ns)
    assert not cache.contains(p2, namespace=eng_ns)
    assert cache.stats()["evictions"] == 1
    assert cache.restore(p2, namespace=eng_ns) is None

    # Memory cap enforcement: single snapshot exceeding max_bytes raises MemoryError
    tiny_cache = HybridPrefixCache(max_entries=4, max_bytes=128)
    with pytest.raises(MemoryError, match="max_bytes"):
        tiny_cache.snapshot_from_engine(eng, p1)


def test_prefix_cache_immutability_namespace_validation_and_bigint():
    cache = HybridPrefixCache(max_entries=4, max_bytes=8 * MIB, namespace="modelA:lora1")
    toks = [1, 2, (1 << 64) + 7]  # >= 2**63 token ID handled without struct.error

    # Namespace isolation
    assert prefix_blake2b_key(toks, namespace="modelA") != prefix_blake2b_key(toks, namespace="modelB")

    gdn = torch.ones((2, 2, 4, 4))
    gdn_c = torch.ones((2, 4, 2))
    ple_c = torch.ones((2, 4, 2))
    qk = torch.ones((1, 1, 3, 4))
    qv = torch.ones((1, 1, 3, 4))

    # snapshot() returns a clone so mutating the returned snapshot cannot corrupt cached entry
    ret = cache.snapshot(
        toks,
        gdn_states=gdn,
        gdn_conv_live=gdn_c,
        ple_conv_live=ple_c,
        ple_hist=(10, 20),
        qsa_k_prefix=qk,
        qsa_v_prefix=qv,
    )
    ret.gdn_states.fill_(999.0)
    fetched = cache.restore(toks)
    assert fetched is not None
    assert float(fetched.gdn_states.max().item()) == 1.0

    # Pre-copy validation rejects mismatched engine shape WITHOUT mutating engine or inflating hits
    class _BadShapeEngine:
        def __init__(self):
            self.gdn_states = torch.zeros((2, 2, 4, 4))
            self.gdn_conv_live = torch.zeros((2, 4, 2))
            self.ple_conv_live = torch.zeros((2, 4, 2))
            self.qsa_k = torch.zeros((1, 1, 1, 4))  # too short for prefix_len=3
            self.qsa_v = torch.zeros((1, 1, 1, 4))

    bad_eng = _BadShapeEngine()
    hits_before = cache.stats()["hits"]
    with pytest.raises(ValueError, match="qsa_k shape mismatch"):
        cache.restore_to_engine(bad_eng, toks)
    assert cache.stats()["hits"] == hits_before
    assert float(bad_eng.gdn_states.abs().max().item()) == 0.0  # engine untouched

    # Engine d_pos_gpu != prefix_len & negative d_n_acc rejected; (-1, -1) sentinel skipped on restore
    class _CheckEngine:
        def __init__(self, d_pos_val: int, n_acc_val: int = 0):
            self.gdn_states = torch.ones((2, 2, 4, 4))
            self.gdn_conv_live = torch.ones((2, 4, 2))
            self.ple_conv_live = torch.ones((2, 4, 2))
            self.qsa_k = torch.ones((1, 1, 8, 4))
            self.qsa_v = torch.ones((1, 1, 8, 4))
            self.d_pos_gpu = torch.tensor(d_pos_val, dtype=torch.int32)
            self.d_n_acc = torch.tensor(n_acc_val, dtype=torch.int32)
            self.ple_hist_gpu = torch.tensor([55, 66], dtype=torch.int64)

    with pytest.raises(ValueError, match="d_pos_gpu"):
        cache.snapshot_from_engine(_CheckEngine(d_pos_val=99), [1, 2, 3])
    with pytest.raises(ValueError, match="d_n_acc"):
        cache.snapshot_from_engine(_CheckEngine(d_pos_val=3, n_acc_val=-1), [1, 2, 3])

    cache.snapshot(
        [7, 8, 9],
        gdn_states=gdn,
        gdn_conv_live=gdn_c,
        ple_conv_live=ple_c,
        ple_hist=(-1, -1),
        has_ple_hist=False,
        qsa_k_prefix=qk,
        qsa_v_prefix=qv,
    )
    ok_eng = _CheckEngine(d_pos_val=3)
    restored_snap, _ = cache.restore_to_engine(ok_eng, [7, 8, 9])
    assert tuple(int(x) for x in ok_eng.ple_hist_gpu.tolist()) == (55, 66)
    assert restored_snap.has_ple_hist is False

    # Explicit (-1, -1) with has_ple_hist=True restores (-1, -1) cleanly
    cache.snapshot(
        [7, 8, 10],
        gdn_states=gdn,
        gdn_conv_live=gdn_c,
        ple_conv_live=ple_c,
        ple_hist=(-1, -1),
        has_ple_hist=True,
        qsa_k_prefix=qk,
        qsa_v_prefix=qv,
    )
    restored_snap2, _ = cache.restore_to_engine(ok_eng, [7, 8, 10])
    assert tuple(int(x) for x in ok_eng.ple_hist_gpu.tolist()) == (-1, -1)
    assert restored_snap2.has_ple_hist is True
    restored_snap.gdn_states.fill_(-42.0)
    assert float(cache.restore([7, 8, 9]).gdn_states.max().item()) == 1.0  # type: ignore[union-attr]

    # Memory-pressure cooperative release hook: <= 0 returns 0, evict_all clears
    assert prefix_caches_release_memory(0) == 0
    assert prefix_caches_release_memory(-128) == 0
    assert len(cache) > 0
    freed = prefix_caches_evict_all()
    assert freed > 0
    assert len(cache) == 0


def test_prefix_cache_thread_safety_and_partial_memory_release():
    cache = HybridPrefixCache(max_entries=16, max_bytes=8 * MIB, namespace="concurrent")
    gdn = torch.ones((2, 2, 4, 4))
    gdn_c = torch.ones((2, 4, 2))
    ple_c = torch.ones((2, 4, 2))
    qk = torch.ones((1, 1, 4, 4))
    qv = torch.ones((1, 1, 4, 4))

    errs: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for step in range(25):
                toks = [tid, step, step + 1, step + 2]
                cache.snapshot(
                    toks,
                    gdn_states=gdn * float(tid + 1),
                    gdn_conv_live=gdn_c,
                    ple_conv_live=ple_c,
                    ple_hist=(tid, step),
                    qsa_k_prefix=qk,
                    qsa_v_prefix=qv,
                )
                snap = cache.restore(toks)
                if snap is not None:
                    assert float(snap.gdn_states[0, 0, 0, 0].item()) == float(tid + 1)
        except BaseException as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    assert len(cache) > 0

    before = cache.total_bytes
    freed_partial = prefix_caches_release_memory(target_bytes=1)
    assert freed_partial > 0
    assert cache.total_bytes < before
    cache.clear()
    assert cache.total_bytes == 0


def test_snapshot_stream_wait_engine_namespace_and_dtype_device_validation(monkeypatch):
    # 1) Auto-derived engine namespace isolates distinct engines when namespace=""
    cache = HybridPrefixCache(max_entries=8, max_bytes=8 * MIB)
    eng_a = _FakeHybridEngine(max_seq=16)
    eng_b = _FakeHybridEngine(max_seq=16)
    toks = [10, 20, 30, 40]
    eng_a.populate(seed=1, prefix_len=len(toks))
    eng_b.populate(seed=2, prefix_len=len(toks))

    cache.snapshot_from_engine(eng_a, toks)
    with pytest.raises(KeyError):
        cache.restore_to_engine(eng_b, toks)

    # 2) Dtype mismatch is rejected cleanly on restore without silent casting
    cache_ns = HybridPrefixCache(max_entries=4, max_bytes=8 * MIB, namespace="shared")
    cache_ns.snapshot_from_engine(eng_a, toks)
    eng_fp16 = _FakeHybridEngine(max_seq=16)
    eng_fp16.gdn_states = eng_fp16.gdn_states.to(torch.float16)
    with pytest.raises(ValueError, match="dtype mismatch"):
        cache_ns.restore_to_engine(eng_fp16, toks)

    # 3) Device mismatch is rejected cleanly on restore
    eng_meta = _FakeHybridEngine(max_seq=16)
    eng_meta.gdn_states = torch.empty_like(eng_meta.gdn_states, device="meta")
    with pytest.raises(ValueError, match="device mismatch"):
        cache_ns.restore_to_engine(eng_meta, toks)

    # 4) snapshot_from_engine waits on current_stream before capture
    events: list[str] = []

    class _FakeStream:
        device = torch.device("cpu")

        def wait_stream(self, other):
            events.append(f"wait:{other}")

        def synchronize(self):
            events.append("sync")

    class _StreamCtx:
        def __init__(self, s):
            self.s = s

        def __enter__(self):
            events.append("enter_stream")
            return self.s

        def __exit__(self, *args):
            events.append("exit_stream")

    eng_a.stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: "cur_stream")
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _StreamCtx(s))

    cache_ns.snapshot_from_engine(eng_a, [1, 2, 3, 4])
    assert "wait:cur_stream" in events
    assert events.index("wait:cur_stream") < events.index("enter_stream")


def test_evict_bytes_nonpositive_and_cuda_vs_cpu_accounting(monkeypatch):
    cache = HybridPrefixCache(max_entries=8, max_bytes=8 * MIB, namespace="acct")
    gdn = torch.ones((2, 2, 4, 4))
    gdn_c = torch.ones((2, 4, 2))
    ple_c = torch.ones((2, 4, 2))
    qk = torch.ones((1, 1, 4, 4))
    qv = torch.ones((1, 1, 4, 4))

    cache.snapshot(
        [1, 2, 3, 4],
        gdn_states=gdn,
        gdn_conv_live=gdn_c,
        ple_conv_live=ple_c,
        ple_hist=(1, 2),
        qsa_k_prefix=qk,
        qsa_v_prefix=qv,
    )
    assert cache.cpu_bytes == cache.total_bytes
    assert cache.cuda_bytes == 0
    assert cache.evict_bytes(0) == 0
    assert cache.evict_bytes(-50) == 0
    assert len(cache) == 1

    # GPU pressure hook (device_type="cuda") skips pure-CPU snapshots and returns 0
    assert cache.evict_bytes(1024, device_type="cuda") == 0
    assert len(cache) == 1

    # Simulate a CUDA-accounted entry and verify empty_cache() is called on eviction
    empty_cache_calls = [0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.__setitem__(0, empty_cache_calls[0] + 1))

    key = next(iter(cache._entries.keys()))
    sz = cache._entry_bytes[key]
    cache._entry_cuda_bytes[key] = sz
    cache._total_cuda_bytes = sz

    freed_cuda = cache.evict_bytes(1, device_type="cuda")
    assert freed_cuda == sz
    assert cache.cuda_bytes == 0
    assert len(cache) == 0
    assert empty_cache_calls[0] == 1

    # Routine LRU eviction in snapshot() must NOT invoke torch.cuda.empty_cache()
    lru_cache = HybridPrefixCache(max_entries=1, max_bytes=8 * MIB, namespace="lru_no_ec")
    lru_cache.snapshot(
        [1, 2, 3, 4],
        gdn_states=gdn,
        gdn_conv_live=gdn_c,
        ple_conv_live=ple_c,
        ple_hist=(1, 2),
        qsa_k_prefix=qk,
        qsa_v_prefix=qv,
    )
    k0 = next(iter(lru_cache._entries.keys()))
    sz0 = lru_cache._entry_bytes[k0]
    lru_cache._entry_cuda_bytes[k0] = sz0
    lru_cache._total_cuda_bytes = sz0
    lru_cache.snapshot(
        [5, 6, 7, 8],
        gdn_states=gdn,
        gdn_conv_live=gdn_c,
        ple_conv_live=ple_c,
        ple_hist=(3, 4),
        qsa_k_prefix=qk,
        qsa_v_prefix=qv,
    )
    assert empty_cache_calls[0] == 1  # unchanged by routine LRU eviction

    # device_type="cpu" skips pure-CUDA entries and only evicts entries with CPU bytes
    k1 = next(iter(lru_cache._entries.keys()))
    sz1 = lru_cache._entry_bytes[k1]
    lru_cache._entry_cuda_bytes[k1] = sz1
    lru_cache._total_cuda_bytes = sz1
    assert lru_cache.evict_bytes(1, device_type="cpu") == 0
    assert len(lru_cache) == 1
    lru_cache._entry_cuda_bytes[k1] = 0
    lru_cache._total_cuda_bytes = 0
    assert lru_cache.evict_bytes(1, device_type="cpu") == sz1
    assert len(lru_cache) == 0


def test_engine_namespace_weight_fingerprint_gc_eviction_and_key_consistency():
    import gc

    cache = HybridPrefixCache(max_entries=8, max_bytes=8 * MIB)
    eng = _FakeHybridEngine(max_seq=16)
    toks = [11, 22, 33, 44]
    eng.populate(seed=7, prefix_len=len(toks))

    # Default-argument round-trip: snapshot_from_engine -> contains(engine=eng) -> restore_to_engine -> evict(engine=eng)
    cache.snapshot_from_engine(eng, toks)
    assert cache.contains(toks, engine=eng) is True
    assert cache.contains(toks, namespace=cache.namespace_for(eng)) is True
    assert cache.restore(toks, engine=eng) is not None
    eng.gdn_states.zero_()
    cache.restore_to_engine(eng, toks)
    assert float(eng.gdn_states.abs().sum().item()) > 0.0
    assert cache.evict(toks, engine=eng) is True
    assert cache.contains(toks, engine=eng) is False

    # Weight fingerprint / LoRA bump invalidates stale snapshots on the same engine object
    eng.weight_fingerprint = "ckpt_sha256:base"
    cache.snapshot_from_engine(eng, toks)
    assert cache.contains(toks, engine=eng) is True
    eng.weight_fingerprint = "ckpt_sha256:base+lora_v2"
    assert cache.contains(toks, engine=eng) is False
    with pytest.raises(KeyError):
        cache.restore_to_engine(eng, toks)

    # GC of an un-fingerprinted engine automatically evicts its snapshots (never inherited on id reuse)
    ephemeral_eng = _FakeHybridEngine(max_seq=16)
    ephemeral_eng.populate(seed=9, prefix_len=len(toks))
    ephemeral_ns = cache.namespace_for(ephemeral_eng)
    assert ephemeral_ns.startswith("engine_inst:")
    cache.snapshot_from_engine(ephemeral_eng, toks)
    assert cache.contains(toks, namespace=ephemeral_ns) is True
    del ephemeral_eng
    gc.collect()
    assert cache.contains(toks, namespace=ephemeral_ns) is False


def test_non_weakrefable_engine_requires_explicit_fingerprint():
    class _SlottedEngine:
        __slots__ = ("val",)

        def __init__(self) -> None:
            self.val = 1

    cache = HybridPrefixCache(max_entries=4, max_bytes=4 * MIB)
    eng = _SlottedEngine()
    with pytest.raises(TypeError, match="not weakrefable"):
        cache.namespace_for(eng)

    # Providing an explicit weight_fingerprint succeeds and stays stable across calls
    ns1 = cache.namespace_for(eng, weight_fingerprint="fp:slotted_v1")
    ns2 = cache.namespace_for(eng, weight_fingerprint="fp:slotted_v1")
    assert ns1 == ns2 == "fp:slotted_v1"


def test_empty_prefix_ple_hist_minus_one_restored():
    cache = HybridPrefixCache(max_entries=4, max_bytes=4 * MIB, namespace="ple_empty")
    eng = _FakeHybridEngine(max_seq=16)
    eng.populate(seed=3, prefix_len=0)
    eng.ple_hist_gpu[0] = -1
    eng.ple_hist_gpu[1] = -1
    eng.uva_ple_hist[0] = -1
    eng.uva_ple_hist[1] = -1

    snap = cache.snapshot_from_engine(eng, [])
    assert snap.has_ple_hist is True
    assert snap.ple_hist == (-1, -1)

    # Simulate decoding advancing PLE history to non-empty tokens
    eng.ple_hist_gpu[0] = 42
    eng.ple_hist_gpu[1] = 99
    eng.uva_ple_hist[0] = 42
    eng.uva_ple_hist[1] = 99

    cache.restore_to_engine(eng, [])
    assert (int(eng.ple_hist_gpu[0].item()), int(eng.ple_hist_gpu[1].item())) == (-1, -1)
    assert (int(eng.uva_ple_hist[0].item()), int(eng.uva_ple_hist[1].item())) == (-1, -1)


def test_evict_bytes_drops_snapshot_ref_before_empty_cache_and_device_scoping(monkeypatch):
    import weakref
    from comfy.hybrid_prefix_cache import evict_registered_prefix_caches

    cache = HybridPrefixCache(max_entries=8, max_bytes=8 * MIB, namespace="evict_ref")
    gdn = torch.ones((1, 2, 4, 4), dtype=torch.float32)
    gdn_c = torch.ones((1, 2, 4), dtype=torch.float32)
    ple_c = torch.ones((1, 2, 4), dtype=torch.float32)
    qk = torch.ones((1, 1, 2, 4), dtype=torch.float32)
    qv = torch.ones((1, 1, 2, 4), dtype=torch.float32)

    cache.snapshot(
        [1, 2],
        gdn_states=gdn,
        gdn_conv_live=gdn_c,
        ple_conv_live=ple_c,
        ple_hist=(1, 2),
        qsa_k_prefix=qk,
        qsa_v_prefix=qv,
    )
    key = next(iter(cache._entries.keys()))
    snap_ref = weakref.ref(cache._entries[key])
    sz = cache._entry_bytes[key]
    cache._entry_cuda_bytes[key] = sz
    cache._total_cuda_bytes = sz

    ref_alive_during_empty_cache: list[bool] = []

    def _fake_empty_cache() -> None:
        ref_alive_during_empty_cache.append(snap_ref() is not None)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)

    freed = cache.evict_bytes(1, device_type="cuda")
    assert freed == sz
    assert ref_alive_during_empty_cache == [False]

    # Device-scoped eviction: fake tensors on cuda:0 vs cuda:1
    class _FakeCudaTensor:
        def __init__(self, dev_idx: int, nbytes: int) -> None:
            self.device = torch.device(f"cuda:{dev_idx}")
            self._nbytes = nbytes
            self.recorded_streams: list[object] = []

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def detach(self):
            return self

        def clone(self):
            return _FakeCudaTensor(self.device.index, self._nbytes)

        def record_stream(self, stream) -> None:
            self.recorded_streams.append(stream)

    class _FakeStream:
        def __init__(self, dev_idx: int) -> None:
            self.device = torch.device(f"cuda:{dev_idx}")
            self.waited_events: list[object] = []

        def wait_event(self, ev) -> None:
            self.waited_events.append(ev)

    class _FakeEvent:
        def __init__(self) -> None:
            self.recorded_on: list[object] = []

        def record(self, stream) -> None:
            self.recorded_on.append(stream)

    streams = {0: _FakeStream(0), 1: _FakeStream(1)}
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=0: streams[int(dev)])

    class _NoopDeviceCtx:
        def __init__(self, _dev):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "device", _NoopDeviceCtx)

    dev_cache = HybridPrefixCache(max_entries=8, max_bytes=8 * MIB, namespace="dev_scope")
    dev_cache.snapshot(
        [10, 20],
        gdn_states=_FakeCudaTensor(0, 1024),
        gdn_conv_live=_FakeCudaTensor(0, 256),
        ple_conv_live=_FakeCudaTensor(0, 256),
        ple_hist=(1, 2),
        qsa_k_prefix=_FakeCudaTensor(0, 512),
        qsa_v_prefix=_FakeCudaTensor(0, 512),
    )
    dev_cache.snapshot(
        [30, 40],
        gdn_states=_FakeCudaTensor(1, 2048),
        gdn_conv_live=_FakeCudaTensor(1, 256),
        ple_conv_live=_FakeCudaTensor(1, 256),
        ple_hist=(3, 4),
        qsa_k_prefix=_FakeCudaTensor(1, 512),
        qsa_v_prefix=_FakeCudaTensor(1, 512),
    )

    # Verify CUDA readiness event recorded on capture stream and wait_event + record_stream on restore
    k_dev0 = dev_cache.make_key([10, 20], namespace="dev_scope")
    cached_dev0 = dev_cache._entries[k_dev0]
    assert 0 in cached_dev0._ready_events
    assert cached_dev0._ready_events[0].recorded_on == [streams[0]]
    _ = dev_cache.restore([10, 20])
    assert cached_dev0._ready_events[0] in streams[0].waited_events
    assert streams[0] in cached_dev0.gdn_states.recorded_streams

    # Evicting for device=cuda:1 must ONLY evict the cuda:1 snapshot and leave cuda:0 intact
    freed_d1 = evict_registered_prefix_caches(1024, device=torch.device("cuda:1"))
    assert freed_d1 == 2048 + 256 + 256 + 512 + 512
    assert dev_cache.contains([30, 40]) is False
    assert dev_cache.contains([10, 20]) is True
