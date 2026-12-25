"""Unit tests for save-on-eviction disk KV cache on HybridPrefixCache (#1812)."""
from __future__ import annotations

import gc
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

COMFY_ROOT = Path(__file__).resolve().parents[1]
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True

from api_server.routes.openai import HybridPrefixCache  # noqa: E402
from comfy.text_encoders.llama import FixedKVCache  # noqa: E402
from comfy.text_encoders.qwen4 import PLEState, QSAKVCache, Qwen4LinearKV  # noqa: E402


class _FakeKVModel:
    def __init__(self, seq_len: int = 16, *, fill: int = 1) -> None:
        gdn = Qwen4LinearKV.__new__(Qwen4LinearKV)
        gdn.key = torch.full((1, 8, 4), float(fill), dtype=torch.bfloat16)
        gdn.value = torch.full((1, 4, 8, 8), float(fill) * 0.5, dtype=torch.bfloat16)
        gdn.index = seq_len

        qsa = QSAKVCache.__new__(QSAKVCache)
        qsa.key = torch.randint(-120, 120, (1, 2, 32, 16), dtype=torch.int8)
        qsa.value = torch.randint(-120, 120, (1, 2, 32, 16), dtype=torch.int8)
        qsa.k_raw = torch.randn((1, 32, 16), dtype=torch.float16)
        qsa.pos_raw = torch.arange(32, dtype=torch.long).unsqueeze(0)
        qsa.k_pool = torch.randn((1, 4, 16), dtype=torch.float16)
        qsa.compress_ratio = 4
        qsa.tracker = {"step": 0}
        qsa.index = seq_len

        fkv = FixedKVCache.__new__(FixedKVCache)
        fkv.key = torch.randn((1, 2, 32, 16), dtype=torch.float16)
        fkv.value = torch.randn((1, 2, 32, 16), dtype=torch.float16)
        fkv.index = seq_len

        self.caches = [gdn, qsa, fkv]

        ple = PLEState.__new__(PLEState)
        ple.key = torch.full((1, 4, 3), float(fill) + 0.25, dtype=torch.bfloat16)
        ple.token_history = list(range(100, 100 + seq_len))
        ple.index = seq_len
        self.extra_caches = [ple]

        mtp = QSAKVCache.__new__(QSAKVCache)
        mtp.key = torch.randint(-120, 120, (1, 2, 32, 16), dtype=torch.int8)
        mtp.value = torch.randint(-120, 120, (1, 2, 32, 16), dtype=torch.int8)
        mtp.k_raw = None
        mtp.pos_raw = None
        mtp.k_pool = None
        mtp.compress_ratio = 1
        mtp.tracker = {"step": 0}
        mtp.index = max(0, seq_len - 1)
        self.mtp_kv = mtp
        self.last_res_hc = torch.randn((1, 16), dtype=torch.float16)


class OpenAIDiskKVCacheTest(unittest.TestCase):
    def test_zero_disk_writes_while_within_ram_lru(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=2, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_a")
            m1 = _FakeKVModel(12, fill=1)
            m2 = _FakeKVModel(12, fill=2)
            cache.save(tuple(range(1, 13)), m1, mtp_kv=m1.mtp_kv, last_res_hc=m1.last_res_hc)
            cache.save(tuple(range(20, 32)), m2, mtp_kv=m2.mtp_kv, last_res_hc=m2.last_res_hc)
            self.assertEqual(cache.disk_writes, 0)
            self.assertEqual(list(Path(td).glob("*.safetensors")), [])

    def test_spill_on_eviction_and_bit_exact_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=2, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_a")
            k1 = tuple(range(100, 112))
            k2 = tuple(range(200, 212))
            k3 = tuple(range(300, 312))
            m1, m2, m3 = _FakeKVModel(12, fill=1), _FakeKVModel(12, fill=2), _FakeKVModel(12, fill=3)
            cache.save(k1, m1, mtp_kv=m1.mtp_kv, last_res_hc=m1.last_res_hc)
            cache.save(k2, m2, mtp_kv=m2.mtp_kv, last_res_hc=m2.last_res_hc)
            self.assertEqual(cache.disk_writes, 0)

            # 3rd save overflows max_slots=2 -> evicts k1 to disk asynchronously!
            cache.save(k3, m3, mtp_kv=m3.mtp_kv, last_res_hc=m3.last_res_hc)
            deadline = time.monotonic() + 2.0
            while cache._pending_by_hash and time.monotonic() < deadline:
                time.sleep(0.002)
            self.assertEqual(cache.disk_writes, 1)
            self.assertEqual(len(list(Path(td).glob("*.safetensors"))), 1)
            self.assertEqual(list(Path(td).glob(".*.tmp")), [])

            # Lookup k1 + 1 token -> restores from disk, promotes to RAM, bit-exact tensors!
            snap = cache.lookup(k1 + (999,))
            self.assertIsNotNone(snap)
            self.assertEqual(cache.disk_hits, 1)
            assert snap is not None
            dst = _FakeKVModel(12, fill=0)
            slen, rest_hc = cache.restore_into(snap, dst, mtp_kv=dst.mtp_kv)
            self.assertEqual(slen, 12)
            self.assertTrue(torch.equal(dst.caches[0].conv_state, m1.caches[0].conv_state))
            self.assertTrue(torch.equal(dst.caches[0].recurrent_state, m1.caches[0].recurrent_state))
            self.assertTrue(torch.equal(dst.caches[1].key[:, :, :12], m1.caches[1].key[:, :, :12]))
            self.assertTrue(torch.equal(dst.caches[1].value[:, :, :12], m1.caches[1].value[:, :, :12]))
            self.assertTrue(torch.equal(dst.caches[1].k_pool[:, :3], m1.caches[1].k_pool[:, :3]))
            self.assertTrue(torch.equal(dst.caches[2].key[:, :, :12], m1.caches[2].key[:, :, :12]))
            self.assertTrue(torch.equal(dst.extra_caches[0].conv_state, m1.extra_caches[0].conv_state))
            self.assertEqual(dst.extra_caches[0].token_history, m1.extra_caches[0].token_history)
            self.assertTrue(torch.equal(dst.mtp_kv.key[:, :, :11], m1.mtp_kv.key[:, :, :11]))
            assert rest_hc is not None
            self.assertTrue(torch.equal(rest_hc, m1.last_res_hc))
            cache.flush_to_disk(timeout_s=2.0)

    def test_one_time_root_persist_restart_and_fingerprint_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            k_root = tuple(range(1, 21))
            m_root = _FakeKVModel(20, fill=7)
            c1 = HybridPrefixCache(max_slots=2, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_v1")
            c1.save(k_root, m_root, is_root=True)
            c1.flush_to_disk()
            self.assertEqual(c1.disk_writes, 1)

            # 2nd save of same root does 0 re-writes!
            c1.clear()
            c1.save(k_root, m_root, is_root=True)
            c1.flush_to_disk()
            self.assertEqual(c1.disk_writes, 1)

            # Simulated full server restart with same fingerprint -> root restored cleanly!
            c2 = HybridPrefixCache(max_slots=2, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_v1")
            snap2 = c2.lookup(k_root + (777,))
            self.assertIsNotNone(snap2)
            self.assertEqual(c2.disk_hits, 1)
            self.assertEqual(c2.root_hits, 1)

            # Model switch / different fingerprint -> cleanly ignored!
            c3 = HybridPrefixCache(max_slots=2, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_v2")
            self.assertIsNone(c3.lookup(k_root + (777,)))
            self.assertEqual(c3.stats()["disk_slots_used"], 0)

    def test_disk_mb_cap_evicts_non_root_before_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Tiny 1 MB cap; each _FakeKVModel snapshot is ~50-100 KB, or force eviction via disk_max_bytes
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=1, model_fingerprint="fp_cap")
            # Override cap to 10 KB (fits root + 1 non-root; each entry is ~4.6 KB w/ metadata) so 3 entries force eviction
            cache.disk_max_bytes = 10 * 1024
            k_root = tuple(range(1, 13))
            k_a = tuple(range(100, 112))
            k_b = tuple(range(200, 212))
            cache.save(k_root, _FakeKVModel(12, fill=1), is_root=True)
            cache.save(k_a, _FakeKVModel(12, fill=2))
            cache.save(k_b, _FakeKVModel(12, fill=3))  # evicts k_a to disk
            cache.flush_to_disk()  # spills k_b too -> exceeds 10 KB, must evict non-root before root!
            self.assertGreaterEqual(cache.disk_evictions, 1)
            self.assertTrue(any(r.get("is_root") for r in cache._disk_index.values()))
            self.assertLessEqual(cache._disk_total_bytes, 10 * 1024)

    def test_reserved_root_slot_never_evicted_and_replaces_stale_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, max_root_slots=4, disk_dir=td, disk_max_mb=1, model_fingerprint="fp_root")
            # Cap at 10 KB (fits root_v1 + 1 non-root) so spilling 4 non-roots forces >=3 evictions
            cache.disk_max_bytes = 10 * 1024
            root_v1 = tuple(range(1, 13))
            root_v2 = tuple(range(2, 14))
            cache.save(root_v1, _FakeKVModel(12, fill=1), is_root=True)
            cache.flush_to_disk()
            v1_rec = cache._disk_index[root_v1]
            v1_st = Path(v1_rec["st_path"])
            v1_meta = Path(v1_rec["meta_path"])
            self.assertTrue(v1_st.is_file() and v1_meta.is_file())

            # Spill many non-root entries under tiny budget; root_v1 must NEVER be evicted
            for base in (100, 200, 300, 400):
                cache.save(tuple(range(base, base + 12)), _FakeKVModel(12, fill=2))
            cache.flush_to_disk()
            self.assertIn(root_v1, cache._root_entries)
            self.assertIn(root_v1, cache._disk_index)
            self.assertTrue(v1_st.is_file() and v1_meta.is_file())
            self.assertGreaterEqual(cache.disk_evictions, 3)

            # Saving a new root_v2 replaces & deletes root_v1 from RAM and disk
            cache.save(root_v2, _FakeKVModel(12, fill=5), is_root=True)
            cache.flush_to_disk()
            self.assertNotIn(root_v1, cache._root_entries)
            self.assertIn(root_v2, cache._root_entries)
            self.assertEqual(len(cache._root_entries), 1)
            self.assertNotIn(root_v1, cache._disk_index)
            self.assertIn(root_v2, cache._disk_index)
            self.assertFalse(v1_st.exists())
            self.assertFalse(v1_meta.exists())
            disk_roots = [r for r in cache._disk_index.values() if r.get("is_root")]
            self.assertEqual(len(disk_roots), 1)
            self.assertEqual(disk_roots[0]["keys_tuple"], root_v2)

    def test_effective_disk_budget_respects_quarter_free_space(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=2048, model_fingerprint="fp_budget")
            # 20 GB free -> cap stays at configured 2048 MB
            with mock.patch.object(shutil, "disk_usage", return_value=SimpleNamespace(total=100 * 1024**3, used=80 * 1024**3, free=20 * 1024**3)):
                self.assertEqual(cache._effective_disk_budget_bytes(), 2048 * 1024 * 1024)

            # Tiny 40 KB filesystem -> cap tightens to 0.25 * 40 KB = 10 KB and evicts non-root entries while keeping root
            def _fake_usage(_path):
                free_left = max(0, 40 * 1024 - cache._disk_total_bytes)
                return SimpleNamespace(total=40 * 1024, used=cache._disk_total_bytes, free=free_left)

            with mock.patch.object(shutil, "disk_usage", side_effect=_fake_usage):
                self.assertEqual(cache._effective_disk_budget_bytes(), 10 * 1024)
                root_k = tuple(range(1, 13))
                cache.save(root_k, _FakeKVModel(12, fill=1), is_root=True)
                for base in (100, 200, 300):
                    cache.save(tuple(range(base, base + 12)), _FakeKVModel(12, fill=2))
                cache.flush_to_disk()
                self.assertGreaterEqual(cache.disk_evictions, 1)
                self.assertIn(root_k, cache._disk_index)
                self.assertLessEqual(cache._disk_total_bytes, 10 * 1024)

    def test_async_spill_non_blocking_and_race_free_pending_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_async")
            entered = threading.Event()
            release = threading.Event()
            orig_persist = cache._persist_snapshot_to_disk

            def _blocked_persist(snap, *, is_root, model_fingerprint=None):
                entered.set()
                release.wait(timeout=2.0)
                return orig_persist(snap, is_root=is_root, model_fingerprint=model_fingerprint)

            with mock.patch.object(cache, "_persist_snapshot_to_disk", side_effect=_blocked_persist):
                k_a = tuple(range(10, 22))
                k_b = tuple(range(100, 112))
                cache.save(k_a, _FakeKVModel(12, fill=3))
                t0 = time.monotonic()
                cache.save(k_b, _FakeKVModel(12, fill=4))  # evicts k_a to async spill queue
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self.assertLess(elapsed_ms, 50.0)
                self.assertTrue(entered.wait(timeout=1.0))

                # k_a was evicted from RAM _entries, writer is blocked, yet lookup hits pending_by_hash in RAM!
                self.assertNotIn(k_a, cache._entries)
                snap = cache.lookup(k_a + (999,))
                self.assertIsNotNone(snap)
                self.assertEqual(snap.keys, k_a)
                self.assertEqual(cache.disk_hits, 0)

                release.set()
                cache.flush_to_disk(timeout_s=2.0)
                self.assertIn(k_a, cache._disk_index)
                self.assertIn(k_b, cache._disk_index)

    def test_async_spill_backpressure_drops_oldest_non_root_never_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_bp")
            first_started = threading.Event()
            release = threading.Event()
            orig_persist = cache._persist_snapshot_to_disk
            calls = 0

            def _slow_persist(snap, *, is_root, model_fingerprint=None):
                nonlocal calls
                calls += 1
                if calls == 1:
                    first_started.set()
                    release.wait(timeout=2.0)
                return orig_persist(snap, is_root=is_root, model_fingerprint=model_fingerprint)

            with mock.patch.object(cache, "_persist_snapshot_to_disk", side_effect=_slow_persist):
                k_blocker = tuple(range(1, 13))
                k_root = tuple(range(50, 62))
                k_1 = tuple(range(100, 112))
                k_2 = tuple(range(200, 212))
                k_3 = tuple(range(300, 312))
                k_4 = tuple(range(400, 412))

                # Evict k_blocker so worker is blocked on item #1 while we enqueue root + 3 non-roots
                cache.save(k_blocker, _FakeKVModel(12, fill=1))
                cache.save(k_1, _FakeKVModel(12, fill=2))
                self.assertTrue(first_started.wait(timeout=1.0))

                # Enqueue root + 3 non-root spills while worker is blocked (maxsize=2 drops k_1, keeps root + k_2 + k_3)
                cache.save(k_root, _FakeKVModel(12, fill=9), is_root=True)
                cache.save(k_2, _FakeKVModel(12, fill=3))  # evicts k_1 -> queued
                cache.save(k_3, _FakeKVModel(12, fill=4))  # evicts k_2 -> queued
                cache.save(k_4, _FakeKVModel(12, fill=5))  # evicts k_3 -> drops k_1, keeps k_2 + k_3

                release.set()
                cache.flush_to_disk(timeout_s=2.0)
                self.assertIn(k_root, cache._disk_index)
                self.assertNotIn(k_1, cache._disk_index)
                self.assertIn(k_2, cache._disk_index)
                self.assertIn(k_3, cache._disk_index)

    def test_model_fingerprint_switch_isolates_pending_and_inflight_spills(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_a")
            entered = threading.Event()
            release = threading.Event()
            orig_persist = cache._persist_snapshot_to_disk
            first = True

            def _blocked_first(snap, *, is_root, model_fingerprint=None):
                nonlocal first
                if first:
                    first = False
                    entered.set()
                    release.wait(timeout=2.0)
                return orig_persist(snap, is_root=is_root, model_fingerprint=model_fingerprint)

            with mock.patch.object(cache, "_persist_snapshot_to_disk", side_effect=_blocked_first):
                k_inflight = tuple(range(10, 22))
                k_queued = tuple(range(100, 112))
                k_latest = tuple(range(200, 212))
                cache.save(k_inflight, _FakeKVModel(12, fill=1))
                cache.save(k_queued, _FakeKVModel(12, fill=2))  # evicts k_inflight -> in-flight
                self.assertTrue(entered.wait(timeout=1.0))
                cache.save(k_latest, _FakeKVModel(12, fill=3))  # evicts k_queued -> queued for fp_a

                # Test set_model_fingerprint() isolation independently before calling clear()
                cache.set_model_fingerprint("fp_b")
                cache.clear()
                # Under fp_b, neither pending nor in-flight fp_a snapshots may be returned
                self.assertIsNone(cache.lookup(k_inflight + (999,)))
                self.assertIsNone(cache.lookup(k_queued + (999,)))

                release.set()
                cache.flush_to_disk(timeout_s=2.0)
                self.assertNotIn(k_inflight, cache._disk_index)
                self.assertNotIn(k_queued, cache._disk_index)

            meta_files = list(Path(td).glob("*.json"))
            self.assertEqual(len(meta_files), 1)
            meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
            self.assertEqual(meta["model_fingerprint"], "fp_a")
            self.assertEqual(meta["keys"], list(k_inflight))

            # Switching back to fp_a finds the in-flight snapshot but not the dropped queued one
            cache.set_model_fingerprint("fp_a")
            self.assertIn(k_inflight, cache._disk_index)
            self.assertNotIn(k_queued, cache._disk_index)

    def test_idle_spill_worker_releases_snapshot_references(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_gc")
            k1 = tuple(range(10, 22))
            k2 = tuple(range(100, 112))
            cache.save(k1, _FakeKVModel(12, fill=1))
            snap_ref = weakref.ref(cache._entries[k1])
            cache.save(k2, _FakeKVModel(12, fill=2))  # evicts k1 to async spill worker
            cache.flush_to_disk(timeout_s=2.0)
            self.assertIsNotNone(cache._spill_thread)
            assert cache._spill_thread is not None
            self.assertTrue(cache._spill_thread.is_alive())
            cache.clear()
            gc.collect()
            self.assertIsNone(snap_ref())

    def test_non_root_spill_skipped_when_cannot_fit_disk_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # (a) Budget smaller than a single non-root entry -> skip write completely
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=1, model_fingerprint="fp_tiny")
            cache.disk_max_bytes = 1024
            cache.save(tuple(range(10, 22)), _FakeKVModel(12, fill=1))
            cache.flush_to_disk(timeout_s=2.0)
            self.assertEqual(cache.disk_writes, 0)
            self.assertEqual(list(Path(td).glob("*.safetensors")), [])

        with tempfile.TemporaryDirectory() as td:
            # (b) Protected root leaves insufficient room for a non-root entry -> root kept, non-root skipped
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=1, model_fingerprint="fp_tight")
            k_root = tuple(range(1, 13))
            cache.save(k_root, _FakeKVModel(12, fill=1), is_root=True)
            cache.flush_to_disk(timeout_s=2.0)
            root_size = cache._disk_total_bytes
            self.assertGreater(root_size, 0)

            cache.disk_max_bytes = root_size + 512
            k_non_root = tuple(range(100, 112))
            cache.save(k_non_root, _FakeKVModel(12, fill=2))
            cache.flush_to_disk(timeout_s=2.0)
            self.assertIn(k_root, cache._disk_index)
            self.assertNotIn(k_non_root, cache._disk_index)
            self.assertEqual(len(list(Path(td).glob("*.safetensors"))), 1)
            self.assertEqual(cache._disk_total_bytes, root_size)

    def test_spill_enqueue_offloads_to_cpu_and_reclamation_clears_queued_spills(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_vram")
            entered = threading.Event()
            release = threading.Event()
            orig_persist = cache._persist_snapshot_to_disk
            orig_offload = HybridPrefixCache._offload_snapshot_to_cpu
            offload_calls = 0

            def _sim_gpu_offload(snap):
                nonlocal offload_calls
                offload_calls += 1
                cloned, _ = orig_offload(snap)
                # Return a distinct snapshot object to simulate moving a GPU snapshot into CPU RAM
                if cloned is snap:
                    from api_server.routes.openai import HybridPrefixSnapshot

                    return (
                        HybridPrefixSnapshot(
                            keys=snap.keys,
                            seq_len=snap.seq_len,
                            layer_states=snap.layer_states,
                            ple_state=snap.ple_state,
                            mtp_state=snap.mtp_state,
                            created_at=snap.created_at,
                        ),
                        True,
                    )
                return cloned, True

            first = True

            def _blocked_persist(snap, *, is_root, model_fingerprint=None):
                nonlocal first
                if first:
                    first = False
                    entered.set()
                    release.wait(timeout=2.0)
                return orig_persist(snap, is_root=is_root, model_fingerprint=model_fingerprint)

            with (
                mock.patch.object(
                    HybridPrefixCache,
                    "_offload_snapshot_to_cpu",
                    new=staticmethod(_sim_gpu_offload),
                ),
                mock.patch.object(cache, "_persist_snapshot_to_disk", new=_blocked_persist),
            ):
                k1 = tuple(range(10, 22))
                k2 = tuple(range(100, 112))
                k3 = tuple(range(200, 212))
                cache.save(k1, _FakeKVModel(12, fill=1))
                orig_snap_ref = weakref.ref(cache._entries[k1])
                cache.save(k2, _FakeKVModel(12, fill=2))  # evicts k1 -> offloads before worker runs
                self.assertTrue(entered.wait(timeout=1.0))
                self.assertGreaterEqual(offload_calls, 1)
                gc.collect()
                # Original snapshot must already be collectible even while worker is blocked mid-persist
                self.assertIsNone(orig_snap_ref())

                # Enqueue k2 behind blocked k1, then clear() -> drops queued k2 from queue and pending map
                cache.save(k3, _FakeKVModel(12, fill=3))
                self.assertEqual(len(cache._spill_non_root_queue), 1)
                cleared = cache.clear()
                self.assertGreaterEqual(cleared, 2)
                self.assertIsNone(cache._spill_root_slot)
                self.assertEqual(len(cache._spill_non_root_queue), 0)
                self.assertIsNone(cache.lookup(k2 + (999,)))

                release.set()
                cache.flush_to_disk(timeout_s=2.0)
                self.assertIn(k1, cache._disk_index)
                self.assertNotIn(k2, cache._disk_index)

                # Defensive offload_to_cpu() also replaces any non-CPU snapshot in queue/pending map
                fake_k = tuple(range(300, 312))
                cache.save(fake_k, _FakeKVModel(12, fill=4))
                raw_snap = cache._entries.pop(fake_k)
                with cache._spill_lock:
                    fake_h = cache._disk_key_hash(cache._encode_keys(fake_k), cache.model_fingerprint)
                    cache._spill_non_root_queue.append((fake_h, raw_snap, cache.model_fingerprint))
                    cache._pending_by_hash[fake_h] = (raw_snap, False, cache.model_fingerprint)
                self.assertGreaterEqual(cache.offload_to_cpu(), 1)
                with cache._spill_lock:
                    q_snap = cache._spill_non_root_queue[0][1]
                    p_snap = cache._pending_by_hash[fake_h][0]
                self.assertIsNot(q_snap, raw_snap)
                self.assertIs(q_snap, p_snap)
                cache.clear()

    def test_lookup_prefers_longer_disk_prefix_over_shorter_pending_spill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_order")
            k_long = tuple(range(10, 34))  # 24 tokens
            k_short = k_long[:12]  # 12 tokens
            k_other = tuple(range(500, 512))

            # Persist k_long (24 tokens) to disk, then drop it from RAM
            cache.save(k_long, _FakeKVModel(24, fill=7))
            cache.flush_to_disk(timeout_s=2.0)
            self.assertIn(k_long, cache._disk_index)
            cache.clear()

            # Block the spill worker while k_short (12 tokens) is pending in memory
            entered = threading.Event()
            release = threading.Event()
            orig_persist = cache._persist_snapshot_to_disk

            def _blocked_persist(snap, *, is_root, model_fingerprint=None):
                entered.set()
                release.wait(timeout=2.0)
                return orig_persist(snap, is_root=is_root, model_fingerprint=model_fingerprint)

            with mock.patch.object(cache, "_persist_snapshot_to_disk", side_effect=_blocked_persist):
                cache.save(k_short, _FakeKVModel(12, fill=1))
                cache.save(k_other, _FakeKVModel(12, fill=2))  # evicts k_short -> pending
                self.assertTrue(entered.wait(timeout=1.0))

                snap = cache.lookup(k_long + (999,))
                self.assertIsNotNone(snap)
                assert snap is not None
                self.assertEqual(snap.keys, k_long)
                self.assertEqual(cache.disk_hits, 1)

                release.set()
                cache.flush_to_disk(timeout_s=2.0)

    def test_concurrent_persist_deduplicates_size_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = HybridPrefixCache(max_slots=1, disk_dir=td, disk_max_mb=64, model_fingerprint="fp_dup")
            k_root = tuple(range(1, 13))
            cache.save(k_root, _FakeKVModel(12, fill=5), is_root=True)
            snap = cache._root_entries[k_root]
            cache.flush_to_disk(timeout_s=2.0)
            # Reset in-memory index so both threads pass initial existence checks concurrently
            expected_size = cache._disk_total_bytes
            cache._disk_all_entries.clear()
            cache._disk_index.clear()
            cache._disk_total_bytes = 0
            cache.disk_writes = 0
            for p in Path(td).glob("*"):
                p.unlink(missing_ok=True)

            barrier = threading.Barrier(2)
            orig_save = __import__("safetensors.torch", fromlist=["save_file"]).save_file

            def _synced_save(tensors, path):
                out = orig_save(tensors, path)
                barrier.wait(timeout=2.0)
                return out

            results: list[bool] = []
            errors: list[Exception] = []

            def _worker():
                try:
                    results.append(cache._persist_snapshot_to_disk(snap, is_root=True, model_fingerprint="fp_dup"))
                except Exception as exc:
                    errors.append(exc)

            with mock.patch("safetensors.torch.save_file", side_effect=_synced_save):
                t1 = threading.Thread(target=_worker)
                t2 = threading.Thread(target=_worker)
                t1.start()
                t2.start()
                t1.join(timeout=3.0)
                t2.join(timeout=3.0)

            self.assertEqual(errors, [])
            self.assertEqual(sorted(results), [False, True])
            self.assertEqual(cache.disk_writes, 1)
            self.assertEqual(cache._disk_total_bytes, expected_size)


if __name__ == "__main__":
    unittest.main()
