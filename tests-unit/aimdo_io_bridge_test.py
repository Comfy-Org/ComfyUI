"""CPU unit tests for comfy.aimdo_io_bridge.

Runs under ``CUDA_VISIBLE_DEVICES=""`` and exercises:
  - ``comfy.memory_management.set_ram_cache_release_state()`` / ``extra_ram_release()``
  - ``RamCacheReleaseBridge`` & ``DirectNvmeDemandPager`` (with ``mincore == 0`` on Linux)
  - ``RamGatedDontneed`` pressure gating and thread-safe bounded ``HostPool``
  - ``AimdoBatchFileReader`` private ``CFUNCTYPE`` bridge, fallback, and ``configure_aimdo_cold_bypass``
  - ``ZeroCommitPleMmapReader`` (``MAP_NORESERVE``, ``MADV_DONTNEED``, ``mincore``, fallback path)
"""

from __future__ import annotations

import ctypes
import mmap
import os
import platform
import tempfile
import threading
from pathlib import Path

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.aimdo_io_bridge as aimdo_io_bridge
import comfy.memory_management as memory_management
from comfy.aimdo_io_bridge import (
    AIMDO_DONTNEED_AVAIL_MIB_ENV,
    AIMDO_FORCE_COLD_ENV,
    HOST_POOL_DEFAULT_CAP_BYTES,
    MIB,
    AimdoBatchFileReader,
    DirectNvmeDemandPager,
    HostPool,
    HostPoolExhausted,
    RamCacheReleaseBridge,
    RamGatedDontneed,
    ZeroCommitPleMmapReader,
    aimdo_read_file_batch,
    check_file_mincore_resident_pages,
    configure_aimdo_cold_bypass,
    read_host_ram_pressure,
)

_TMPFS_MAGIC = 0x01021994


def _is_tmpfs_path(path: Path) -> bool:
    """Return True if path resides on Linux tmpfs (where DONTNEED cannot drop RAM-backed pages)."""
    if platform.system() != "Linux":
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        buf = ctypes.create_string_buffer(256)
        if libc.statfs(os.fsencode(path), buf) != 0:
            return False
        f_type = ctypes.c_long.from_buffer(buf, 0).value
        return (f_type & 0xFFFFFFFF) == _TMPFS_MAGIC
    except Exception:
        return False


def test_ram_cache_hooks_real_comfy_extra_ram_release():
    avail_ram = [64 * MIB]
    mgr = RamCacheReleaseBridge(headroom_bytes=8 * MIB, avail_ram_fn=lambda: avail_ram[0])
    try:
        mgr.register_with_comfy(headroom=8 * MIB)
        assert memory_management.extra_ram_release_callback is mgr._chained_callback
        assert memory_management.RAM_CACHE_HEADROOM == 8 * MIB

        mgr.allocate_slab("ple_16m", 16 * MIB, touch_pages=True)
        mgr.allocate_slab("moe_16m", 16 * MIB, touch_pages=True)
        assert mgr.allocated_bytes == 32 * MIB

        # When available RAM already meets target, no slabs are freed
        assert memory_management.extra_ram_release(32 * MIB) == 0
        assert mgr.allocated_bytes == 32 * MIB

        # Under RAM pressure (avail < target), real extra_ram_release frees the shortfall
        avail_ram[0] = 0
        freed = memory_management.extra_ram_release(32 * MIB)
        assert freed == 32 * MIB
        assert mgr.allocated_bytes == 0

        # Direct NVMe demand pager works with explicit cold_shard_mincore_zero=True
        with tempfile.TemporaryDirectory(prefix="comfy_aimdo_io_test_") as td:
            cold_path = Path(td) / "cold_ple.bin"
            pager = DirectNvmeDemandPager(cold_path, cold_shard_mincore_zero=True)
            payload = b"COMFY_DIRECT_NVME_PLE_ROW_" * 512
            aligned_len = pager.write_aligned_fixture(payload)
            got, used_direct = pager.read_aligned_direct(0, aligned_len)
            assert got[: len(payload)] == payload
            if platform.system() == "Linux":
                if not _is_tmpfs_path(cold_path):
                    assert used_direct is True
                    assert check_file_mincore_resident_pages(cold_path) == 0
    finally:
        mgr.close()


def test_ram_gated_dontneed_and_host_pool_cap():
    pressure = [0.10]
    gate = RamGatedDontneed(threshold=0.85, pressure_fn=lambda: pressure[0])
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="threshold"):
            RamGatedDontneed(threshold=bad)
    assert 0.0 <= read_host_ram_pressure() <= 1.0

    with tempfile.TemporaryDirectory(prefix="comfy_dontneed_gate_") as td:
        fpath = Path(td) / "f.bin"
        fpath.write_bytes(b"\x00" * 8192)
        fd = os.open(str(fpath), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            assert gate.fadvise_dontneed(fd, 0, 8192) is False  # low pressure -> never issued
            assert gate.issued == 0 and gate.skipped == 1
            pressure[0] = 0.95
            expect = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
            assert gate.fadvise_dontneed(fd, 0, 8192) is expect
        finally:
            os.close(fd)

    mm = mmap.mmap(-1, 4096)
    try:
        pressure[0] = 0.10
        assert gate.madvise_dontneed(mm) is False
        pressure[0] = 0.99
        assert gate.madvise_dontneed(mm) is hasattr(mm, "madvise")
    finally:
        mm.close()

    # RamCacheReleaseBridge release is RAM-gated (still frees bytes via munmap)
    pressure[0] = 0.10
    gate2 = RamGatedDontneed(threshold=0.85, pressure_fn=lambda: pressure[0])
    mgr = RamCacheReleaseBridge(dontneed_gate=gate2)
    try:
        mgr.allocate_slab("a", 4 * MIB)
        assert mgr.release_ram(4 * MIB) == 4 * MIB
        assert gate2.issued == 0 and gate2.skipped == 1
        assert mgr.host_pool.cap_bytes == HOST_POOL_DEFAULT_CAP_BYTES == 64 * MIB
    finally:
        mgr.close()

    # Bounded HostPool (default cap 64 MiB)
    hp = HostPool()
    assert hp.cap_bytes == 64 * MIB
    a = hp.acquire(32 * MIB)
    b = hp.acquire(32 * MIB)
    with pytest.raises(HostPoolExhausted):
        hp.acquire(1)
    hp.release(a)
    c = hp.acquire(32 * MIB, zero=True)
    assert c is a
    assert hp.allocated_bytes == 64 * MIB
    hp.release(b)
    hp.release(c)
    assert hp.live_bytes == 0
    assert hp.cached_bytes == 64 * MIB
    assert hp.clear() == 64 * MIB
    assert hp.allocated_bytes == 0


def test_aimdo_read_batch_dispatch_fallback_and_cold_bypass():
    # 1) RAM-pressure cold-bypass env wiring & ABI signature check
    assert aimdo_io_bridge._AIMDO_SET_COLD_POLICY_CFUNC._argtypes_ == (
        ctypes.c_int,
        ctypes.c_uint64,
    )
    assert aimdo_io_bridge._AIMDO_SET_COLD_POLICY_CFUNC._restype_ is None

    env: dict[str, str] = {}
    res_env = configure_aimdo_cold_bypass(4096, force_cold=False, env=env)
    assert res_env[AIMDO_DONTNEED_AVAIL_MIB_ENV] == "4096"
    assert res_env[AIMDO_FORCE_COLD_ENV] == "0"
    res_env2 = configure_aimdo_cold_bypass(0, force_cold=True, env=env)
    assert res_env2[AIMDO_DONTNEED_AVAIL_MIB_ENV] == "0"
    assert res_env2[AIMDO_FORCE_COLD_ENV] == "1"
    with pytest.raises(ValueError, match="avail_mib_threshold"):
        configure_aimdo_cold_bypass(-1, env=env)
    with pytest.raises(ValueError, match="not bool"):
        configure_aimdo_cold_bypass(True, env=env)

    # 2) Unified comfy-aimdo hostbuf_file_reader_read_batch dispatch
    batch_calls: list[dict[str, object]] = []

    class _ModernAimdoLib:
        def hostbuf_file_reader_read_batch(
            self, device, handle, offsets, sizes, dptrs, count, stream, mark_cold
        ):
            batch_calls.append(
                {
                    "device": device,
                    "handle": handle,
                    "offsets": [offsets[i] for i in range(count)],
                    "sizes": [sizes[i] for i in range(count)],
                    "dptrs": [dptrs[i] for i in range(count)],
                    "count": count,
                    "stream": stream,
                    "mark_cold": mark_cold,
                }
            )
            return True

        def hostbuf_file_reader_read(self, *args):
            raise AssertionError("single-item fallback should not be called when read_batch exists")

    items = [(0, 4096, 0x100000), (8192, 16384, 0x200000), (32768, 0, 0)]
    modern = AimdoBatchFileReader(lib=_ModernAimdoLib())
    assert modern.has_read_batch is True
    assert modern.available is True
    out = modern.read_batch(7, items, device=0, stream=0xABCD, mark_cold=True, is_os_handle=True)
    assert out == {
        "ok": True,
        "mode": "aimdo_read_batch",
        "count": 3,
        "dispatched_nonzero": 2,
        "total_bytes": 20480,
    }
    assert len(batch_calls) == 1
    assert batch_calls[0]["offsets"] == [0, 8192]
    assert batch_calls[0]["sizes"] == [4096, 16384]
    assert batch_calls[0]["dptrs"] == [0x100000, 0x200000]
    assert batch_calls[0]["stream"] == 0xABCD
    assert batch_calls[0]["mark_cold"] is True

    # Empty batch is a clean no-op
    assert modern.read_batch(7, [], is_os_handle=True)["mode"] == "noop"

    # 3) Automatic single-item fallback on older comfy-aimdo lacking read_batch
    single_calls: list[tuple[int, int, int, int, object, int, bool]] = []

    class _LegacyAimdoLib:
        def hostbuf_file_reader_read(
            self, device, handle, file_offset, size, stream, device_ptr, mark_cold
        ):
            single_calls.append((device, handle, file_offset, size, stream, device_ptr, mark_cold))
            return True

    out_legacy = aimdo_read_file_batch(
        9, items, device=1, stream=0, mark_cold=False, lib=_LegacyAimdoLib(), is_os_handle=True
    )
    assert out_legacy["ok"] is True
    assert out_legacy["mode"] == "aimdo_single_fallback"
    assert out_legacy["dispatched_nonzero"] == 2
    assert single_calls == [
        (1, 9, 0, 4096, None, 0x100000, False),
        (1, 9, 8192, 16384, None, 0x200000, False),
    ]

    # 4) Graceful degradation when comfy-aimdo is absent
    absent = AimdoBatchFileReader(lib=None, auto_load=False)
    assert absent.available is False
    degraded = absent.read_batch(7, items, allow_unavailable=True)
    assert degraded["ok"] is False
    assert degraded["mode"] == "unavailable"
    with pytest.raises(RuntimeError, match="unavailable"):
        absent.read_batch(7, items, allow_unavailable=False)

    # Input validation
    with pytest.raises(ValueError, match="device_ptr"):
        modern.read_batch(7, [(0, 4096, 0)], is_os_handle=True)


def test_zero_commit_ple_mmap_reader_integrity_and_dontneed():
    row_bytes = 128
    n_rows = 2048  # 256 KiB synthetic PLE table
    payload = bytes(((i * 37 + 11) & 0xFF) for i in range(n_rows * row_bytes))

    with tempfile.TemporaryDirectory(prefix="comfy_ple_mmap_") as td:
        ple_path = Path(td) / "ple_table.bin"
        with open(ple_path, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())

        # 1) Primary Linux MAP_NORESERVE path (or OS fallback on non-Linux)
        with ZeroCommitPleMmapReader(ple_path) as reader:
            if platform.system() == "Linux":
                assert reader.uses_map_noreserve is True
                assert reader.backend == "linux_mmap_noreserve"
            assert reader.base_addr > 0

            sample_offsets = [0, 128, 4096, 65536, (n_rows - 1) * row_bytes]
            gathered = reader.gather_rows(sample_offsets, row_bytes)
            expected = b"".join(payload[off : off + row_bytes] for off in sample_offsets)
            corrupt = sum(1 for a, b in zip(gathered, expected) if a != b)
            assert corrupt == 0
            assert gathered == expected

            rel = reader.release_dontneed()
            if platform.system() == "Linux":
                assert reader.dontneed_calls == 1
                assert rel["madvise_ok"] is True
                assert rel["fadvise_ok"] is True
                if not _is_tmpfs_path(ple_path):
                    assert reader.resident_pages() == 0
            else:
                assert reader.dontneed_calls == 0

            # Still readable after MADV_DONTNEED (demand-faults cleanly with 0 corrupt bytes)
            assert reader.gather_rows(sample_offsets, row_bytes) == expected

        # 2) Sub-range window & Windows/fallback mmap path
        with ZeroCommitPleMmapReader(
            ple_path, offset=4096, length=65536, force_fallback=True
        ) as fb_reader:
            assert fb_reader.uses_map_noreserve is False
            win_offsets = [4096, 4096 + 128, 4096 + 32768]
            got_fb = fb_reader.gather_rows(win_offsets, row_bytes)
            exp_fb = b"".join(payload[off : off + row_bytes] for off in win_offsets)
            assert got_fb == exp_fb
            rel_fb = fb_reader.release_dontneed()
            if platform.system() == "Linux":
                assert rel_fb["madvise_ok"] is True and rel_fb["fadvise_ok"] is True
                assert fb_reader.dontneed_calls == 1
            else:
                assert rel_fb == {"madvise_ok": False, "fadvise_ok": False}
                assert fb_reader.dontneed_calls == 0


def test_hostpool_thread_safety_file_handle_validation_and_ple_mincore():
    # HostPool FIFO eviction, resized buffer rejection, thread safety
    hp = HostPool(cap_bytes=8192)
    b1 = hp.acquire(4096)
    b2 = hp.acquire(4096)
    hp.release(b1)
    hp.release(b2)
    # Acquiring 4096 reuses b1 (FIFO)
    b1_again = hp.acquire(4096)
    assert b1_again is b1
    hp.release(b1_again)
    # Acquiring 8192 evicts FIFO and succeeds
    b3 = hp.acquire(8192)
    b3.extend(b"\x00" * 16)
    with pytest.raises(ValueError, match="resized"):
        hp.release(b3)
    assert hp.live_bytes == 0  # pool accounting stayed consistent

    errs: list[BaseException] = []

    def _pool_worker():
        try:
            for _ in range(40):
                buf = hp.acquire(1024)
                hp.release(buf)
        except BaseException as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_pool_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs

    # bool rejected by _resolve_file_handle
    with pytest.raises(TypeError, match="not bool"):
        aimdo_io_bridge._resolve_file_handle(True)

    # ZeroCommitPleMmapReader read-only base_addr works + resident_pages alignment & bounds
    with tempfile.TemporaryDirectory(prefix="comfy_ple_bounds_") as td:
        p = Path(td) / "ple.bin"
        data = bytes((i * 17) & 0xFF for i in range(16384))
        with open(p, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        with ZeroCommitPleMmapReader(p, offset=4096, length=8192, force_fallback=True) as fb:
            assert fb.base_addr > 0
            assert fb.read_slice(4096, 64) == data[4096 : 4096 + 64]
        with ZeroCommitPleMmapReader(p) as r:
            if platform.system() == "Linux":
                # Touch page 1 via unaligned read spanning page 0 tail -> page 1 head
                _ = r.read_slice(4090, 20)
                assert r.resident_pages(4090, 20) >= 1
                with pytest.raises(ValueError, match="out of range"):
                    r.resident_pages(999999, 4096)


def test_ram_cache_chaining_headroom_and_unregister_safety():
    orig_cb = memory_management.extra_ram_release_callback
    orig_hr = memory_management.RAM_CACHE_HEADROOM
    prev_calls: list[tuple[int, bool]] = []
    avail_ram = [2 * MIB]

    def prev_cb(target: int, free_active: bool = False) -> int:
        prev_calls.append((target, free_active))
        avail_ram[0] += 4 * MIB
        return 4 * MIB

    try:
        memory_management.set_ram_cache_release_state(prev_cb, 32 * MIB)
        mgr = RamCacheReleaseBridge(headroom_bytes=4 * MIB, avail_ram_fn=lambda: avail_ram[0])
        mgr.allocate_slab("s1", 8 * MIB, touch_pages=False)

        # Register without explicit headroom -> leaves RAM_CACHE_HEADROOM untouched
        mgr.register_with_comfy()
        assert memory_management.RAM_CACHE_HEADROOM == 32 * MIB

        # If prev_cb raises available RAM >= target, mgr frees 0 slabs
        avail_ram[0] = 8 * MIB
        freed_enough = memory_management.extra_ram_release(10 * MIB, free_active=False)
        assert prev_calls == [(10 * MIB, False)]
        assert freed_enough == 4 * MIB  # avail became 12 MiB >= 10 MiB -> mgr untouched
        assert mgr.allocated_bytes == 8 * MIB

        # When avail is still < target after prev_cb, mgr frees slabs for the shortfall
        avail_ram[0] = 2 * MIB
        freed = memory_management.extra_ram_release(10 * MIB, free_active=True)
        assert prev_calls[-1] == (10 * MIB, True)
        assert freed == 12 * MIB  # 4 MiB from prev_cb (avail->6 MiB < 10 MiB) + 8 MiB slab from mgr
        assert mgr.allocated_bytes == 0

        # If execution.py replaces the global callback at a prompt boundary,
        # calling register_with_comfy() again cleanly re-chains onto the new callback
        one_arg_calls: list[int] = []

        def legacy_one_arg_cb(target: int) -> int:
            one_arg_calls.append(target)
            return 2 * MIB

        memory_management.set_ram_cache_release_state(legacy_one_arg_cb, 64 * MIB)
        mgr.register_with_comfy()
        mgr.allocate_slab("s2", 4 * MIB, touch_pages=False)
        avail_ram[0] = 0
        freed_rechained = memory_management.extra_ram_release(4 * MIB, free_active=True)
        assert one_arg_calls == [4 * MIB]
        assert freed_rechained == 6 * MIB
        assert mgr.allocated_bytes == 0

        # If another caller overwrites the global callback, unregister must NOT clobber it
        other_cb = lambda target, free_active=False: 0
        memory_management.set_ram_cache_release_state(other_cb, 64 * MIB)
        mgr.unregister_from_comfy()
        assert memory_management.extra_ram_release_callback is other_cb
        assert memory_management.RAM_CACHE_HEADROOM == 64 * MIB

        # Normal unregister restores prev_cb when our wrapper is still installed
        memory_management.set_ram_cache_release_state(prev_cb, 32 * MIB)
        mgr.register_with_comfy()
        mgr.unregister_from_comfy()
        assert memory_management.extra_ram_release_callback is prev_cb
        assert memory_management.RAM_CACHE_HEADROOM == 32 * MIB
        mgr.close()
    finally:
        memory_management.set_ram_cache_release_state(orig_cb, orig_hr)


def test_release_ram_nonpositive_release_all_and_thread_safety():
    mgr = RamCacheReleaseBridge()
    try:
        mgr.allocate_slab("a", 2 * MIB, touch_pages=False)
        mgr.allocate_slab("b", 2 * MIB, touch_pages=False)
        assert mgr.release_ram(0) == 0
        assert mgr.release_ram(-1024) == 0
        assert mgr.allocated_bytes == 4 * MIB
        assert mgr.release_all() == 4 * MIB
        assert mgr.allocated_bytes == 0

        # Concurrent allocate_slab / release_ram safety
        errors: list[BaseException] = []

        def allocator():
            try:
                for i in range(15):
                    mgr.allocate_slab(f"t_{i}", 4096, touch_pages=False)
            except BaseException as exc:
                errors.append(exc)

        def releaser():
            try:
                for _ in range(15):
                    mgr.release_ram(4096)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=allocator), threading.Thread(target=releaser)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
    finally:
        mgr.close()
        assert mgr.allocated_bytes == 0


def test_direct_pager_defaults_short_reads_zero_len_and_mincore_non_owned(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="comfy_direct_p1_") as td:
        p = Path(td) / "shard.bin"
        gate = RamGatedDontneed(threshold=0.85, pressure_fn=lambda: 0.10)
        pager = DirectNvmeDemandPager(p, dontneed_gate=gate)
        assert pager.cold_shard_mincore_zero is False

        payload = b"ABCD" * 1024  # 4096 bytes
        pager.write_aligned_fixture(payload)

        # length == 0 returns empty bytes without calling mmap(-1, 0)
        data0, used0 = pager.read_aligned_direct(0, 0)
        assert data0 == b""
        assert used0 is False

        # Normal aligned read goes through RAM gate when cold_shard_mincore_zero=False
        data, _ = pager.read_aligned_direct(0, 4096)
        assert data == payload
        assert gate.skipped >= 1 and gate.issued == 0

        # Unexpected short read raises EOFError by default, succeeds with allow_short=True
        with pytest.raises(EOFError):
            pager.read_aligned_direct(0, 8192)
        short_data, _ = pager.read_aligned_direct(0, 8192, allow_short=True)
        assert short_data == payload

        # Non-owned read-only file returns -1 from mincore helper on Linux
        if platform.system() == "Linux":
            st = p.stat()
            monkeypatch.setattr(os, "geteuid", lambda: st.st_uid + 1)
            monkeypatch.setattr(os, "access", lambda _path, _mode: False)
            assert check_file_mincore_resident_pages(p) == -1


def test_configure_aimdo_cold_bypass_no_arg_does_not_overwrite(monkeypatch):
    setter_calls: list[tuple[int, int]] = []

    class _FakeCdLL(ctypes.CDLL):
        def __init__(self):
            pass

    fake_lib = _FakeCdLL()
    monkeypatch.setattr(
        aimdo_io_bridge,
        "_bind_private_cfunc",
        lambda _lib, _sym, _cfunc: (lambda f, t: setter_calls.append((int(f.value), int(t.value)))),
    )
    monkeypatch.delenv(AIMDO_DONTNEED_AVAIL_MIB_ENV, raising=False)
    monkeypatch.delenv(AIMDO_FORCE_COLD_ENV, raising=False)
    monkeypatch.setattr(aimdo_io_bridge, "_LAST_COLD_POLICY_FORCE", None)
    monkeypatch.setattr(aimdo_io_bridge, "_LAST_COLD_POLICY_THRESH", None)

    # No-arg call must NOT invoke C setter
    configure_aimdo_cold_bypass(lib=fake_lib)
    assert setter_calls == []

    # Setting threshold invokes setter once
    configure_aimdo_cold_bypass(2048, lib=fake_lib)
    assert setter_calls == [(0, 2048)]

    # Setting only force_cold preserves previous threshold (2048) instead of pushing 0
    monkeypatch.delenv(AIMDO_DONTNEED_AVAIL_MIB_ENV, raising=False)
    configure_aimdo_cold_bypass(force_cold=True, lib=fake_lib)
    assert setter_calls[-1] == (1, 2048)


def test_ram_release_dispatcher_out_of_order_close_and_no_typeerror_retry():
    import gc
    import weakref

    orig_cb = memory_management.extra_ram_release_callback
    orig_hr = memory_management.RAM_CACHE_HEADROOM
    base_calls: list[tuple[int, bool]] = []

    def base_cb(target: int, free_active: bool = False) -> int:
        base_calls.append((target, free_active))
        return 0

    try:
        memory_management.set_ram_cache_release_state(base_cb, 32 * MIB)
        avail_ram = [0]
        bridge_a = RamCacheReleaseBridge(avail_ram_fn=lambda: avail_ram[0])
        bridge_b = RamCacheReleaseBridge(avail_ram_fn=lambda: avail_ram[0])
        ref_a = weakref.ref(bridge_a)

        bridge_a.allocate_slab("a1", 4 * MIB, touch_pages=False)
        bridge_b.allocate_slab("b1", 4 * MIB, touch_pages=False)

        # Register A (with custom headroom) then B
        bridge_a.register_with_comfy(headroom=12 * MIB)
        bridge_b.register_with_comfy()
        assert memory_management.RAM_CACHE_HEADROOM == 12 * MIB

        # Close A first while B remains registered
        bridge_a.close()
        del bridge_a
        gc.collect()
        assert ref_a() is None
        # A's explicit headroom is not leaked when no remaining bridge requested it
        assert memory_management.RAM_CACHE_HEADROOM == 32 * MIB

        # B still releases under pressure and base_cb is still called
        freed = memory_management.extra_ram_release(4 * MIB, free_active=True)
        assert freed == 4 * MIB
        assert bridge_b.allocated_bytes == 0
        assert base_calls == [(4 * MIB, True)]

        # Closing B (last bridge) restores original base_cb and headroom (never dead A)
        bridge_b.close()
        assert memory_management.extra_ram_release_callback is base_cb
        assert memory_management.RAM_CACHE_HEADROOM == 32 * MIB

        # A prev_cb that accepts free_active and raises TypeError internally must be
        # invoked exactly ONCE (no except TypeError retry masking the real error).
        boom_calls: list[tuple[int, bool]] = []

        def buggy_prev_cb(target: int, free_active: bool = False) -> int:
            boom_calls.append((target, free_active))
            raise TypeError("internal type error inside prev_cb")

        memory_management.set_ram_cache_release_state(buggy_prev_cb, 16 * MIB)
        bridge_c = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            bridge_c.register_with_comfy()
            with pytest.raises(TypeError, match="internal type error inside prev_cb"):
                memory_management.extra_ram_release(8 * MIB, free_active=True)
            assert boom_calls == [(8 * MIB, True)]
        finally:
            bridge_c.close()
        assert memory_management.extra_ram_release_callback is buggy_prev_cb
    finally:
        memory_management.set_ram_cache_release_state(orig_cb, orig_hr)


def test_ram_release_dispatcher_external_wrapper_reregistration_no_cycle():
    orig_cb = memory_management.extra_ram_release_callback
    orig_hr = memory_management.RAM_CACHE_HEADROOM
    call_order: list[str] = []

    def base_cb(target: int, free_active: bool = False) -> int:
        call_order.append("base")
        return 0

    try:
        memory_management.set_ram_cache_release_state(base_cb, 16 * MIB)
        bridge_a = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        bridge_b = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            bridge_a.allocate_slab("a1", 2 * MIB, touch_pages=False)
            bridge_b.allocate_slab("b1", 2 * MIB, touch_pages=False)

            bridge_a.register_with_comfy()
            cb1 = memory_management.extra_ram_release_callback
            assert cb1 is not None

            # External extension wraps the installed dispatcher and delegates to it.
            def ext_wrapper(target: int, free_active: bool = False) -> int:
                call_order.append("ext_wrapper")
                return cb1(target, free_active=free_active)

            memory_management.set_ram_cache_release_state(ext_wrapper, 16 * MIB)

            # Re-registering / registering another bridge installs a fresh dispatcher
            # and retires cb1 so ext_wrapper -> cb1 forwards only to base_cb (no cycle).
            bridge_b.register_with_comfy()
            cb2 = memory_management.extra_ram_release_callback
            assert cb2 is not None and cb2 is not cb1

            freed = memory_management.extra_ram_release(4 * MIB, free_active=True)
            assert freed == 4 * MIB
            assert bridge_a.allocated_bytes == 0
            assert bridge_b.allocated_bytes == 0
            assert call_order == ["ext_wrapper", "base"]
        finally:
            bridge_b.close()
            bridge_a.close()
        assert memory_management.extra_ram_release_callback is ext_wrapper
    finally:
        memory_management.set_ram_cache_release_state(orig_cb, orig_hr)


def test_ram_release_dispatcher_headroom_override_update_order():
    orig_cb = memory_management.extra_ram_release_callback
    orig_hr = memory_management.RAM_CACHE_HEADROOM

    try:
        memory_management.set_ram_cache_release_state(None, 5 * MIB)
        bridge_a = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        bridge_b = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        bridge_c = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            bridge_a.register_with_comfy(headroom=10 * MIB)
            assert memory_management.RAM_CACHE_HEADROOM == 10 * MIB

            bridge_b.register_with_comfy(headroom=20 * MIB)
            assert memory_management.RAM_CACHE_HEADROOM == 20 * MIB

            # Update A's headroom to 30 MiB: A is now the most recent override.
            bridge_a.register_with_comfy(headroom=30 * MIB)
            assert memory_management.RAM_CACHE_HEADROOM == 30 * MIB

            # Register and close C without a headroom override: must preserve 30 MiB, not revert to 20 MiB.
            bridge_c.register_with_comfy()
            assert memory_management.RAM_CACHE_HEADROOM == 30 * MIB
            bridge_c.close()
            assert memory_management.RAM_CACHE_HEADROOM == 30 * MIB

            # Closing A falls back to B's 20 MiB override.
            bridge_a.close()
            assert memory_management.RAM_CACHE_HEADROOM == 20 * MIB

            # Closing B restores the original 5 MiB headroom.
            bridge_b.close()
            assert memory_management.RAM_CACHE_HEADROOM == 5 * MIB
        finally:
            bridge_c.close()
            bridge_a.close()
            bridge_b.close()
    finally:
        memory_management.set_ram_cache_release_state(orig_cb, orig_hr)


def test_ram_release_dispatcher_external_wrapper_preserves_headroom_baseline():
    orig_cb = memory_management.extra_ram_release_callback
    orig_hr = memory_management.RAM_CACHE_HEADROOM
    gib = 1024 * MIB

    try:
        # Case 1: 1 GiB baseline -> 4 GiB override -> external wrapper replaces only callback
        # -> re-register without headroom -> close restores wrapper with 1 GiB baseline.
        memory_management.set_ram_cache_release_state(None, 1 * gib)
        bridge = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            bridge.register_with_comfy(headroom=4 * gib)
            assert memory_management.RAM_CACHE_HEADROOM == 4 * gib
            cb1 = memory_management.extra_ram_release_callback
            assert cb1 is not None

            def ext_wrapper(target: int, free_active: bool = False) -> int:
                return cb1(target, free_active=free_active)

            # External wrapper replaces only the callback (headroom stays at 4 GiB).
            memory_management.set_ram_cache_release_state(
                ext_wrapper, memory_management.RAM_CACHE_HEADROOM
            )

            bridge.register_with_comfy()
            assert memory_management.RAM_CACHE_HEADROOM == 4 * gib

            bridge.close()
            assert memory_management.extra_ram_release_callback is ext_wrapper
            assert memory_management.RAM_CACHE_HEADROOM == 1 * gib
        finally:
            bridge.close()

        # Case 2: External wrapper supplies a different headroom (2 GiB) -> adopt 2 GiB
        # as the new baseline and clear stale overrides.
        memory_management.set_ram_cache_release_state(None, 1 * gib)
        bridge2 = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            bridge2.register_with_comfy(headroom=4 * gib)
            assert memory_management.RAM_CACHE_HEADROOM == 4 * gib
            cb2 = memory_management.extra_ram_release_callback
            assert cb2 is not None

            def ext_wrapper_new_hr(target: int, free_active: bool = False) -> int:
                return cb2(target, free_active=free_active)

            memory_management.set_ram_cache_release_state(ext_wrapper_new_hr, 2 * gib)

            bridge2.register_with_comfy()
            assert memory_management.RAM_CACHE_HEADROOM == 2 * gib

            bridge2.close()
            assert memory_management.extra_ram_release_callback is ext_wrapper_new_hr
            assert memory_management.RAM_CACHE_HEADROOM == 2 * gib
        finally:
            bridge2.close()
    finally:
        memory_management.set_ram_cache_release_state(orig_cb, orig_hr)


def test_ram_release_dispatcher_independent_callback_and_headroom_ownership_on_close():
    orig_cb = memory_management.extra_ram_release_callback
    orig_hr = memory_management.RAM_CACHE_HEADROOM
    gib = 1024 * MIB

    def base_cb(target: int, free_active: bool = False) -> int:
        return 0

    try:
        # Case (a): 1 GiB -> 4 GiB -> external callback-only wrapper -> direct close
        # restores 1 GiB baseline while keeping the external callback wrapper.
        memory_management.set_ram_cache_release_state(base_cb, 1 * gib)
        bridge_a = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            bridge_a.register_with_comfy(headroom=4 * gib)
            cb1 = memory_management.extra_ram_release_callback
            assert cb1 is not None
            assert memory_management.RAM_CACHE_HEADROOM == 4 * gib

            def ext_wrapper(target: int, free_active: bool = False) -> int:
                return cb1(target, free_active=free_active)

            memory_management.set_ram_cache_release_state(
                ext_wrapper, memory_management.RAM_CACHE_HEADROOM
            )
            bridge_a.close()
            assert memory_management.extra_ram_release_callback is ext_wrapper
            assert memory_management.RAM_CACHE_HEADROOM == 1 * gib
        finally:
            bridge_a.close()

        # Case (b): External caller keeps dispatcher callback but changes headroom to 6 GiB
        # -> direct close restores base_cb while preserving the external 6 GiB headroom.
        memory_management.set_ram_cache_release_state(base_cb, 1 * gib)
        bridge_b = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            bridge_b.register_with_comfy(headroom=4 * gib)
            cb2 = memory_management.extra_ram_release_callback
            assert cb2 is not None
            assert memory_management.RAM_CACHE_HEADROOM == 4 * gib

            memory_management.set_ram_cache_release_state(cb2, 6 * gib)
            bridge_b.close()
            assert memory_management.extra_ram_release_callback is base_cb
            assert memory_management.RAM_CACHE_HEADROOM == 6 * gib
        finally:
            bridge_b.close()
    finally:
        memory_management.set_ram_cache_release_state(orig_cb, orig_hr)


def test_ram_release_dispatcher_first_override_captures_updated_baseline():
    orig_cb = memory_management.extra_ram_release_callback
    orig_hr = memory_management.RAM_CACHE_HEADROOM
    gib = 1024 * MIB

    def base_cb(target: int, free_active: bool = False) -> int:
        return 0

    try:
        memory_management.set_ram_cache_release_state(base_cb, 1 * gib)
        bridge = RamCacheReleaseBridge(avail_ram_fn=lambda: 0)
        try:
            # Register without an explicit headroom override at 1 GiB.
            bridge.register_with_comfy()
            cb = memory_management.extra_ram_release_callback
            assert cb is not None
            assert memory_management.RAM_CACHE_HEADROOM == 1 * gib

            # Externally update headroom to 6 GiB while keeping the dispatcher callback.
            memory_management.set_ram_cache_release_state(cb, 6 * gib)
            assert memory_management.RAM_CACHE_HEADROOM == 6 * gib

            # Re-register with the first explicit override (4 GiB) and then close:
            # closing must restore 6 GiB, not the stale 1 GiB from initial registration.
            bridge.register_with_comfy(headroom=4 * gib)
            assert memory_management.RAM_CACHE_HEADROOM == 4 * gib

            bridge.close()
            assert memory_management.extra_ram_release_callback is base_cb
            assert memory_management.RAM_CACHE_HEADROOM == 6 * gib
        finally:
            bridge.close()
    finally:
        memory_management.set_ram_cache_release_state(orig_cb, orig_hr)
