from __future__ import annotations

import gc
import logging
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management as mm
import comfy.ops
from comfy.text_encoders import qwen4


@pytest.fixture(autouse=True)
def _reset_wddm_guard_state(monkeypatch):
    monkeypatch.delenv("COMFY_WDDM_PIN_BUDGET_MIB", raising=False)
    monkeypatch.setattr(mm, "_WDDM_PINNED_BYTES", 0)
    monkeypatch.setattr(mm, "_WDDM_PIN_WARNED_BUDGET", False)
    monkeypatch.setattr(mm, "_WDDM_PIN_WARNED_ERROR", False)
    mm._WDDM_PIN_WARNED_INVALID_ENV.clear()
    yield
    gc.collect()
    mm._WDDM_PINNED_BYTES = 0
    mm._WDDM_PIN_WARNED_BUDGET = False
    mm._WDDM_PIN_WARNED_ERROR = False
    mm._WDDM_PIN_WARNED_INVALID_ENV.clear()


def _install_fake_pinning(monkeypatch, *, fail_exc=None):
    """Simulate CUDA pinned host memory on CPU-only runs without touching any GPU."""
    pinned_storages: weakref.WeakSet = weakref.WeakSet()
    orig_empty = torch.empty
    orig_zeros = torch.zeros

    def _mark_pinned(t: torch.Tensor) -> torch.Tensor:
        pinned_storages.add(t.untyped_storage())
        return t

    def fake_is_pinned(self, device=None):
        try:
            return self.untyped_storage() in pinned_storages
        except Exception:
            return False

    def fake_pin_memory(self, device=None):
        if fail_exc is not None:
            raise fail_exc
        if fake_is_pinned(self):
            return self
        return _mark_pinned(self.clone())

    def fake_empty(*size, **kwargs):
        want_pin = bool(kwargs.pop("pin_memory", False))
        if want_pin:
            if fail_exc is not None:
                raise fail_exc
            return _mark_pinned(orig_empty(*size, **kwargs))
        return orig_empty(*size, **kwargs)

    def fake_zeros(*size, **kwargs):
        want_pin = bool(kwargs.pop("pin_memory", False))
        if want_pin:
            if fail_exc is not None:
                raise fail_exc
            return _mark_pinned(orig_zeros(*size, **kwargs))
        return orig_zeros(*size, **kwargs)

    monkeypatch.setattr(torch.Tensor, "is_pinned", fake_is_pinned)
    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin_memory)
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch, "zeros", fake_zeros)
    return pinned_storages


def test_wddm_budget_cap_enforced(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "nt")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "2")

    mib = 1024 * 1024
    t1 = mm.safe_pin_tensor(torch.empty((mib,), dtype=torch.uint8))
    t2 = mm.allocate_pinned_host((mib,), torch.uint8, pin=True)
    assert t1.is_pinned()
    assert t2.is_pinned()
    assert mm.get_wddm_pinned_bytes() == 2 * mib

    # Past budget: both helpers fall back cleanly to pageable CPU.
    src3 = torch.empty((mib // 2,), dtype=torch.uint8)
    t3 = mm.safe_pin_tensor(src3)
    t4 = mm.allocate_pinned_host((mib // 2,), torch.uint8, pin=True, zero=True)
    assert t3 is src3
    assert not t3.is_pinned()
    assert not t4.is_pinned()
    assert int(t4.sum().item()) == 0
    assert mm.get_wddm_pinned_bytes() == 2 * mib

    del t1, t2, t3, t4, src3
    gc.collect()
    assert mm.get_wddm_pinned_bytes() == 0


def test_wddm_freed_tensors_release_budget_via_weakref(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "nt")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "2")

    mib = 1024 * 1024
    t2 = mm.safe_pin_tensor(torch.empty((mib,), dtype=torch.uint8))

    # Allocate, pin, and view t1 inside inference_mode so the view does not retain t1 itself,
    # proving the finalizer tracks underlying storage lifetime rather than base-tensor lifetime.
    with torch.inference_mode():
        t1 = mm.safe_pin_tensor(torch.empty((mib,), dtype=torch.uint8))
        assert t1.is_pinned() and t2.is_pinned()
        assert mm.get_wddm_pinned_bytes() == 2 * mib
        view = t1[:64]
    del t1
    gc.collect()
    assert view.is_pinned()
    assert mm.get_wddm_pinned_bytes() == 2 * mib

    # Dropping the last view frees the storage and releases its budget via weakref.finalize.
    del view
    gc.collect()
    assert mm.get_wddm_pinned_bytes() == mib

    t3 = mm.safe_pin_tensor(torch.empty((mib,), dtype=torch.uint8))
    assert t3.is_pinned()
    assert mm.get_wddm_pinned_bytes() == 2 * mib

    del t2, t3
    gc.collect()
    assert mm.get_wddm_pinned_bytes() == 0


def test_wddm_reserve_logs_outside_lock(monkeypatch):
    """Budget-denied logging must run outside _WDDM_PIN_LOCK so finalizers cannot deadlock."""
    monkeypatch.setattr(mm.os, "name", "nt")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "1")
    reentered = []

    class _ReenteringHandler(logging.Handler):
        def emit(self, record):
            if "WDDM pin_memory" in record.getMessage():
                # Must acquire and release the non-reentrant lock without blocking.
                acquired = mm._WDDM_PIN_LOCK.acquire(timeout=1.0)
                reentered.append(acquired)
                if acquired:
                    mm._WDDM_PIN_LOCK.release()
                    mm._release_wddm_pin_bytes(0)

    root_logger = logging.getLogger()
    prev_level = root_logger.level
    handler = _ReenteringHandler()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.DEBUG)
    try:
        assert mm._reserve_wddm_pin_bytes(2 * 1024 * 1024) is False
        assert mm._reserve_wddm_pin_bytes(2 * 1024 * 1024) is False
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(prev_level)

    assert reentered == [True, True]


@pytest.mark.parametrize(
    "err_msg",
    [
        "CUDA error: resource already mapped",
        "CUDA_ERROR_ALREADY_MAPPED",
        "CUDA out of memory",
        "cudaErrorMemoryAllocation",
    ],
)
def test_wddm_cuda_error_falls_back_to_pageable_cpu(monkeypatch, err_msg):
    _install_fake_pinning(monkeypatch, fail_exc=RuntimeError(err_msg))
    monkeypatch.setattr(mm.os, "name", "nt")

    src = torch.arange(16, dtype=torch.int32)
    out = mm.safe_pin_tensor(src)
    assert out is src
    assert not out.is_pinned()
    assert mm.get_wddm_pinned_bytes() == 0

    empty_out = mm.allocate_pinned_host((16,), torch.int32, pin=True)
    assert not empty_out.is_pinned()
    assert empty_out.shape == (16,) and empty_out.dtype == torch.int32

    zero_out = mm.allocate_pinned_host((8,), torch.int32, pin=True, zero=True)
    assert not zero_out.is_pinned()
    assert torch.equal(zero_out, torch.zeros((8,), dtype=torch.int32))
    assert mm.get_wddm_pinned_bytes() == 0


def test_wddm_env_override_and_zero_disables_pinning(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "nt")

    assert mm.get_wddm_pin_budget_bytes() == mm.DEFAULT_WDDM_PIN_BUDGET_MIB * 1024 * 1024

    for off_val in ("0", "off", "false", "none"):
        monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", off_val)
        assert mm.get_wddm_pin_budget_bytes() == 0
        src = torch.empty((1024,), dtype=torch.int32)
        assert mm.safe_pin_tensor(src) is src
        assert not src.is_pinned()
        alloc = mm.allocate_pinned_host((1024,), torch.int32, pin=True)
        assert not alloc.is_pinned()

    # Explicit pin_budget_mib overrides env.
    t = mm.safe_pin_tensor(torch.empty((1024,), dtype=torch.int32), pin_budget_mib=1)
    assert t.is_pinned()
    del t
    gc.collect()
    assert mm.get_wddm_pinned_bytes() == 0

    # Invalid env value safely falls back to default.
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "not-a-number")
    assert mm.get_wddm_pin_budget_bytes() == mm.DEFAULT_WDDM_PIN_BUDGET_MIB * 1024 * 1024


def test_linux_posix_path_untouched(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "posix")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "0")

    mib = 1024 * 1024
    t1 = mm.safe_pin_tensor(torch.empty((2 * mib,), dtype=torch.uint8))
    t2 = mm.allocate_pinned_host((2 * mib,), torch.uint8, pin=True)
    assert t1.is_pinned()
    assert t2.is_pinned()
    assert mm.get_wddm_pinned_bytes() == 0


def test_wddm_guard_thread_safe(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "nt")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "4")

    mib = 1024 * 1024

    def worker(_):
        return mm.safe_pin_tensor(torch.empty((mib,), dtype=torch.uint8))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))

    pinned_count = sum(1 for t in results if t.is_pinned())
    assert pinned_count == 4
    assert mm.get_wddm_pinned_bytes() == 4 * mib

    del results
    gc.collect()
    assert mm.get_wddm_pinned_bytes() == 0


def test_qwen4_and_moe_experts_wddm_wiring(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "nt")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "0")

    # 1. _read_tokens uses non_blocking=False for pageable host readback.
    non_blocking_calls = []
    orig_copy = torch.Tensor.copy_

    def spy_copy(self, src, non_blocking=False):
        non_blocking_calls.append(bool(non_blocking))
        return orig_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", spy_copy)
    readback = mm.allocate_pinned_host((16,), torch.long, pin=True)
    assert not readback.is_pinned()
    vals = qwen4._read_tokens(readback, torch.tensor([11, 22, 33], dtype=torch.long))
    assert vals == [11, 22, 33]
    assert non_blocking_calls[-1] is False

    # 2. PerExpertClockSlabCache.resolve uses non_blocking=False when host experts are pageable.
    host_w = torch.arange(4 * 8, dtype=torch.int32).view(4, 8)
    slab = qwen4.PerExpertClockSlabCache((host_w,), torch.device("cpu"), capacity=2)
    assert not slab.routes.is_pinned()
    assert not slab.slot_ids.is_pinned()
    non_blocking_calls.clear()
    slab.resolve([1, 3])
    assert non_blocking_calls == [False, False]

    # 3. MoEExperts.host_expert_tensors honors Windows WDDM budget & releases cleanly.
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    proj = ops.MoEExperts(num_experts=4, in_features=16, out_features=16, bias=False, device="cpu", dtype=torch.bfloat16)
    proj.weight = torch.nn.Parameter(torch.zeros((4, 16, 16), dtype=torch.bfloat16), requires_grad=False)
    proj._nvfp4_block_scale = torch.zeros((4, 16, 1), dtype=torch.uint8)
    proj._nvfp4_global_scale = torch.zeros((4,), dtype=torch.float32)

    # Budget=0 -> stays pageable, pinned_host_bytes == 0.
    unpinned = proj.host_expert_tensors(True)
    assert not any(t.is_pinned() for t in unpinned)
    assert proj.pinned_host_bytes() == 0

    # Generous budget -> pins and releases WDDM bytes cleanly.
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "1")
    pinned = proj.host_expert_tensors(True)
    assert all(t.is_pinned() for t in pinned)
    assert proj.pinned_host_bytes() == mm.get_wddm_pinned_bytes() > 0
    del pinned
    proj.release_host_pins()
    gc.collect()
    assert proj.pinned_host_bytes() == 0
    assert mm.get_wddm_pinned_bytes() == 0


def test_wddm_gapped_slice_compacted_before_reservation(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "nt")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", "1")

    seen_contiguous = []
    orig_pin = torch.Tensor.pin_memory

    def spy_pin(self, device=None):
        seen_contiguous.append((self.is_contiguous(), self.nbytes, self.untyped_storage().nbytes()))
        return orig_pin(self, device=device)

    monkeypatch.setattr(torch.Tensor, "pin_memory", spy_pin)

    # Strided slice spans ~1 MiB of backing storage for only 256 logical bytes.
    base = torch.arange(256 * 4096, dtype=torch.uint8)
    gapped = base[::4096]
    assert not gapped.is_contiguous()
    assert gapped.nbytes == 256

    pinned = mm.safe_pin_tensor(gapped)
    assert pinned.is_pinned()
    assert pinned.is_contiguous()
    assert torch.equal(pinned, gapped.contiguous())
    assert seen_contiguous == [(True, 256, 256)]
    assert mm.get_wddm_pinned_bytes() == 256

    del pinned, gapped, base
    gc.collect()
    assert mm.get_wddm_pinned_bytes() == 0

    # If contiguous() fails with CPU OOM (MemoryError or native PyTorch allocator RuntimeError),
    # return original unpinned tensor cleanly.
    for exc in (
        MemoryError("simulated CPU OOM"),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1024 bytes."),
        RuntimeError("can't allocate memory"),
    ):
        gapped2 = torch.arange(16 * 4096, dtype=torch.uint8)[::4096]

        def oom_contiguous(self, *args, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(torch.Tensor, "contiguous", oom_contiguous)
        out = mm.safe_pin_tensor(gapped2)
        assert out is gapped2
        assert not out.is_pinned()
        assert mm.get_wddm_pinned_bytes() == 0


@pytest.mark.parametrize("bad_val", ["inf", "-inf", "nan", "1e309", "1e308"])
def test_wddm_invalid_nonfinite_env_falls_back_and_warns_once(monkeypatch, caplog, bad_val):
    monkeypatch.setattr(mm.os, "name", "nt")
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", bad_val)
    expected = mm.DEFAULT_WDDM_PIN_BUDGET_MIB * 1024 * 1024

    with caplog.at_level(logging.WARNING):
        assert mm.get_wddm_pin_budget_bytes() == expected
        assert mm.get_wddm_pin_budget_bytes() == expected

    warnings = [r for r in caplog.records if "COMFY_WDDM_PIN_BUDGET_MIB" in r.message]
    assert len(warnings) == 1

    # A distinct invalid string gets its own single warning.
    monkeypatch.setenv("COMFY_WDDM_PIN_BUDGET_MIB", f"{bad_val}_other")
    with caplog.at_level(logging.WARNING):
        assert mm.get_wddm_pin_budget_bytes() == expected
        assert mm.get_wddm_pin_budget_bytes() == expected

    warnings = [r for r in caplog.records if "COMFY_WDDM_PIN_BUDGET_MIB" in r.message]
    assert len(warnings) == 2


def test_moe_partial_pin_counts_only_pinned_bytes(monkeypatch):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "nt")

    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    proj = ops.MoEExperts(num_experts=4, in_features=16, out_features=16, bias=False, device="cpu", dtype=torch.bfloat16)
    proj.weight = torch.nn.Parameter(torch.zeros((4, 16, 16), dtype=torch.bfloat16), requires_grad=False)
    proj._nvfp4_block_scale = torch.zeros((4, 16, 1), dtype=torch.uint8)
    proj._nvfp4_global_scale = torch.zeros((4,), dtype=torch.float32)

    orig_safe_pin = mm.safe_pin_tensor
    calls = {"n": 0}

    def pin_first_only(t, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return orig_safe_pin(t, **kwargs)
        return t

    monkeypatch.setattr(mm, "safe_pin_tensor", pin_first_only)

    mixed = proj.host_expert_tensors(True)
    assert mixed[0].is_pinned()
    assert not mixed[1].is_pinned()
    assert not mixed[2].is_pinned()
    expected = mixed[0].nbytes
    assert proj.pinned_host_bytes() == expected
    assert proj.release_host_pins() == expected
    assert proj.pinned_host_bytes() == 0
    del mixed
    gc.collect()
    assert mm.get_wddm_pinned_bytes() == 0


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError("simulated CPU OOM"),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1024 bytes."),
        RuntimeError("can't allocate memory"),
    ],
)
def test_moe_host_expert_tensors_contiguous_oom_returns_original_tuple(monkeypatch, exc):
    _install_fake_pinning(monkeypatch)
    monkeypatch.setattr(mm.os, "name", "posix")

    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    proj = ops.MoEExperts(num_experts=4, in_features=16, out_features=16, bias=False, device="cpu", dtype=torch.bfloat16)
    proj.weight = torch.nn.Parameter(torch.zeros((4, 16, 16), dtype=torch.bfloat16), requires_grad=False)
    proj._nvfp4_block_scale = torch.zeros((4, 16, 1), dtype=torch.uint8)
    proj._nvfp4_global_scale = torch.zeros((4,), dtype=torch.float32)

    def oom_contiguous(self, *args, **kwargs):
        raise exc

    monkeypatch.setattr(torch.Tensor, "contiguous", oom_contiguous)

    got = proj.host_expert_tensors(True)
    assert got == (proj.weight, proj._nvfp4_block_scale, proj._nvfp4_global_scale)
    assert proj.pinned_host_bytes() == 0
