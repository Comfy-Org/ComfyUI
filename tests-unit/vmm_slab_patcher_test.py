"""CPU unit tests for comfy.vmm_slab_patcher.

Runs under ``CUDA_VISIBLE_DEVICES=""`` and exercises:
  - ``comfy.model_patcher.ModelPatcherDynamic`` subclassing (``VmmModelPatcherDynamic``)
  - ``comfy.model_management.load_models_gpu()`` / ``free_memory()`` / ``LoadedModel``
  - ``VmmPool`` & ``SlabModelVBAR`` VA-stable residency, cooperative lending, DCC gating,
    atomic rollback, weakref lifecycle, and DLPack export refcounting
  - ``ShadowArcExpertSlabCache`` 2-hit admission fixed-VA expert slab cache controller
"""

from __future__ import annotations

import ctypes
import itertools
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as model_management
import comfy.model_patcher as model_patcher
from comfy.aimdo_io_bridge import MIB, RamCacheReleaseBridge
from comfy.vmm_slab_patcher import (
    AIMDO_CUDA_ABI_VERSION,
    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
    CU_MEM_ALLOCATION_COMP_GENERIC,
    CU_MEM_ALLOCATION_COMP_NONE,
    DEFAULT_PAGE_BYTES,
    VBAR_RESIDENCY_PINNED,
    VBAR_RESIDENCY_RESIDENT,
    VBAR_TENSOR_ALIGN,
    ExpertSlabSlot,
    ShadowArcExpertSlabCache,
    SlabModelVBAR,
    VmmModelPatcherDynamic,
    VmmPool,
    VmmReloadContractError,
    _CudaVmmDriver,
    _HipVmmDriver,
    _VmmCudaArrayView,
    aimdo_to_tensor,
    register_vbars_free_hook,
    resolve_vmm_compression,
    slab_arena_lend,
    slab_arena_node_boundary,
    slab_arena_schedule_reclaim,
    unregister_vbars_free_hook,
    vbar_fault,
    vbar_signature_compare,
    vbar_unpin,
    vbars_analyze,
    vbars_analyze_detailed,
    vbars_free,
    vbars_reset_watermark_limits,
)


def test_vmm_patcher_subclasses_model_patcher_dynamic_and_load_unload():
    dev = torch.device("cpu")
    slab_bytes = 16 * MIB
    preserve_bytes = 4 * MIB
    ram_mgr = RamCacheReleaseBridge(headroom_bytes=4 * MIB)
    ram_mgr.allocate_slab("ple_cpu_test", 4 * MIB, touch_pages=True)

    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=slab_bytes,
        chunk_bytes=4 * MIB,
        preserve_bytes=preserve_bytes,
        ram_cache=ram_mgr,
    )
    try:
        assert isinstance(patcher, model_patcher.ModelPatcherDynamic)
        assert patcher.is_dynamic() is True
        assert patcher.model_size() == slab_bytes
        assert patcher.loaded_size() == 0
        assert patcher.loaded_ram_size() == 4 * MIB

        va_initial = patcher.va_base
        assert va_initial != 0 and (va_initial % DEFAULT_PAGE_BYTES) == 0

        # Load through REAL comfy.model_management.load_models_gpu()
        model_management.load_models_gpu([patcher])
        assert patcher.loaded_size() == slab_bytes
        assert patcher in model_management.loaded_models()

        # Write deterministic bytes via VMM and view zero-copy as torch.Tensor
        payload = torch.arange(1024, dtype=torch.float32)
        patcher.vmm_pool.write_bytes(0, payload.numpy().tobytes())
        t_view = patcher.as_tensor(0, (1024,), torch.float32)
        assert torch.equal(t_view, payload)

        # Trigger eviction through REAL comfy.model_management.free_memory(memory_required=..., device=dev)
        unloaded = model_management.free_memory(1e30, device=dev)
        assert len(unloaded) >= 1
        assert patcher.loaded_size() == 0
        assert patcher.va_base == va_initial

        # Reload through REAL comfy.model_management.load_models_gpu()
        model_management.load_models_gpu([patcher])
        assert patcher.loaded_size() == slab_bytes
        assert patcher.va_base == va_initial
        assert torch.equal(patcher.as_tensor(0, (1024,), torch.float32), payload)

        # Clean up ComfyUI loaded model list
        model_management.free_memory(1e30, device=dev)
    finally:
        patcher.close()
        ram_mgr.close()



def test_vmm_explicit_reload_contract_and_mapped_guards():
    """No silent wipe beyond preserve_bytes; O_DIRECT backing & reload_fn work losslessly."""
    dev = torch.device("cpu")
    slab_bytes = 16 * MIB
    chunk_bytes = 4 * MIB
    high_offset = 12 * MIB  # beyond preserve_bytes=4 MiB
    payload = torch.arange(2048, dtype=torch.float32)

    # 1. Refuses to silently wipe dirty data beyond preserve_bytes without a reload contract
    p_unbacked = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=slab_bytes,
        chunk_bytes=chunk_bytes,
        preserve_bytes=4 * MIB,
    )
    try:
        # read_bytes/write_bytes on unmapped chunks raise RuntimeError
        with pytest.raises(RuntimeError, match="unmapped"):
            p_unbacked.vmm_pool.read_bytes(0, 16)
        with pytest.raises(RuntimeError, match="unmapped"):
            p_unbacked.vmm_pool.write_bytes(0, b"1234")

        p_unbacked.partially_load(dev, slab_bytes)
        p_unbacked.vmm_pool.write_bytes(high_offset, payload.numpy().tobytes())
        # Direct unmap_bytes with skip_unreloadable=False raises VmmReloadContractError
        with pytest.raises(VmmReloadContractError):
            p_unbacked.vmm_pool.unmap_bytes(slab_bytes, respect_pins=False, skip_unreloadable=False)
        # Cooperative partially_unload skips the unreloadable dirty tail chunk and evicts clean chunks
        freed_coop = p_unbacked.partially_unload(dev, slab_bytes)
        assert freed_coop == slab_bytes - chunk_bytes
        assert p_unbacked.loaded_size() == chunk_bytes
    finally:
        p_unbacked.close()

    # 2. O_DIRECT backing_file_path preserves high-offset data losslessly across evict -> reload
    with tempfile.TemporaryDirectory(prefix="comfy_vmm_backing_") as td:
        backing = Path(td) / "vmm_spill.bin"
        p_backed = VmmModelPatcherDynamic(
            model=nn.Identity(),
            load_device=dev,
            offload_device=dev,
            size=slab_bytes,
            chunk_bytes=chunk_bytes,
            preserve_bytes=4 * MIB,
            backing_file_path=backing,
        )
        try:
            p_backed.partially_load(dev, slab_bytes)
            p_backed.vmm_pool.write_bytes(high_offset, payload.numpy().tobytes())
            p_backed.partially_unload(dev, slab_bytes)
            assert p_backed.loaded_size() == 0
            p_backed.partially_load(dev, slab_bytes)
            assert torch.equal(p_backed.as_tensor(high_offset, (2048,), torch.float32), payload)
        finally:
            p_backed.close()

    # 3. reload_fn reloads immutable high-offset data losslessly with 0 host shadow RAM
    reloaded_ranges: list[tuple[int, int]] = []
    def _reload(pool, off: int, sz: int) -> None:
        reloaded_ranges.append((off, sz))
        if off == high_offset:
            pool.write_bytes(high_offset, payload.numpy().tobytes())

    p_rehyd = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=slab_bytes,
        chunk_bytes=chunk_bytes,
        preserve_bytes=0,
        reload_fn=_reload,
    )
    try:
        p_rehyd.partially_load(dev, slab_bytes)
        p_rehyd.partially_unload(dev, slab_bytes)
        reloaded_ranges.clear()
        p_rehyd.partially_load(dev, slab_bytes)
        assert any(off == high_offset for off, _ in reloaded_ranges)
        assert torch.equal(p_rehyd.as_tensor(high_offset, (2048,), torch.float32), payload)
    finally:
        p_rehyd.close()

    # 4. preserve_bytes exceeding max_shadow_ram_bytes (< 1 GiB Host RAM cap) raises ValueError
    with pytest.raises(ValueError, match="max_shadow_ram_bytes"):
        VmmModelPatcherDynamic(
            model=nn.Identity(),
            load_device=dev,
            offload_device=dev,
            size=16 * MIB,
            chunk_bytes=4 * MIB,
            preserve_bytes=16 * MIB,
            max_shadow_ram_bytes=8 * MIB,
        )


def test_model_vbar_registration_analyze_and_mid_forward_vbars_free_reload():
    """VMM: dynamic_vbars registration, vbars_analyze(), vbars_free() cooperative OOM eviction & safe reload."""
    dev = torch.device("cpu")
    slab_bytes = 16 * MIB
    chunk_bytes = 4 * MIB
    payload = torch.arange(2048, dtype=torch.float32)
    payload_bytes = payload.numpy().tobytes()

    pageout_events: list[tuple[int, int]] = []
    reload_events: list[tuple[int, int]] = []

    def _pageout_cb(offset: int, size: int) -> bool:
        pageout_events.append((offset, size))
        return True

    def _reload_fn(pool, offset: int, size: int) -> None:
        reload_events.append((offset, size))
        if offset == 12 * MIB:
            pool.write_bytes(12 * MIB, payload_bytes)

    # Model A (lower priority — e.g. Qwen4 LLM resident in background)
    model_a = nn.Identity()
    patcher_a = VmmModelPatcherDynamic(
        model=model_a,
        load_device=dev,
        offload_device=dev,
        size=slab_bytes,
        chunk_bytes=chunk_bytes,
        preserve_bytes=4 * MIB,
        reload_fn=_reload_fn,
        pageout_callback=_pageout_cb,
    )
    # Model B (higher priority — e.g. Flux/Wan2.1 active forward)
    model_b = nn.Identity()
    patcher_b = VmmModelPatcherDynamic(
        model=model_b,
        load_device=dev,
        offload_device=dev,
        size=8 * MIB,
        chunk_bytes=chunk_bytes,
        ephemeral_scratch=True,
    )
    try:
        # 1. Registered cleanly in model.dynamic_vbars[load_device]
        assert dev in model_a.dynamic_vbars
        assert isinstance(model_a.dynamic_vbars[dev], SlabModelVBAR)
        assert patcher_a._vbar_get() is model_a.dynamic_vbars[dev]
        assert dev in model_b.dynamic_vbars
        vbar_a = patcher_a.vbar
        assert patcher_b.vbar is model_b.dynamic_vbars[dev]

        # 512 B tensor alignment + CAI v3 view contract
        alloc0 = vbar_a.alloc(100)
        alloc1 = vbar_a.alloc(64)
        assert (alloc1[1] - vbar_a.base_addr) % VBAR_TENSOR_ALIGN == 0
        cai = _VmmCudaArrayView(alloc1[1], alloc1[2], writable=False)
        assert cai.__cuda_array_interface__["version"] == 3
        assert cai.__cuda_array_interface__["typestr"] == "|u1"
        assert cai.__cuda_array_interface__["data"] == (alloc1[1], True)

        # Load A then B -> B has higher priority than A
        patcher_a.partially_load(dev, slab_bytes)
        patcher_b.partially_load(dev, 8 * MIB)
        va_a_initial = patcher_a.va_base
        assert patcher_a.loaded_size() == slab_bytes
        assert patcher_b.loaded_size() == 8 * MIB

        # 2. vbars_analyze() accounts for BOTH slabs with 0 leaked pins
        analyzed_bytes = vbars_analyze(dev)
        assert analyzed_bytes == slab_bytes + 8 * MIB
        detail = vbars_analyze_detailed(dev)
        assert detail["vbar_count"] == 2
        assert detail["leaked_pin_pages"] == 0
        assert detail["total_resident_bytes"] == slab_bytes + 8 * MIB

        # Zero-copy aimdo_to_tensor works on resident alloc
        t_u8 = aimdo_to_tensor(alloc0, device=dev)
        assert t_u8.shape == (100,) and t_u8.dtype == torch.uint8

        # 3. Pin first chunk of A (0..4 MiB) via vbar_fault; capture baseline signature for full slab
        sig_before, rehyd_first = patcher_a.fault_and_pin(0, slab_bytes)
        assert rehyd_first is False
        assert vbars_analyze_detailed(dev)["leaked_pin_pages"] == 4
        # Unpin full slab, then pin ONLY chunk 0 (head) so tail chunks (4..16 MiB) are evictable
        patcher_a.unpin_range(0, slab_bytes)
        head_alloc = (vbar_a, vbar_a.base_addr, chunk_bytes)
        head_sig = vbar_fault(head_alloc)
        assert head_sig is not None
        residency_pinned = vbar_a.get_residency()
        assert residency_pinned[0] == (VBAR_RESIDENCY_RESIDENT | VBAR_RESIDENCY_PINNED)
        assert residency_pinned[3] == VBAR_RESIDENCY_RESIDENT

        # 4. Mid-forward OOM spike calls vbars_free(8 MiB):
        #    MUST evict unpinned tail pages of lower-priority VBAR A,
        #    NEVER touch pinned chunk 0 of A or higher-priority VBAR B!
        pageout_events.clear()
        freed = vbars_free(8 * MIB, device=dev)
        assert freed == 8 * MIB
        assert patcher_a.loaded_size() == 8 * MIB  # chunks 0 & 1 remain resident
        assert patcher_a.model.model_loaded_weight_memory == 8 * MIB
        assert patcher_b.loaded_size() == 8 * MIB  # higher-priority B untouched!
        assert patcher_a.va_base == va_a_initial   # VA range immutable!
        assert len(pageout_events) == 2            # chunks 3 & 2 invoked pageout_callback
        assert (vbar_a.get_residency()[0] & VBAR_RESIDENCY_PINNED) != 0
        assert vbar_a.get_residency()[3] == 0
        assert vbars_analyze(dev) == 8 * MIB + 8 * MIB

        # Requesting 16 MiB more while chunk 0 of A is pinned evicts chunk 1 of A (4 MiB)
        # then falls back to unpinned pages of B (8 MiB), leaving A's pinned chunk 0 safe!
        freed2 = vbars_free(12 * MIB, device=dev)
        assert freed2 == 12 * MIB
        assert patcher_a.loaded_size() == 4 * MIB  # pinned chunk 0 NEVER evicted!
        assert patcher_b.loaded_size() == 0

        # Unpin head chunk cleanly + verify double-unpin raises RuntimeError
        vbar_unpin(head_alloc)
        with pytest.raises(RuntimeError, match="unpin failed"):
            vbar_unpin(head_alloc)

        # 5. Next CUDA-graph step detects signature change & reloads into exact same VA!
        reload_events.clear()
        with patcher_a.pinned_graph_step(0, slab_bytes) as (sig_after, was_reloaded):
            assert was_reloaded is True
            assert not vbar_signature_compare(sig_before, sig_after)
            assert patcher_a.va_base == va_a_initial
            assert patcher_a.loaded_size() == slab_bytes
            assert any(off == 12 * MIB for off, _ in reload_events)
            assert torch.equal(patcher_a.as_tensor(12 * MIB, (2048,), torch.float32), payload)
        # Exiting pinned_graph_step guarantees 0 leaked pins!
        assert vbars_analyze_detailed(dev)["leaked_pin_pages"] == 0

        # 6. Watermark limit triggers OOM (None) cleanly and resets via vbars_reset_watermark_limits()
        patcher_a.partially_unload(dev, slab_bytes)
        vbar_a.set_watermark_limit(4 * MIB)
        assert vbar_a.fault(vbar_a.base_addr, 8 * MIB) is None
        vbars_reset_watermark_limits(dev)
        sig_ok = vbar_a.fault(vbar_a.base_addr, 8 * MIB)
        assert sig_ok is not None
        vbar_a.unpin(vbar_a.base_addr, 8 * MIB)

        # 7. Interrupt inside pinned_graph_step still unpins cleanly (0 leaked pins!)
        with pytest.raises(model_management.InterruptProcessingException):
            with patcher_a.pinned_graph_step(0, 8 * MIB):
                raise model_management.InterruptProcessingException()
        assert vbars_analyze_detailed(dev)["leaked_pin_pages"] == 0
    finally:
        patcher_a.close()
        patcher_b.close()
        assert dev not in model_a.dynamic_vbars
        assert dev not in model_b.dynamic_vbars
        assert vbars_analyze(dev) == 0


def test_cuda_abi_12060_get_proc_address_and_rocm7_hip_vmm_dispatch():
    """VMM: Verify AIMDO_CUDA_ABI_VERSION=12060 cuGetProcAddress discovery & ROCm 7+ HIP VMM parity."""
    import ctypes

    # 1. Verify _CudaVmmDriver resolves via cuGetProcAddress_v2 with AIMDO_CUDA_ABI_VERSION=12060
    cuda_abi_calls: list[tuple[str, int]] = []

    class _MockCudaLib:
        def cuGetProcAddress_v2(self, sym, pfn_ptr, cuda_ver, flags, status_ptr):
            cuda_abi_calls.append((sym.decode("ascii"), int(cuda_ver.value)))
            pfn_ptr._obj.value = 0x1000
            return 0

        def cuMemGetAllocationGranularity(self, gran, prop, opt):
            gran._obj.value = 2 * MIB
            return 0

        def cuMemAddressReserve(self, va, sz, align, addr, flags):
            va._obj.value = 0x7000_0000_0000
            return 0

        def cuMemAddressFree(self, va, sz):
            return 0

        def cuMemCreate(self, h, sz, prop, flags):
            h._obj.value = 42
            return 0

        def cuMemMap(self, va, sz, off, h, flags):
            return 0

        def cuMemSetAccess(self, va, sz, desc, cnt):
            return 0

        def cuMemUnmap(self, va, sz):
            return 0

        def cuMemRelease(self, h):
            return 0

        def cuMemcpyDtoH_v2(self, dst, src, sz):
            return 0

        def cuMemcpyHtoD_v2(self, dst, src, sz):
            return 0

        def cuCtxSynchronize(self):
            return 0

    cuda_drv = _CudaVmmDriver(lib=_MockCudaLib())
    assert cuda_drv.backend == "cuda"
    assert cuda_drv.abi_version == AIMDO_CUDA_ABI_VERSION == 12060
    assert cuda_drv.resolved_via_get_proc_address is True
    assert all(ver == 12060 for _, ver in cuda_abi_calls)
    assert any(sym == "cuMemAddressReserve" for sym, _ in cuda_abi_calls)
    assert any(sym == "cuMemMap" for sym, _ in cuda_abi_calls)

    # 2. Verify ROCm 7+ _HipVmmDriver 1:1 hipMemAddressReserve/Create/Map/SetAccess/Unmap/Release
    hip_calls: list[str] = []
    hip_mem = bytearray(8 * MIB)
    hip_va_base = 0x6000_0000_0000
    hip_next_handle = [100]

    class _MockHipLib:
        def hipMemGetAllocationGranularity(self, gran, prop, opt):
            hip_calls.append("hipMemGetAllocationGranularity")
            gran._obj.value = 2 * MIB
            return 0

        def hipMemAddressReserve(self, va, sz, align, addr, flags):
            hip_calls.append("hipMemAddressReserve")
            va._obj.value = hip_va_base
            return 0

        def hipMemAddressFree(self, va, sz):
            hip_calls.append("hipMemAddressFree")
            return 0

        def hipMemCreate(self, h, sz, prop, flags):
            hip_calls.append("hipMemCreate")
            hip_next_handle[0] += 1
            h._obj.value = hip_next_handle[0]
            return 0

        def hipMemMap(self, va, sz, off, h, flags):
            hip_calls.append("hipMemMap")
            return 0

        def hipMemSetAccess(self, va, sz, desc, cnt):
            hip_calls.append("hipMemSetAccess")
            return 0

        def hipMemUnmap(self, va, sz):
            hip_calls.append("hipMemUnmap")
            return 0

        def hipMemRelease(self, h):
            hip_calls.append("hipMemRelease")
            return 0

        def hipMemcpyHtoD(self, dst_va, src_ptr, sz):
            hip_calls.append("hipMemcpyHtoD")
            off = int(dst_va.value) - hip_va_base
            n = int(sz.value)
            raw = ctypes.string_at(src_ptr.value, n)
            hip_mem[off : off + n] = raw
            return 0

        def hipMemcpyDtoH(self, dst_ptr, src_va, sz):
            hip_calls.append("hipMemcpyDtoH")
            off = int(src_va.value) - hip_va_base
            n = int(sz.value)
            ctypes.memmove(dst_ptr.value, bytes(hip_mem[off : off + n]), n)
            return 0

        def hipDeviceSynchronize(self):
            hip_calls.append("hipDeviceSynchronize")
            return 0

    hip_drv = _HipVmmDriver(lib=_MockHipLib())
    assert hip_drv.backend == "rocm"
    dev = torch.device("cpu")
    patcher_hip = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=8 * MIB,
        chunk_bytes=4 * MIB,
        preserve_bytes=4 * MIB,
        ephemeral_scratch=True,
        vmm_driver=hip_drv,
    )
    try:
        assert patcher_hip.vmm_pool.backend == "rocm"
        assert patcher_hip.va_base == hip_va_base
        patcher_hip.partially_load(dev, 8 * MIB)
        assert patcher_hip.loaded_size() == 8 * MIB
        assert vbars_analyze(dev) == 8 * MIB

        # Write & read through HIP VMM + evict via vbars_free() + remap onto exact same VA!
        msg = b"ROCM7_HIP_VMM_PARITY_OK!"
        patcher_hip.vmm_pool.write_bytes(0, msg)
        assert patcher_hip.vmm_pool.read_bytes(0, len(msg)) == msg

        freed = vbars_free(8 * MIB, device=dev)
        assert freed == 8 * MIB
        assert patcher_hip.va_base == hip_va_base
        assert patcher_hip.loaded_size() == 0

        patcher_hip.partially_load(dev, 8 * MIB)
        assert patcher_hip.va_base == hip_va_base
        assert patcher_hip.vmm_pool.read_bytes(0, len(msg)) == msg
    finally:
        patcher_hip.close()

    for required_sym in (
        "hipMemGetAllocationGranularity",
        "hipMemAddressReserve",
        "hipMemCreate",
        "hipMemMap",
        "hipMemSetAccess",
        "hipMemcpyHtoD",
        "hipMemcpyDtoH",
        "hipDeviceSynchronize",
        "hipMemUnmap",
        "hipMemRelease",
        "hipMemAddressFree",
    ):
        assert required_sym in hip_calls, f"Missing ROCm 7+ HIP VMM call: {required_sym}"


# ---------------------------------------------------------------------------
# VMM: regression COMP_GENERIC DCC plumbing, P2P fail-closed, SM-copy restore,
# VMM lend/reclaim, RAM-gated DONTNEED + HostPool, SamplerParams routing
# ---------------------------------------------------------------------------


class _MemMockCudaLib:
    """Duck-typed libcuda mock with byte-accurate device memory emulation."""

    BASE = 0x7000_0000_0000

    def __init__(self, total_bytes: int = 32 * MIB, *, grant_downgrade: bool = False) -> None:
        self.mem = bytearray(total_bytes)
        self.next_handle = 0
        self.handles: dict[int, int] = {}
        self.create_comp: list[int] = []
        self.htod_calls = 0
        self.grant_downgrade = grant_downgrade

    def cuMemGetAllocationGranularity(self, gran, prop, opt):
        gran._obj.value = 2 * MIB
        return 0

    def cuMemAddressReserve(self, va, sz, align, addr, flags):
        va._obj.value = self.BASE
        return 0

    def cuMemAddressFree(self, va, sz):
        return 0

    def cuMemCreate(self, h, sz, prop, flags):
        comp = int(prop._obj.allocFlags_compressionType)
        self.next_handle += 1
        h._obj.value = self.next_handle
        self.handles[self.next_handle] = comp
        self.create_comp.append(comp)
        return 0

    def cuMemMap(self, va, sz, off, h, flags):
        return 0

    def cuMemSetAccess(self, va, sz, desc, cnt):
        return 0

    def cuMemUnmap(self, va, sz):
        off = int(va.value) - self.BASE
        n = int(sz.value)
        self.mem[off : off + n] = bytes(n)  # physical backing released
        return 0

    def cuMemRelease(self, h):
        self.handles.pop(int(h.value), None)
        return 0

    def cuMemcpyHtoD_v2(self, dst, src, sz):
        off = int(dst.value) - self.BASE
        n = int(sz.value)
        self.mem[off : off + n] = ctypes.string_at(src.value, n)
        self.htod_calls += 1
        return 0

    def cuMemcpyDtoH_v2(self, dst, src, sz):
        off = int(src.value) - self.BASE
        n = int(sz.value)
        ctypes.memmove(dst.value, bytes(self.mem[off : off + n]), n)
        return 0

    def cuCtxSynchronize(self):
        return 0


class _MemMockCudaLibWithProps(_MemMockCudaLib):
    def cuMemGetAllocationPropertiesFromHandle(self, prop, h):
        requested = self.handles[int(h.value)]
        prop._obj.allocFlags_compressionType = 0 if self.grant_downgrade else requested
        return 0


def _make_sm_copy(lib: _MemMockCudaLib, calls: list):
    def _sm_copy(dst_va, staging_src, nbytes):
        off = int(dst_va) - lib.BASE
        lib.mem[off : off + nbytes] = ctypes.string_at(staging_src.value, nbytes)
        calls.append((int(dst_va), int(nbytes)))
        return 0

    return _sm_copy


def _cpu_sm_copy_factory(calls: list):
    def _sm_copy(dst, staging_src, nbytes):
        dst[:nbytes] = staging_src[:nbytes]
        calls.append(int(nbytes))
        return 0

    return _sm_copy


def test_compression_gating_matrix_and_p2p_fail_closed(caplog):
    assert CU_MEM_ALLOCATION_COMP_NONE == 0
    assert CU_MEM_ALLOCATION_COMP_GENERIC == 1
    assert CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED == 107

    cells = {}
    for attr, dm, p2p in itertools.product((0, 1), ("linux_tcc", "win11_wddm"), (True, False)):
        cells[(attr, dm, p2p)] = resolve_vmm_compression(True, attr_107=attr, driver_model=dm, num_gpus_p2p=p2p)
    generic = [k for k, (ct, _) in cells.items() if ct == CU_MEM_ALLOCATION_COMP_GENERIC]
    assert generic == [(1, "linux_tcc", False)]
    assert cells[(1, "linux_tcc", False)] == (CU_MEM_ALLOCATION_COMP_GENERIC, "ok")
    for attr, dm, p2p in cells:
        ct, reason = cells[(attr, dm, p2p)]
        if attr == 0:
            assert (ct, reason) == (CU_MEM_ALLOCATION_COMP_NONE, "attr107_unsupported")
        elif dm == "win11_wddm":
            assert (ct, reason) == (CU_MEM_ALLOCATION_COMP_NONE, "driver_model_win11_wddm_unsupported")
        elif p2p:
            assert (ct, reason) == (CU_MEM_ALLOCATION_COMP_NONE, "p2p_fail_closed")

    assert resolve_vmm_compression(False, attr_107=1, driver_model="linux_tcc", num_gpus_p2p=False) == (
        CU_MEM_ALLOCATION_COMP_NONE,
        "not_requested",
    )
    # P2P check is fail-closed: unknown (None) peer state also refuses, logged at WARNING.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="comfy.vmm_slab_patcher"):
        assert resolve_vmm_compression(True, attr_107=1, driver_model="linux_tcc", num_gpus_p2p=True)[1] == (
            "p2p_fail_closed"
        )
        assert resolve_vmm_compression(True, attr_107=1, driver_model="linux_tcc", num_gpus_p2p=None)[1] == (
            "p2p_fail_closed"
        )
    warn = [r for r in caplog.records if r.levelno == logging.WARNING and "p2p_fail_closed" in r.getMessage()]
    assert len(warn) == 2

    # Plumbed through VmmModelPatcherDynamic -> VmmPool
    dev = torch.device("cpu")
    p = VmmModelPatcherDynamic(
        model=nn.Identity(), load_device=dev, offload_device=dev, size=8 * MIB, chunk_bytes=4 * MIB,
        ephemeral_scratch=True, compression=True, attr_107=1, driver_model="linux_tcc", num_gpus_p2p=True,
    )
    try:
        assert p.compression_type == CU_MEM_ALLOCATION_COMP_NONE
        assert p.compression_reason == "p2p_fail_closed"
        p.partially_load(dev, 8 * MIB)
        assert all(c.compression_type == CU_MEM_ALLOCATION_COMP_NONE for c in p.vmm_pool._chunks)
    finally:
        p.close()


def test_make_prop_compression_type_and_pool_mem_create():
    drv = _CudaVmmDriver(lib=_MemMockCudaLibWithProps())
    assert drv.make_prop(0).allocFlags_compressionType == 0
    assert drv.make_prop(0, compression_type=CU_MEM_ALLOCATION_COMP_GENERIC).allocFlags_compressionType == 1
    assert drv.make_prop(0, compression_type=CU_MEM_ALLOCATION_COMP_NONE).allocFlags_compressionType == 0
    h = drv.mem_create(2 * MIB, 0, compression_type=CU_MEM_ALLOCATION_COMP_GENERIC)
    assert drv.get_allocation_compression(h) == CU_MEM_ALLOCATION_COMP_GENERIC
    # Driver without cuMemGetAllocationPropertiesFromHandle -> unverifiable (None)
    assert _CudaVmmDriver(lib=_MemMockCudaLib()).get_allocation_compression(1) is None

    # HIP accepts and ignores the kwargs -> COMP_NONE
    class _HipStub:
        def __getattr__(self, name):
            return lambda *a, **k: 0

    hip = _HipVmmDriver(lib=_HipStub())
    assert hip.make_prop(0, compression_type=CU_MEM_ALLOCATION_COMP_GENERIC).allocFlags_compressionType == 0
    assert hip.get_allocation_compression(123) == CU_MEM_ALLOCATION_COMP_NONE

    dev = torch.device("cpu")
    for allowed in (True, False):
        lib = _MemMockCudaLibWithProps()
        pool = VmmPool(
            total_bytes=8 * MIB, device=dev, chunk_bytes=4 * MIB, ephemeral_scratch=True,
            vmm_driver=_CudaVmmDriver(lib=lib), compression=True, attr_107=1 if allowed else 0,
            driver_model="linux_tcc", num_gpus_p2p=False,
            sm_copy_fn=_make_sm_copy(lib, []),
        )
        try:
            pool.map_bytes()
            expect = CU_MEM_ALLOCATION_COMP_GENERIC if allowed else CU_MEM_ALLOCATION_COMP_NONE
            assert lib.create_comp == [expect, expect]
            assert pool.compression_type == expect
            assert pool.compression_reason == ("ok" if allowed else "attr107_unsupported")
            assert all(c.compression_type == expect and c.compression_verified for c in pool._chunks)
        finally:
            pool.destroy()


def test_grant_downgrade_recorded_and_unverifiable_grant():
    dev = torch.device("cpu")
    lib = _MemMockCudaLibWithProps(grant_downgrade=True)
    sm_calls: list = []
    pool = VmmPool(
        total_bytes=8 * MIB, device=dev, chunk_bytes=4 * MIB, preserve_bytes=8 * MIB,
        vmm_driver=_CudaVmmDriver(lib=lib), compression=True, attr_107=1,
        driver_model="linux_tcc", num_gpus_p2p=False, sm_copy_fn=_make_sm_copy(lib, sm_calls),
    )
    try:
        pool.map_bytes()
        assert lib.create_comp == [1, 1]  # requested COMP_GENERIC ...
        for c in pool._chunks:  # ... but driver granted COMP_NONE -> recorded downgrade
            assert c.compression_type == CU_MEM_ALLOCATION_COMP_NONE
            assert c.compression_verified is True
            assert c.compression_downgrade_reason == "driver_granted_comp_none"
        assert pool.compression_downgrades == [(0, "driver_granted_comp_none"), (1, "driver_granted_comp_none")]
        # Downgraded (uncompressed) chunks use plain memcpy_htod, not the SM copy kernel
        pool.write_bytes(0, b"\xab" * 4096)
        assert sm_calls == [] and lib.htod_calls == 1
        # Remap re-requests COMP_GENERIC (layout intent preserved), downgrade not duplicated
        pool.unmap_bytes(8 * MIB)
        pool.map_bytes()
        assert lib.create_comp == [1, 1, 1, 1]
        assert len(pool.compression_downgrades) == 2
        assert pool.read_bytes(0, 4096) == b"\xab" * 4096
    finally:
        pool.destroy()

    lib2 = _MemMockCudaLib()  # no cuMemGetAllocationPropertiesFromHandle
    pool2 = VmmPool(
        total_bytes=4 * MIB, device=dev, chunk_bytes=4 * MIB, ephemeral_scratch=True,
        vmm_driver=_CudaVmmDriver(lib=lib2), compression=True, attr_107=1,
        driver_model="linux_tcc", num_gpus_p2p=False, sm_copy_fn=_make_sm_copy(lib2, []),
    )
    try:
        pool2.map_bytes()
        c = pool2._chunks[0]
        assert c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC and c.compression_verified is False
        assert pool2.compression_downgrades == []
    finally:
        pool2.destroy()


def test_comp_generic_restore_uses_sm_copy_not_memcpy_htod():
    dev = torch.device("cpu")
    payload = os.urandom(6 * MIB)
    with tempfile.TemporaryDirectory(prefix="comfy_vmm_spill_") as td:
        # preserve 4 MiB (shadow restore for chunk 0) + O_DIRECT spill for dirty chunk 1
        lib = _MemMockCudaLibWithProps()
        sm_calls: list = []
        pool = VmmPool(
            total_bytes=8 * MIB, device=dev, chunk_bytes=4 * MIB, preserve_bytes=4 * MIB,
            backing_file_path=Path(td) / "spill.bin", vmm_driver=_CudaVmmDriver(lib=lib),
            compression=True, attr_107=1, driver_model="linux_tcc", num_gpus_p2p=False,
            sm_copy_fn=_make_sm_copy(lib, sm_calls),
        )
        try:
            pool.map_bytes()
            assert lib.create_comp == [1, 1]
            pool.write_bytes(0, payload)
            assert lib.htod_calls == 0 and len(sm_calls) == 2  # split per chunk, both via SM copy
            va = pool.va_base
            for cycle in range(3):
                assert pool.unmap_bytes(8 * MIB) == 8 * MIB
                assert pool.mapped_bytes == 0
                assert lib.mem[: len(payload)] != payload  # physical backing really released
                sm_before = len(sm_calls)
                pool.map_bytes()
                # compressed layout preserved across unmap/remap
                assert lib.create_comp[-2:] == [1, 1]
                assert all(c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC for c in pool._chunks)
                # shadow restore (chunk 0) + spill restore (chunk 1) both through sm_copy_fn
                assert len(sm_calls) > sm_before
                assert lib.htod_calls == 0
                assert pool.va_base == va
                assert pool.read_bytes(0, len(payload)) == payload
            assert pool.compression_downgrades == []
            assert pool.memcpy_htod_calls == 0 and pool.sm_copy_bytes > 0
        finally:
            pool.destroy()

    # CPU-sim path mirrors the hook: sm_copy_fn receives the CPU sim buffer slice
    cpu_calls: list = []
    cpool = VmmPool(
        total_bytes=8 * MIB, device=dev, chunk_bytes=4 * MIB, preserve_bytes=8 * MIB,
        compression=True, attr_107=1, driver_model="linux_tcc", num_gpus_p2p=False,
        sm_copy_fn=_cpu_sm_copy_factory(cpu_calls),
    )
    try:
        cpool.map_bytes()
        assert all(c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC for c in cpool._chunks)
        cpool.write_bytes(0, payload)
        cpool.unmap_bytes(8 * MIB)
        n_before = len(cpu_calls)
        cpool.map_bytes()
        assert len(cpu_calls) == n_before + 2
        assert cpool.memcpy_htod_calls == 0
        assert cpool.read_bytes(0, len(payload)) == payload
    finally:
        cpool.destroy()


def test_fallback_to_comp_none_without_sm_copy_fn():
    dev = torch.device("cpu")
    # 1) Non-ephemeral pool without sm_copy_fn downgrades on initial map (check)
    lib_non_eph = _MemMockCudaLibWithProps()
    pool_non_eph = VmmPool(
        total_bytes=8 * MIB, device=dev, chunk_bytes=4 * MIB, preserve_bytes=8 * MIB,
        vmm_driver=_CudaVmmDriver(lib=lib_non_eph), compression=True, attr_107=1,
        driver_model="linux_tcc", num_gpus_p2p=False, sm_copy_fn=None,
    )
    try:
        pool_non_eph.map_bytes()
        assert lib_non_eph.create_comp == [0, 0]
        assert all(c.compression_type == CU_MEM_ALLOCATION_COMP_NONE for c in pool_non_eph._chunks)
        assert (0, "restore_fallback_no_sm_copy") in pool_non_eph.compression_downgrades
    finally:
        pool_non_eph.destroy()

    # 2) Ephemeral scratch pool without sm_copy_fn allocates COMP_GENERIC initially, then
    #    re-creates uncompressed on host write or shadow restore.
    lib = _MemMockCudaLibWithProps()
    pool = VmmPool(
        total_bytes=8 * MIB, device=dev, chunk_bytes=4 * MIB, preserve_bytes=8 * MIB,
        ephemeral_scratch=True, vmm_driver=_CudaVmmDriver(lib=lib), compression=True, attr_107=1,
        driver_model="linux_tcc", num_gpus_p2p=False, sm_copy_fn=None,
    )
    try:
        pool.map_bytes()
        assert lib.create_comp == [1, 1]
        # Device-side (SM) writes into compressed chunk 1 are fine; emulate a kernel write
        dev_payload = os.urandom(4 * MIB)
        lib.mem[4 * MIB : 8 * MIB] = dev_payload
        pool.mark_range_dirty(4 * MIB, 4 * MIB)
        # Host write into compressed chunk 0 without sm_copy_fn -> chunk re-created COMP_NONE
        host_payload = os.urandom(4096)
        pool.write_bytes(0, host_payload)
        assert pool._chunks[0].compression_type == CU_MEM_ALLOCATION_COMP_NONE
        assert pool._chunks[0].compression_downgrade_reason == "write_fallback_no_sm_copy"
        assert lib.create_comp == [1, 1, 0]
        assert pool.read_bytes(0, 4096) == host_payload

        # Evict + remap: chunk 1 needs shadow restore but has no SM copy -> COMP_NONE fallback
        pool.unmap_bytes(8 * MIB)
        htod_before = lib.htod_calls
        pool.map_bytes()
        assert lib.create_comp[-2:] == [0, 0]
        c1 = pool._chunks[1]
        assert c1.compression_type == CU_MEM_ALLOCATION_COMP_NONE
        assert c1.requested_compression_type == CU_MEM_ALLOCATION_COMP_NONE
        assert c1.compression_downgrade_reason == "restore_fallback_no_sm_copy"
        assert (1, "restore_fallback_no_sm_copy") in pool.compression_downgrades
        assert (0, "write_fallback_no_sm_copy") in pool.compression_downgrades
        assert lib.htod_calls > htod_before  # plain memcpy only into UNcompressed chunks
        # never silently lose data
        assert pool.read_bytes(0, 4096) == host_payload
        assert pool.read_bytes(4 * MIB, 4 * MIB) == dev_payload
    finally:
        pool.destroy()


def test_lend_reclaim_byte_parity_50_cycles_comp_generic_via_sm_copy():
    dev = torch.device("cpu")
    slab = 16 * MIB
    sm_calls: list = []
    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(), load_device=dev, offload_device=dev, size=slab, chunk_bytes=4 * MIB,
        preserve_bytes=slab, compression=True, attr_107=1, driver_model="linux_tcc", num_gpus_p2p=False,
        sm_copy_fn=_cpu_sm_copy_factory(sm_calls),
        slab_arena=True,
    )
    try:
        patcher.partially_load(dev, slab)
        assert all(c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC for c in patcher.vmm_pool._chunks)
        ref = torch.randn(slab // 4, generator=torch.Generator().manual_seed(447), dtype=torch.float32)
        patcher.vmm_pool.write_bytes(0, ref.numpy().tobytes())
        va = patcher.va_base
        max_diff = 0.0
        for _ in range(50):
            sm_before = len(sm_calls)
            assert patcher.lend_vram(slab) == slab
            assert patcher.loaded_size() == 0
            assert patcher.vmm_pool.lent_bytes == slab
            assert patcher.reclaim_vram() == slab
            assert len(sm_calls) == sm_before + 4  # every COMP_GENERIC chunk restored via SM copy
            got = torch.frombuffer(bytearray(patcher.vmm_pool.read_bytes(0, slab)), dtype=torch.float32)
            max_diff = max(max_diff, float((got - ref).abs().max()))
        assert f"{max_diff:.6f}" == "0.000000"
        assert patcher.loaded_size() == slab and patcher.vmm_pool.lent_bytes == 0  # 0 MiB leak
        assert patcher.va_base == va
        assert patcher.vmm_pool.memcpy_htod_calls == 0
        assert all(c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC for c in patcher.vmm_pool._chunks)

        # Registered slab-arena path: lend -> schedule -> node-boundary reclaim
        assert slab_arena_lend(8 * MIB, device=dev) == 8 * MIB
        assert slab_arena_schedule_reclaim(device=dev) == 1
        assert patcher.vbar.reclaim_pending is True
        assert slab_arena_node_boundary(device=dev) == 8 * MIB
        assert patcher.loaded_size() == slab
        got = torch.frombuffer(bytearray(patcher.vmm_pool.read_bytes(0, slab)), dtype=torch.float32)
        assert torch.equal(got, ref)
    finally:
        patcher.close()


def test_lend_excludes_comp_generic_without_sm_copy():
    dev = torch.device("cpu")
    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(), load_device=dev, offload_device=dev, size=16 * MIB, chunk_bytes=4 * MIB,
        preserve_bytes=16 * MIB, ephemeral_scratch=True, compression=True, attr_107=1,
        driver_model="linux_tcc", num_gpus_p2p=False, sm_copy_fn=None,
    )
    try:
        patcher.partially_load(dev, 16 * MIB)
        assert patcher.lend_vram(16 * MIB) == 0
        assert patcher.vmm_pool.lend_excluded_comp_generic == 4
        # Host write re-creates chunk 0 uncompressed -> only chunk 0 becomes lendable
        patcher.vmm_pool.write_bytes(0, b"\x5a" * 4096)
        assert patcher.lend_vram(16 * MIB) == 4 * MIB
        assert patcher.vmm_pool.lend_excluded_comp_generic == 3
        assert [c.mapped for c in patcher.vmm_pool._chunks] == [False, True, True, True]
        assert patcher.reclaim_vram() == 4 * MIB
        assert patcher.vmm_pool.read_bytes(0, 4096) == b"\x5a" * 4096
    finally:
        patcher.close()


def test_reclaim_never_runs_inside_forward():
    dev = torch.device("cpu")
    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(), load_device=dev, offload_device=dev, size=16 * MIB, chunk_bytes=4 * MIB,
        preserve_bytes=16 * MIB, slab_arena=True,
    )
    try:
        patcher.partially_load(dev, 16 * MIB)
        data = os.urandom(16 * MIB)
        patcher.vmm_pool.write_bytes(0, data)
        assert patcher.lend_vram(8 * MIB) == 8 * MIB  # tail chunks 3, 2
        with patcher.pinned_graph_step(0, 4 * MIB):
            assert patcher.vbar.in_forward is True
            with pytest.raises(RuntimeError, match="inside a forward"):
                patcher.reclaim_vram()
            # An eager scheduler firing inside the forward must NOT reclaim
            patcher.schedule_reclaim(scheduler=lambda fn: fn())
            assert patcher.vbar.reclaim_pending is True
            assert patcher.vbar.reclaim_deferred_in_forward == 1
            assert slab_arena_node_boundary(device=dev) == 0
            assert patcher.vmm_pool.lent_bytes == 8 * MIB
            assert patcher.vbar.reclaim_runs == 0
        assert patcher.vbar.in_forward is False
        # Node boundary (off the token critical path) runs the deferred reclaim
        assert slab_arena_node_boundary(device=dev) == 8 * MIB
        assert patcher.vbar.reclaim_pending is False
        assert patcher.vbar.reclaim_runs == 1
        assert patcher.loaded_size() == 16 * MIB
        assert patcher.vmm_pool.read_bytes(0, 16 * MIB) == data
        assert vbars_analyze_detailed(dev)["leaked_pin_pages"] == 0
    finally:
        patcher.close()



def test_partially_unload_respects_pins():
    """check: VmmModelPatcherDynamic.partially_unload must not unmap actively pinned chunks."""
    dev = torch.device("cpu")
    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=16 * MIB,
        chunk_bytes=4 * MIB,
        ephemeral_scratch=True,
    )
    try:
        patcher.partially_load(dev, 16 * MIB)
        assert patcher.loaded_size() == 16 * MIB
        # Pin the tail chunk [12 MiB, 16 MiB)
        with patcher.pinned_graph_step(12 * MIB, 4 * MIB):
            freed = patcher.partially_unload(dev, 16 * MIB)
            # Only the 3 unpinned chunks (12 MiB) may be evicted; pinned tail chunk stays mapped!
            assert freed == 12 * MIB
            assert patcher.loaded_size() == 4 * MIB
            assert patcher.vmm_pool._chunks[3].mapped is True
            assert patcher.vmm_pool._chunks[3].pin_count == 1
        # After unpinning, remaining 4 MiB can be unloaded cleanly
        assert patcher.partially_unload(dev, 16 * MIB) == 4 * MIB
        assert patcher.loaded_size() == 0
    finally:
        patcher.close()


def test_atomic_rollback_and_best_effort_destroy():
    """check: Fault injection on _restore_chunk_contents, _recreate_chunk_uncompressed, mem_release, destroy."""
    dev = torch.device("cpu")

    # 1) _restore_chunk_contents failure rolls back unmap+release and leaves mapped=False
    class _TrackingLib(_MemMockCudaLibWithProps):
        def __init__(self, fail_mem_create_after: Optional[int] = None, fail_release_rc: int = 0):
            super().__init__()
            self.unmap_calls = 0
            self.release_calls = 0
            self.addr_free_calls = 0
            self.fail_mem_create_after = fail_mem_create_after
            self.fail_release_rc = fail_release_rc

        def cuMemCreate(self, h_ptr, sz, prop_ptr, flags):
            if self.fail_mem_create_after is not None and len(self.create_comp) >= self.fail_mem_create_after:
                return 2  # CUDA_ERROR_OUT_OF_MEMORY
            return super().cuMemCreate(h_ptr, sz, prop_ptr, flags)

        def cuMemUnmap(self, va, sz):
            self.unmap_calls += 1
            return super().cuMemUnmap(va, sz)

        def cuMemRelease(self, h):
            self.release_calls += 1
            if self.fail_release_rc != 0:
                return self.fail_release_rc
            return super().cuMemRelease(h)

        def cuMemAddressFree(self, va, sz):
            self.addr_free_calls += 1
            return super().cuMemAddressFree(va, sz)

    lib1 = _TrackingLib()

    def _boom_reload(pool, off, sz):
        raise RuntimeError("injected NVMe read error")

    pool1 = VmmPool(
        total_bytes=4 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        reload_fn=_boom_reload,
        vmm_driver=_CudaVmmDriver(lib=lib1),
    )
    try:
        with pytest.raises(RuntimeError, match="injected NVMe read error"):
            pool1.map_bytes()
        c0 = pool1._chunks[0]
        assert c0.mapped is False
        assert c0.handle == 0
        assert lib1.unmap_calls == 1
        assert lib1.release_calls == 1
    finally:
        pool1.destroy()
        assert lib1.addr_free_calls == 1

    # 2) _recreate_chunk_uncompressed OOM leaves old chunk intact + refuses pinned chunks + bumps serial
    lib2 = _TrackingLib(fail_mem_create_after=1)
    pool2 = VmmPool(
        total_bytes=4 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        ephemeral_scratch=True,
        vmm_driver=_CudaVmmDriver(lib=lib2),
        compression=True,
        attr_107=1,
        driver_model="linux_tcc",
        num_gpus_p2p=False,
        sm_copy_fn=None,
    )
    try:
        pool2.map_bytes()
        c0 = pool2._chunks[0]
        orig_handle = c0.handle
        orig_serial = c0.serial
        assert c0.mapped is True and orig_handle != 0
        # Pinned chunk refused
        c0.pin_count = 1
        with pytest.raises(RuntimeError, match="pinned"):
            pool2._recreate_chunk_uncompressed(c0, "write_fallback_no_sm_copy")
        c0.pin_count = 0
        # OOM during new handle allocation leaves old chunk mapped and intact!
        with pytest.raises(torch.OutOfMemoryError):
            pool2.write_bytes(0, b"\x11" * 16)
        assert c0.mapped is True
        assert c0.handle == orig_handle
        assert c0.serial == orig_serial
        # Allow allocation -> succeeds and bumps serial
        lib2.fail_mem_create_after = None
        pool2.write_bytes(0, b"\x22" * 16)
        assert c0.mapped is True
        assert c0.serial > orig_serial
    finally:
        pool2.destroy()
        assert lib2.addr_free_calls == 1

    # 3) _evict_chunk sets mapped=False before mem_release; destroy() ALWAYS calls address_free
    lib3 = _TrackingLib(fail_release_rc=999)
    pool3 = VmmPool(
        total_bytes=4 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        ephemeral_scratch=True,
        vmm_driver=_CudaVmmDriver(lib=lib3),
    )
    pool3.map_bytes()
    with pytest.raises(RuntimeError, match="mem_release"):
        pool3.unmap_bytes(4 * MIB)
    assert pool3._chunks[0].mapped is False
    assert pool3._chunks[0].handle == 0
    pool3.destroy()
    assert lib3.addr_free_calls == 1


def test_vbar_pool_thread_safety_and_forward_guards():
    """check: Thread-safe fault/unpin/vbars_free, lend_vram refused in forward, pending stays True on error."""
    import threading

    dev = torch.device("cpu")
    pool = VmmPool(
        total_bytes=16 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        preserve_bytes=16 * MIB,
    )
    vbar = SlabModelVBAR(
        size=16 * MIB,
        device=dev,
        vmm_pool=pool,
        page_size=4 * MIB,
        use_native_if_available=False,
        slab_arena=True,
    )
    try:
        pool.map_bytes()
        # lend_vram refused inside forward_scope
        with vbar.forward_scope():
            with pytest.raises(RuntimeError, match="inside a forward"):
                vbar.lend_vram(4 * MIB)

        # _reclaim_pending stays True if reclaim_vram raises
        assert vbar.lend_vram(4 * MIB) == 4 * MIB
        vbar.schedule_reclaim()
        assert vbar.reclaim_pending is True
        orig_reclaim = pool.reclaim_lent

        def _fail_once(*a, **k):
            raise RuntimeError("transient OOM")

        pool.reclaim_lent = _fail_once  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="transient OOM"):
            vbar.run_pending_reclaim()
        assert vbar.reclaim_pending is True
        pool.reclaim_lent = orig_reclaim  # type: ignore[method-assign]
        assert vbar.run_pending_reclaim() == 4 * MIB
        assert vbar.reclaim_pending is False

        # Concurrent fault/unpin vs vbars_free stress
        errors: list[BaseException] = []

        def _worker_fault():
            try:
                for _ in range(30):
                    sig = vbar.fault(vbar.base_addr, 4 * MIB)
                    assert sig is not None
                    assert pool._chunks[0].mapped is True
                    vbar.unpin(vbar.base_addr, 4 * MIB)
            except BaseException as exc:
                errors.append(exc)

        def _worker_free():
            try:
                for _ in range(30):
                    vbars_free(8 * MIB, device=dev)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker_fault)
        t2 = threading.Thread(target=_worker_free)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors, f"Concurrent VBAR/vbars_free errors: {errors}"
        assert vbar.leaked_pin_count() == 0
    finally:
        vbar.close()
        pool.destroy()


def test_weakref_vbar_gc_reclaims_resources():
    """check: Unclosed SlabModelVBAR is GC'd, pruned from registries, and owned pool destroyed."""
    import gc
    import weakref
    import comfy.vmm_slab_patcher as hvp

    dev = torch.device("cpu")
    vbar = SlabModelVBAR(
        size=8 * MIB,
        device=dev,
        page_size=4 * MIB,
        use_native_if_available=False,
        slab_arena=True,
    )
    pool_ref = weakref.ref(vbar.vmm_pool)
    vbar_ref = weakref.ref(vbar)
    vbar.vmm_pool.map_bytes()
    assert vbar.loaded_size() == 8 * MIB
    assert len(hvp.slab_arena_vbars(device=dev)) >= 1

    # Drop strong reference WITHOUT calling .close()
    del vbar
    gc.collect()
    assert vbar_ref() is None
    assert pool_ref() is None or pool_ref()._freed is True
    # Registries prune dead weakrefs cleanly
    with hvp._VBAR_REGISTRY_LOCK:
        hvp._prune_registry_locked(hvp._VBAR_REGISTRY)
        hvp._prune_registry_locked(hvp._SLAB_ARENA_REGISTRY)
    assert all(r() is not None for r in hvp._VBAR_REGISTRY)
    assert all(r() is not None for r in hvp._SLAB_ARENA_REGISTRY)


def test_native_vbar_gating_and_clone_refcount():
    """check & check: clone() shares refcounted pool/VBAR at same va_base without duplicate pools."""
    dev = torch.device("cpu")
    p1 = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=8 * MIB,
        chunk_bytes=4 * MIB,
        preserve_bytes=8 * MIB,
    )
    try:
        p1.partially_load(dev, 8 * MIB)
        p1.vmm_pool.write_bytes(0, b"\x77" * 64)
        p2 = p1.clone()
        assert isinstance(p2, VmmModelPatcherDynamic)
        assert p2.vmm_pool is p1.vmm_pool
        assert p2.vbar is p1.vbar
        assert p2.va_base == p1.va_base
        assert p2.parent is p1

        # Closing clone must NOT destroy shared pool/VBAR
        p2.close()
        assert p1.vmm_pool._freed is False
        assert p1.vbar._closed is False
        assert p1.vmm_pool.read_bytes(0, 64) == b"\x77" * 64
    finally:
        p1.close()
    assert p1.vmm_pool._freed is True
    assert p1.vbar._closed is True


def test_dlpack_capsule_destructor_and_deferred_destroy():
    """check: PyCapsule destructor cleans unconsumed capsules; destroy() defers address_free while exports > 0."""
    import gc
    import comfy.vmm_slab_patcher as hvp

    dev = torch.device("cpu")
    lib = _MemMockCudaLibWithProps()
    addr_free_count = [0]
    orig_free = lib.cuMemAddressFree

    def _counted_free(va, sz):
        addr_free_count[0] += 1
        return orig_free(va, sz)

    lib.cuMemAddressFree = _counted_free  # type: ignore[method-assign]
    pool = VmmPool(
        total_bytes=4 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        ephemeral_scratch=True,
        vmm_driver=_CudaVmmDriver(lib=lib),
    )
    pool.map_bytes()
    view = hvp._VmmDlpackView(pool, pool.va_base, (16,), torch.float32, 2, 0)
    cap = view.__dlpack__()
    assert pool.live_dlpack_exports == 1

    # destroy() while DLPack export is live must DEFER address_free
    pool.destroy()
    assert addr_free_count[0] == 0
    assert pool._destroy_deferred is True

    # Dropping unconsumed PyCapsule triggers _dlpack_capsule_destructor -> releases holder & calls deferred address_free
    del cap
    gc.collect()
    assert pool.live_dlpack_exports == 0
    assert addr_free_count[0] == 1


def test_comp_generic_attr107_fail_closed_and_abi32():
    """check & attr107: attr==107, fail-closed defaults, and verified 32-byte CUmemAllocationProp ABI."""
    import ctypes
    import comfy.vmm_slab_patcher as hvp

    assert CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED == 107
    assert ctypes.sizeof(hvp._CUmemAllocationProp) == 32

    # Fail-closed defaults: driver_model='unknown' and num_gpus_p2p=True refuse COMP_GENERIC
    ct, reason = resolve_vmm_compression(True, attr_107=1)
    assert ct == CU_MEM_ALLOCATION_COMP_NONE
    assert reason == "driver_model_unknown_unsupported"
    ct2, reason2 = resolve_vmm_compression(True, attr_107=1, driver_model="linux_tcc")
    assert ct2 == CU_MEM_ALLOCATION_COMP_NONE
    assert reason2 == "p2p_fail_closed"


def test_vbar_oom_self_evict_unpin_bounds_and_midchunk_preserve():
    """check, check, check: VBAR OOM self-eviction/None ABI, unpin bounds, mid-chunk preserve, watermark clamp."""
    dev = torch.device("cpu")

    # 1) Mid-chunk preserve_bytes + reload_fn must NOT overwrite preserved prefix (check)
    rehyd_ranges: list[tuple[int, int]] = []

    def _rehyd(p, off, sz):
        rehyd_ranges.append((off, sz))
        p.write_bytes(off, b"\xbb" * sz)

    pool_mid = VmmPool(
        total_bytes=4 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        preserve_bytes=1 * MIB,
        reload_fn=_rehyd,
    )
    try:
        pool_mid.map_bytes()
        pool_mid.write_bytes(0, b"\xaa" * (1 * MIB))
        rehyd_ranges.clear()
        pool_mid.unmap_bytes(4 * MIB)
        pool_mid.map_bytes()
        assert rehyd_ranges == [(1 * MIB, 3 * MIB)]
        assert pool_mid.read_bytes(0, 1024) == b"\xaa" * 1024
        assert pool_mid.read_bytes(1 * MIB, 1024) == b"\xbb" * 1024
    finally:
        pool_mid.destroy()

    # 2) fault() catches cuMemCreate OOM (rc=2 -> torch.OutOfMemoryError), self-evicts unpinned chunk, or returns None
    class _OomOnThirdCreateLib(_MemMockCudaLibWithProps):
        def __init__(self):
            super().__init__()
            self.active_handles = 0

        def cuMemCreate(self, h_ptr, sz, prop_ptr, flags):
            if self.active_handles >= 1:
                return 2  # CUDA_ERROR_OUT_OF_MEMORY
            rc = super().cuMemCreate(h_ptr, sz, prop_ptr, flags)
            if rc == 0:
                self.active_handles += 1
            return rc

        def cuMemRelease(self, h):
            self.active_handles = max(0, self.active_handles - 1)
            return super().cuMemRelease(h)

    oom_lib = _OomOnThirdCreateLib()
    pool_oom = VmmPool(
        total_bytes=8 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        ephemeral_scratch=True,
        vmm_driver=_CudaVmmDriver(lib=oom_lib),
    )
    vbar_oom = SlabModelVBAR(
        size=8 * MIB,
        device=dev,
        vmm_pool=pool_oom,
        page_size=4 * MIB,
        use_native_if_available=False,
    )
    try:
        # Map chunk 0 (active_handles becomes 1), unpin it -> faulting chunk 1 hits OOM, self-evicts chunk 0, succeeds!
        sig0 = vbar_oom.fault(vbar_oom.base_addr, 4 * MIB)
        assert sig0 is not None
        vbar_oom.unpin(vbar_oom.base_addr, 4 * MIB)
        sig1 = vbar_oom.fault(vbar_oom.base_addr + 4 * MIB, 4 * MIB)
        assert sig1 is not None
        assert pool_oom._chunks[0].mapped is False
        assert pool_oom._chunks[1].mapped is True

        # Now chunk 1 is PINNED -> faulting chunk 0 cannot evict chunk 1 -> returns None per comfy-aimdo ABI!
        assert vbar_oom.fault(vbar_oom.base_addr, 4 * MIB) is None
        vbar_oom.unpin(vbar_oom.base_addr + 4 * MIB, 4 * MIB)

        # unpin() bounds check (check)
        with pytest.raises(RuntimeError, match="out of bounds"):
            vbar_oom.unpin(vbar_oom.base_addr - 1, 4096)

        # reclaim_vram() clamped to _watermark_limit_bytes (check)
        vbar_oom.set_watermark_limit(4 * MIB)
        assert vbar_oom.lend_vram(4 * MIB) == 4 * MIB
        vbar_oom.set_watermark_limit(0)
        assert vbar_oom.reclaim_vram() == 0
    finally:
        vbar_oom.close()
        pool_oom.destroy()



def test_shadow_preserved_on_reload_error_and_partial_fault_oom():
    """regression: Preserved prefix shadow survives both reload_fn failure AND 2nd-chunk fault OOM."""
    dev = torch.device("cpu")

    # Scenario A: straddling chunk, reload_fn raises once then succeeds -> preserved prefix intact!
    fail_once = [True]

    def _flaky_reload(p, off, sz):
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("transient NVMe I/O error")
        p.write_bytes(off, b"\xcc" * sz)

    pool_a = VmmPool(
        total_bytes=4 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        preserve_bytes=1 * MIB,
        reload_fn=_flaky_reload,
    )
    try:
        fail_once[0] = False
        pool_a.map_bytes()
        pool_a.write_bytes(0, b"\xaa" * (1 * MIB))
        pool_a.unmap_bytes(4 * MIB)
        fail_once[0] = True
        with pytest.raises(RuntimeError, match="transient NVMe I/O error"):
            pool_a.map_bytes()
        assert pool_a._chunks[0].mapped is False
        assert pool_a._chunks[0].shadow_cpu is not None
        # Retry succeeds and preserved prefix is bit-exact!
        pool_a.map_bytes()
        assert pool_a.read_bytes(0, 4096) == b"\xaa" * 4096
        assert pool_a.read_bytes(1 * MIB, 4096) == b"\xcc" * 4096
    finally:
        pool_a.destroy()

    # Scenario B: 3 chunks, physical budget = 2 chunks. Chunk 2 is mapped (unpinned),
    # chunk 0 has preserved shadow. Faulting chunks [0..1] maps chunk 0, OOMs on chunk 1,
    # rolls back chunk 0 WITH shadow saved, self-evicts chunk 2, retries [0..1] -> chunk 0 data intact!
    class _BudgetTwoChunksLib(_MemMockCudaLibWithProps):
        def __init__(self):
            super().__init__()
            self.active_handles = 0

        def cuMemCreate(self, h_ptr, sz, prop_ptr, flags):
            if self.active_handles >= 2:
                return 2  # CUDA_ERROR_OUT_OF_MEMORY
            rc = super().cuMemCreate(h_ptr, sz, prop_ptr, flags)
            if rc == 0:
                self.active_handles += 1
            return rc

        def cuMemRelease(self, h):
            self.active_handles = max(0, self.active_handles - 1)
            return super().cuMemRelease(h)

    lib_b = _BudgetTwoChunksLib()
    pool_b = VmmPool(
        total_bytes=12 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        preserve_bytes=12 * MIB,
        vmm_driver=_CudaVmmDriver(lib=lib_b),
    )
    vbar_b = SlabModelVBAR(
        size=12 * MIB,
        device=dev,
        vmm_pool=pool_b,
        page_size=4 * MIB,
        use_native_if_available=False,
    )
    try:
        # Write unique pattern into chunk 0, then evict chunk 0 so it lives in shadow_cpu
        pool_b.map_range(0, 4 * MIB)
        pool_b.write_bytes(0, b"\x5d" * 4096)
        pool_b.unmap_bytes(4 * MIB, save_shadow=True)
        assert pool_b._chunks[0].mapped is False and pool_b._chunks[0].shadow_cpu is not None
        # Occupy 1 of the 2 physical slots with unpinned chunk 2
        pool_b.map_range(8 * MIB, 4 * MIB)
        assert lib_b.active_handles == 1
        # Fault chunks 0 and 1 together: chunk 0 maps (active=2), chunk 1 OOMs -> rollback saves
        # chunk 0 shadow, self-evicts chunk 2 (active=0), retry maps chunks 0+1 (active=2)!
        sig = vbar_b.fault(vbar_b.base_addr, 8 * MIB)
        assert sig is not None
        assert pool_b._chunks[0].mapped is True and pool_b._chunks[1].mapped is True
        assert pool_b._chunks[2].mapped is False
        assert pool_b.read_bytes(0, 4096) == b"\x5d" * 4096
        vbar_b.unpin(vbar_b.base_addr, 8 * MIB)
    finally:
        vbar_b.close()
        pool_b.destroy()


def test_fault_watermark_self_evict_partially_unload_race_and_patches_guard():
    """regression, regression, regression: Watermark self-eviction, fault/partially_unload lock, patches guard."""
    import threading

    dev = torch.device("cpu")
    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=12 * MIB,
        chunk_bytes=4 * MIB,
        preserve_bytes=12 * MIB,
    )
    try:
        # regression: watermark limit = 4 MiB (< 12 MiB model size): fault chunk 0, unpin, fault chunk 1
        # must self-evict chunk 0 and succeed instead of raising MemoryError!
        patcher.vbar.set_watermark_limit(4 * MIB)
        sig0, _ = patcher.fault_and_pin(0, 4 * MIB)
        assert sig0 is not None
        patcher.unpin_range(0, 4 * MIB)
        sig1, _ = patcher.fault_and_pin(4 * MIB, 4 * MIB)
        assert sig1 is not None
        assert patcher.vmm_pool._chunks[0].mapped is False
        assert patcher.vmm_pool._chunks[1].mapped is True
        patcher.unpin_range(4 * MIB, 4 * MIB)

        # regression: concurrent fault/unpin vs partially_unload never pins an unmapped chunk
        patcher.vbar.set_watermark_limit(12 * MIB)
        errors: list[BaseException] = []

        def _fault_loop():
            try:
                for _ in range(40):
                    s = patcher.vbar.fault(patcher.vbar.base_addr, 4 * MIB)
                    assert s is not None
                    assert patcher.vmm_pool._chunks[0].mapped is True
                    patcher.vbar.unpin(patcher.vbar.base_addr, 4 * MIB)
            except BaseException as exc:
                errors.append(exc)

        def _unload_loop():
            try:
                for _ in range(40):
                    patcher.partially_unload(dev, 12 * MIB)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_fault_loop)
        t2 = threading.Thread(target=_unload_loop)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors, f"fault vs partially_unload race errors: {errors}"
        assert patcher.vbar.leaked_pin_count() == 0

        # regression: non-empty patches raises NotImplementedError instead of silently no-oping
        patcher.patches["layer.weight"] = [("lora",)]
        with pytest.raises(NotImplementedError, match="weight patches"):
            patcher.partially_load(dev, 4 * MIB)
        patcher.patches.clear()
    finally:
        patcher.close()


def test_recreate_error_paths_slab_arena_skip_vbars_free_hook_and_dlpack_exc():
    """regression, regression, regression, regression + P2: recreate error paths, slab skip, vbars_free->prefix, pending."""
    dev = torch.device("cpu")

    # regression: _recreate_chunk_uncompressed handles synchronize failure (restores old_comp, releases new_handle once)
    # and _map_handle failure (no double-release, preserves dirty data in shadow_cpu)
    class _FailRecreateLib(_MemMockCudaLibWithProps):
        def __init__(self):
            super().__init__()
            self.released_handles: list[int] = []
            self.fail_map_once = False

        def cuMemRelease(self, h):
            self.released_handles.append(int(h.value if hasattr(h, "value") else h))
            return super().cuMemRelease(h)

        def cuMemMap(self, va, sz, off, h, flags):
            if self.fail_map_once:
                self.fail_map_once = False
                return 700
            return super().cuMemMap(va, sz, off, h, flags)

    lib = _FailRecreateLib()
    drv = _CudaVmmDriver(lib=lib)
    pool = VmmPool(
        total_bytes=4 * MIB,
        device=dev,
        chunk_bytes=4 * MIB,
        preserve_bytes=4 * MIB,
        ephemeral_scratch=True,
        vmm_driver=drv,
        compression=True,
        attr_107=1,
        driver_model="linux_tcc",
        num_gpus_p2p=False,
        sm_copy_fn=None,
    )
    try:
        pool.map_bytes()
        c0 = pool._chunks[0]
        lib.mem[:16] = b"\xee" * 16
        pool.mark_range_dirty(0, 16)
        # 1) synchronize raises -> old_comp restored, new_handle released exactly once
        orig_sync = drv.synchronize
        drv.synchronize = lambda _d: (_ for _ in ()).throw(RuntimeError("sync boom"))  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="sync boom"):
            pool._recreate_chunk_uncompressed(c0, "write_fallback_no_sm_copy")
        assert c0.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC
        assert c0.mapped is True
        assert len(lib.released_handles) == 1
        drv.synchronize = orig_sync  # type: ignore[method-assign]

        # 2) _map_handle fails -> no double release of new_handle, dirty data stashed in shadow_cpu
        lib.released_handles.clear()
        lib.fail_map_once = True
        with pytest.raises(RuntimeError, match="mem_map"):
            pool._recreate_chunk_uncompressed(c0, "write_fallback_no_sm_copy")
        # old_handle + new_handle each released ONCE (2 total, no duplicate handles!)
        assert len(lib.released_handles) == len(set(lib.released_handles)) == 2
        assert c0.shadow_cpu is not None and c0.shadow_cpu[:16] == b"\xee" * 16
    finally:
        pool.destroy()

    # regression: slab_arena_lend skips an in-forward arena and lends from an idle arena
    vbar_idle = SlabModelVBAR(size=4 * MIB, device=dev, page_size=4 * MIB, use_native_if_available=False, slab_arena=True)
    vbar_busy = SlabModelVBAR(size=4 * MIB, device=dev, page_size=4 * MIB, use_native_if_available=False, slab_arena=True)
    try:
        vbar_idle.vmm_pool.map_bytes()
        vbar_busy.vmm_pool.map_bytes()
        # Ensure busy arena is lowest priority (visited first)
        vbar_busy.deprioritize()
        with vbar_busy.forward_scope():
            lent = slab_arena_lend(4 * MIB, device=dev)
            assert lent == 4 * MIB
            assert vbar_busy.loaded_size() == 4 * MIB
            assert vbar_idle.loaded_size() == 0
        # P2: run_pending_reclaim keeps reclaim_pending=True when watermark clamp leaves lent_bytes > 0
        vbar_idle.set_watermark_limit(0)
        vbar_idle.schedule_reclaim()
        assert vbar_idle.run_pending_reclaim() == 0
        assert vbar_idle.reclaim_pending is True
        vbar_idle.set_watermark_limit(4 * MIB)
        assert vbar_idle.run_pending_reclaim() == 4 * MIB
        assert vbar_idle.reclaim_pending is False
    finally:
        vbar_idle.close()
        vbar_busy.close()

    # vbars_free invokes registered pressure-release hooks when VBAR eviction falls short
    hook_calls: list[int] = []

    def _dummy_release_hook(target_bytes: int) -> int:
        hook_calls.append(target_bytes)
        return min(target_bytes, 4096)

    register_vbars_free_hook(_dummy_release_hook)
    try:
        freed = vbars_free(1024 * 1024, device=dev)
        assert freed >= 4096
        assert len(hook_calls) == 1
    finally:
        unregister_vbars_free_hook(_dummy_release_hook)
def test_shadow_arc_expert_slab_cache_two_hit_admission_and_fixed_va():
    """Verify 2-hit scan resistance, fixed-VA slot immutability, ARC adaptation, and pinning."""
    slot_bytes = 2 * MIB
    cache = ShadowArcExpertSlabCache(
        num_slots=4,
        slot_bytes=slot_bytes,
        base_va=0x200000000,
        ghost_capacity=16,
        two_hit_admission=True,
    )
    assert cache.total_slab_bytes == 8 * MIB

    # 1) Cold 1-hit scan of 8 experts: every 1st access bypasses into B1 without polluting slots
    for eid in range(8):
        res = cache.access(("L0", eid))
        assert res.hit is False
        assert res.admitted is False
        assert res.bypassed is True
        assert res.slot is None
    st = cache.stats()
    assert st.resident_slots == 0
    assert st.b1_len == 8
    assert st.bypass_count == 8

    # 2) 2nd access to hot experts 0..3 hits B1 -> admitted into fixed-VA slots 0..3
    assigned_vas: dict[tuple[str, int], int] = {}
    for eid in range(4):
        res = cache.access(("L0", eid))
        assert res.hit is False
        assert res.admitted is True
        assert res.bypassed is False
        assert res.ghost_origin == "B1"
        assert res.slot is not None
        assert isinstance(res.slot, ExpertSlabSlot)
        assert res.slot.va_addr == 0x200000000 + res.slot.slot_idx * slot_bytes
        assigned_vas[("L0", eid)] = res.slot.va_addr
    assert len(set(assigned_vas.values())) == 4
    assert cache.stats().resident_slots == 4

    # 3) Subsequent accesses to hot experts are hits at the exact same immutable VAs
    for eid in range(4):
        res = cache.access(("L0", eid))
        assert res.hit is True
        assert res.slot is not None
        assert res.slot.va_addr == assigned_vas[("L0", eid)]

    # 4) Single-hit outlier scan (experts 100..109) MUST NOT evict any hot resident expert
    for outlier in range(100, 110):
        res = cache.access(("L0", outlier))
        assert res.bypassed is True
        assert res.evicted_key is None
    for eid in range(4):
        slot = cache.lookup(("L0", eid))
        assert slot is not None and slot.va_addr == assigned_vas[("L0", eid)]

    # 5) Pinning protects active layer experts from eviction; if all pinned, new 2-hit bypasses safely
    with cache.pin_scope([("L0", 0), ("L0", 1), ("L0", 2), ("L0", 3)]):
        assert cache.stats().pinned_slots == 4
        res_all_pinned = cache.access(("L0", 4))
        assert res_all_pinned.bypassed is True
        assert res_all_pinned.admitted is False
        assert cache.lookup(("L0", 0)) is not None

    # After unpin, 2nd hit on ("L0", 5) (still in B1) evicts one unpinned LRU expert and reuses its fixed VA
    res_admit = cache.access(("L0", 5))
    assert res_admit.admitted is True
    assert res_admit.evicted_key in assigned_vas
    assert res_admit.slot is not None
    assert res_admit.slot.va_addr == assigned_vas[res_admit.evicted_key]

    # 6) Re-accessing the evicted expert (now in B2) adapts p downward and re-admits
    evicted = res_admit.evicted_key
    p_before = cache.stats().p_target
    res_b2 = cache.access(evicted)
    assert res_b2.admitted is True
    assert res_b2.ghost_origin == "B2"
    assert cache.stats().p_target <= p_before
    assert cache.stats().b2_hits >= 1

    # 7) Cooperative eviction respects pins and returns freed bytes
    with cache.pin_scope([evicted]):
        freed = cache.evict_unpinned(max_slots=2)
        assert freed == 2 * slot_bytes
        assert cache.lookup(evicted) is not None
    assert cache.clear() >= 0
    assert cache.stats().resident_slots == 0


def test_shadow_arc_expert_slab_cache_vmm_pool_integration_and_threads():
    dev = torch.device("cpu")
    pool = VmmPool(total_bytes=8 * MIB, device=dev, chunk_bytes=2 * MIB, preserve_bytes=8 * MIB)
    try:
        cache = ShadowArcExpertSlabCache(num_slots=4, slot_bytes=2 * MIB, vmm_pool=pool)
        assert cache.base_va == pool.va_base

        errs: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                for step in range(40):
                    k = ("L1", (tid + step) % 6)
                    res = cache.access(k)
                    if res.slot is not None:
                        assert res.slot.va_addr == pool.va_base + res.slot.slot_idx * (2 * MIB)
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errs
        st = cache.stats()
        assert st.hits > 0
        assert st.hit_rate > 0.0
    finally:
        pool.destroy()


def test_u3_model_patcher_contract_delegation_guards_and_size_zero():
    dev = torch.device("cpu")
    lin = nn.Linear(64, 64, bias=False, dtype=torch.float16)
    lin.get_dtype = lambda: torch.float16  # type: ignore[attr-defined]
    p = VmmModelPatcherDynamic(
        model=lin,
        load_device=dev,
        offload_device=dev,
        size=0,
        ephemeral_scratch=True,
    )
    try:
        # size=0 computes module_size (rounded up to VMM page alignment)
        assert p.model_size() >= 64 * 64 * 2
        # model_dtype delegates to super() rather than hardcoding bfloat16
        assert p.model_dtype() == torch.float16
        # model_patches_models / model_patches_to delegate to super()
        moved: list[object] = []

        class _DummyPatch:
            def models(self):
                return ["aux_model"]

            def to(self, device):
                moved.append(device)
                return self

        p.model_options.setdefault("transformer_options", {}).setdefault("patches", {})["k"] = [_DummyPatch()]
        assert p.model_patches_models() == ["aux_model"]
        p.model_patches_to(dev)
        assert moved == [dev]

        # partially_load fails loudly for object_patches, wrappers, and callbacks
        p_obj = p.clone()
        p_obj.object_patches["x"] = object()
        with pytest.raises(NotImplementedError, match="object_patches"):
            p_obj.partially_load(dev)
        p_obj.close()

        p_wrap = p.clone()
        p_wrap.wrappers["test_wrap"] = {"k": [lambda x: x]}
        with pytest.raises(NotImplementedError, match="wrappers"):
            p_wrap.partially_load(dev)
        p_wrap.close()

        p_cb = p.clone()
        p_cb.callbacks["test_cb"] = {"k": [lambda *a: None]}
        with pytest.raises(NotImplementedError, match="callbacks"):
            p_cb.partially_load(dev)
        p_cb.close()
    finally:
        p.close()


def test_u3_pythonapi_not_mutated_and_type_hints_valid():
    import ctypes as _ctypes
    import typing as _typing
    import comfy.vmm_slab_patcher as _vmm

    # Private PYFUNCTYPE wrappers must be distinct from process-global ctypes.pythonapi
    # and must NOT clobber torch's py_object argtypes on PyCapsule_IsValid/GetPointer
    assert _vmm._PYCAPSULE_NEW is not _ctypes.pythonapi.PyCapsule_New
    assert _vmm._PYCAPSULE_IS_VALID is not _ctypes.pythonapi.PyCapsule_IsValid
    assert _vmm._PYCAPSULE_GET_POINTER is not _ctypes.pythonapi.PyCapsule_GetPointer
    assert _ctypes.pythonapi.PyCapsule_IsValid.argtypes != (_ctypes.c_void_p, _ctypes.c_char_p)
    assert _ctypes.pythonapi.PyCapsule_GetPointer.argtypes != (_ctypes.c_void_p, _ctypes.c_char_p)

    # Sequence is imported so typing.get_type_hints works on pin_scope
    hints = _typing.get_type_hints(ShadowArcExpertSlabCache.pin_scope)
    assert "expert_keys" in hints


def test_u3_oom_exception_type_and_node_boundary_best_effort(monkeypatch):
    import comfy.vmm_slab_patcher as vmm_slab_patcher

    dev = torch.device("cpu")
    p1 = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=4 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
        slab_arena=True,
    )
    p2 = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=4 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
        slab_arena=True,
    )
    try:
        # SlabModelVBAR.alloc raises _OOM_EXCEPTION (torch.OutOfMemoryError) on OOM
        with pytest.raises(vmm_slab_patcher._OOM_EXCEPTION):
            p1.vbar.alloc(16 * MIB)

        # fault_and_pin raises _OOM_EXCEPTION when vbar.fault returns None
        monkeypatch.setattr(p1.vbar, "fault", lambda _addr, _n: None)
        with pytest.raises(vmm_slab_patcher._OOM_EXCEPTION):
            p1.fault_and_pin(0, 2 * MIB)
        monkeypatch.undo()

        # slab_arena_node_boundary catches _OOM_EXCEPTION per arena, keeps pending=True, continues
        p1.partially_load(dev, 4 * MIB)
        p2.partially_load(dev, 4 * MIB)
        assert p1.lend_vram(2 * MIB) == 2 * MIB
        assert p2.lend_vram(2 * MIB) == 2 * MIB
        p1.schedule_reclaim()
        p2.schedule_reclaim()

        def _fail_oom():
            raise vmm_slab_patcher._OOM_EXCEPTION("borrower still holds VRAM")

        monkeypatch.setattr(p1.vbar, "reclaim_vram", _fail_oom)
        reclaimed = vmm_slab_patcher.slab_arena_node_boundary(dev)
        assert p1.vbar._reclaim_pending is True
        assert reclaimed == 2 * MIB
        assert p2.vbar._reclaim_pending is False
    finally:
        p1.close()
        p2.close()


def test_u3_clone_shared_device_sync_after_gc_dynamic_vbar_restore_rocm_dlpack_and_lendable(monkeypatch):
    import gc
    import sys
    import comfy.vmm_slab_patcher as vmm_slab_patcher

    dev = torch.device("cpu")
    off_dev = torch.device("meta")
    model = nn.Identity()
    sentinel_vbar = object()
    model.dynamic_vbars = {dev: sentinel_vbar}

    orig = VmmModelPatcherDynamic(
        model=model,
        load_device=dev,
        offload_device=off_dev,
        size=4 * MIB,
        chunk_bytes=2 * MIB,
        preserve_bytes=0,
        ephemeral_scratch=True,
    )
    clone = orig.clone()
    try:
        assert model.dynamic_vbars[dev] is orig.vbar
        # Shared pool state: loading via orig immediately updates clone.current_loaded_device()
        assert clone.current_loaded_device() == off_dev
        orig.partially_load(dev, 4 * MIB)
        assert clone.current_loaded_device() == dev

        # Delete orig and GC -> _sync_loaded_memory still updates model.model_loaded_weight_memory
        orig.close()
        del orig
        gc.collect()
        clone.partially_unload(off_dev, 4 * MIB)
        assert model.model_loaded_weight_memory == 0
        assert clone.current_loaded_device() == off_dev

        # lendable_chunks excludes dirty chunks without reload_fn/backing_file_path beyond preserve_bytes
        clone.partially_load(dev, 4 * MIB)
        assert len(clone.vmm_pool.lendable_chunks()) == 2
        clone.vmm_pool.write_bytes(2 * MIB, b"\x01" * 16)  # chunk 1 dirty, beyond preserve_bytes=0
        lendable_indices = [c.chunk_idx for c in clone.vmm_pool.lendable_chunks()]
        assert 1 not in lendable_indices
        assert 0 in lendable_indices
    finally:
        clone.close()

    # Closing the final patcher restores the previous dynamic_vbars entry
    assert model.dynamic_vbars[dev] is sentinel_vbar

    # ROCm DLPack device_type == 10 (kDLROCM)
    captured_device_types: list[int] = []
    pool = VmmPool(total_bytes=4 * MIB, device=dev, chunk_bytes=2 * MIB, ephemeral_scratch=True)
    try:
        pool.map_bytes(2 * MIB)
        pool.is_cuda = True
        pool._injected_driver = False
        pool.backend = "rocm"

        def _fake_from_dlpack(view):
            captured_device_types.append(view._device_type)
            return torch.zeros((4,), dtype=torch.float32)

        monkeypatch.setattr(torch, "from_dlpack", _fake_from_dlpack)
        pool.as_tensor(0, (4,), torch.float32, writable=False)
        assert captured_device_types == [10]
    finally:
        pool.is_cuda = False
        pool.destroy()

    # Optional U1 import guard: _posix_fadvise_dontneed does not crash if aimdo_io_bridge unavailable
    monkeypatch.setitem(sys.modules, "comfy.aimdo_io_bridge", None)
    vmm_slab_patcher._posix_fadvise_dontneed(-1, 0, 4096)


def test_u3_r2_content_contract_clone_guards_aimdo_dirty_and_out_of_order_close():
    import gc
    import weakref
    from comfy.model_patcher import ModelPatcher

    dev = torch.device("cpu")
    lin = nn.Linear(32, 32, bias=False, dtype=torch.float32)

    # [P1-2] Missing content contract raises ValueError
    with pytest.raises(ValueError, match="content contract"):
        VmmModelPatcherDynamic(model=lin, load_device=dev, offload_device=dev, size=4 * MIB)

    # [P1-1] clone() and partially_load() reject hook_patches, injections, and force_deepcopy=True
    p = VmmModelPatcherDynamic(
        model=lin,
        load_device=dev,
        offload_device=dev,
        size=4 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        with pytest.raises(NotImplementedError, match="force_deepcopy"):
            p.clone(force_deepcopy=True)

        p_hook = p.clone()
        p_hook.hook_patches["h"] = {"k": [object()]}
        with pytest.raises(NotImplementedError, match="hook_patches"):
            p_hook.partially_load(dev)
        with pytest.raises(NotImplementedError, match="hook_patches"):
            p_hook.clone()
        p_hook.close()

        p_inj = p.clone()
        p_inj.injections["inj"] = [object()]
        with pytest.raises(NotImplementedError, match="injections"):
            p_inj.partially_load(dev)
        with pytest.raises(NotImplementedError, match="injections"):
            p_inj.clone()
        p_inj.close()

        # Attribute parity against base ModelPatcher.clone()
        base_mp = ModelPatcher(model=nn.Linear(8, 8), load_device=dev, offload_device=dev, size=1024)
        base_clone = base_mp.clone()
        vmm_clone = p.clone()
        try:
            missing_attrs = set(vars(base_clone).keys()) - set(vars(vmm_clone).keys())
            assert not missing_attrs, f"VmmModelPatcherDynamic.clone() missing ModelPatcher attrs: {missing_attrs}"
        finally:
            vmm_clone.close()
    finally:
        p.close()

    # [P1-3] aimdo_to_tensor marks chunks dirty on non-native SlabModelVBAR(slab_arena=True)
    vbar = SlabModelVBAR(
        size=4 * MIB,
        device=dev,
        page_size=2 * MIB,
        use_native_if_available=False,
        slab_arena=True,
    )
    try:
        vbar.vmm_pool.map_bytes(4 * MIB)
        assert len(vbar.vmm_pool.lendable_chunks()) == 2
        alloc = vbar.alloc(2 * MIB)
        t = aimdo_to_tensor(alloc, device=dev)
        assert t.numel() == 2 * MIB
        lendable_indices = [c.chunk_idx for c in vbar.vmm_pool.lendable_chunks()]
        assert 0 not in lendable_indices
        assert 1 in lendable_indices
    finally:
        vbar.close()

    # [P1-4] Out-of-order close does NOT restore a dead/closed VBAR, and prev_vbar is weakref'd
    m2 = nn.Identity()
    pa = VmmModelPatcherDynamic(
        model=m2, load_device=dev, offload_device=dev, size=4 * MIB, chunk_bytes=2 * MIB, ephemeral_scratch=True
    )
    pb = VmmModelPatcherDynamic(
        model=m2, load_device=dev, offload_device=dev, size=4 * MIB, chunk_bytes=2 * MIB, ephemeral_scratch=True
    )
    assert m2.dynamic_vbars[dev] is pb.vbar
    pa.close()  # A closes first; entry still belongs to B
    assert m2.dynamic_vbars[dev] is pb.vbar
    pb.close()  # B closes second; A's vbar is already _closed -> must pop, NOT reinstall dead vbar
    assert dev not in m2.dynamic_vbars

    # Weakref check: closing pa and dropping strong ref allows GC without pb holding it alive
    class _WeakVbar:
        _closed = False

    m3 = nn.Identity()
    prev_obj = _WeakVbar()
    prev_wref = weakref.ref(prev_obj)
    m3.dynamic_vbars = {dev: prev_obj}
    pc = VmmModelPatcherDynamic(
        model=m3, load_device=dev, offload_device=dev, size=4 * MIB, chunk_bytes=2 * MIB, ephemeral_scratch=True
    )
    del prev_obj
    gc.collect()
    assert prev_wref() is None
    pc.close()
    assert dev not in m3.dynamic_vbars


def test_destroy_defers_unmap_release_and_address_free_while_dlpack_live():
    unmap_calls: list[int] = []
    release_calls: list[int] = []
    addr_free_calls: list[int] = []

    class _TrackingDriver:
        backend = "cuda"

        def granularity(self, _dev: int) -> int:
            return 2 * MIB

        def address_reserve(self, _size: int, _align: int) -> int:
            return 0x5000_0000

        def address_free(self, va: int, _size: int) -> int:
            addr_free_calls.append(va)
            return 0

        def mem_create(self, _size: int, _dev: int, **_kw) -> int:
            return 77

        def mem_map(self, _va: int, _size: int, _h: int) -> int:
            return 0
        def mem_set_access(self, _va: int, _size: int, _dev: int) -> int:
            return 0

        def mem_unmap(self, va: int, _size: int) -> int:
            unmap_calls.append(va)
            return 0

        def mem_release(self, h: int) -> int:
            release_calls.append(h)
            return 0

        def synchronize(self, _dev) -> None:
            pass

    pool = VmmPool(
        total_bytes=2 * MIB,
        device=torch.device("cuda:0"),
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
        vmm_driver=_TrackingDriver(),
    )
    pool.map_bytes(2 * MIB)
    pool._on_dlpack_acquired()
    pool.destroy()

    # While DLPack export is live, NOTHING may be unmapped, released, or freed
    assert unmap_calls == []
    assert release_calls == []
    assert addr_free_calls == []
    assert pool._destroy_deferred is True
    assert pool._chunks[0].mapped is True

    # Releasing the last DLPack export executes unmap + release + address_free together
    pool._on_dlpack_released()
    assert unmap_calls == [0x5000_0000]
    assert release_calls == [77]
    assert addr_free_calls == [0x5000_0000]
    assert pool.va_base == 0


def test_aimdo_to_tensor_routes_gpu_through_as_tensor_and_unindexed_cuda_device(monkeypatch):
    # 1) Unindexed torch.device("cuda") resolves to current_device() == 1 once at construction
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    class _DummyDrv:
        backend = "cuda"
        def granularity(self, dev: int) -> int:
            assert dev == 1
            return 2 * MIB
        def address_reserve(self, _size: int, _align: int) -> int:
            return 0x6000_0000
        def address_free(self, _va: int, _size: int) -> int:
            return 0
        def mem_create(self, _size: int, _dev: int, **_kw) -> int:
            return 1
        def mem_map(self, _va: int, _size: int, _h: int) -> int:
            return 0
        def mem_set_access(self, _va: int, _size: int, _dev: int) -> int:
            return 0
        def mem_unmap(self, _va: int, _size: int) -> int:
            return 0
        def mem_release(self, _h: int) -> int:
            return 0
        def synchronize(self, _dev) -> None:
            pass

    m = nn.Identity()
    patcher = VmmModelPatcherDynamic(
        model=m,
        load_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
        vmm_driver=_DummyDrv(),
    )
    try:
        assert patcher.load_device == torch.device("cuda:1")
        assert patcher.vmm_pool.device == torch.device("cuda:1")
        assert patcher.vmm_pool.device_index == 1
        assert patcher.vbar.device == 1

        # 2) aimdo_to_tensor routes GPU slab-backed tensors through VmmPool.as_tensor(..., writable=True)
        as_tensor_calls: list[tuple[int, tuple[int, ...], torch.dtype, bool]] = []
        sentinel = torch.zeros(512, dtype=torch.uint8)

        def _fake_as_tensor(off: int, shape: tuple[int, ...], dtype: torch.dtype, *, writable: bool = True):
            as_tensor_calls.append((off, shape, dtype, writable))
            return sentinel

        monkeypatch.setattr(patcher.vmm_pool, "as_tensor", _fake_as_tensor)
        alloc = patcher.vbar.alloc(512)
        out = aimdo_to_tensor(alloc)
        assert out is sentinel
        assert as_tensor_calls == [(0, (512,), torch.uint8, True)]
    finally:
        patcher.close()


def test_write_bytes_dirty_before_upload_and_rollback_unmap_failure():
    # 1) write_bytes marks chunk 0 dirty BEFORE chunk 1 upload fails
    upload_count = [0]

    class _FailSecondUploadDrv:
        backend = "cuda"
        def granularity(self, _dev: int) -> int:
            return 2 * MIB
        def address_reserve(self, _size: int, _align: int) -> int:
            return 0x7000_0000
        def address_free(self, _va: int, _size: int) -> int:
            return 0
        def mem_create(self, _size: int, _dev: int, **_kw) -> int:
            return 10 + upload_count[0]
        def mem_map(self, _va: int, _size: int, _h: int) -> int:
            return 0
        def mem_set_access(self, _va: int, _size: int, _dev: int) -> int:
            return 0
        def mem_unmap(self, _va: int, _size: int) -> int:
            return 0
        def mem_release(self, _h: int) -> int:
            return 0
        def memcpy_htod(self, _va: int, _src: int, _n: int) -> int:
            upload_count[0] += 1
            return 0 if upload_count[0] == 1 else 700
        def synchronize(self, _dev) -> None:
            pass

    pool = VmmPool(
        total_bytes=4 * MIB,
        device=torch.device("cuda:0"),
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
        vmm_driver=_FailSecondUploadDrv(),
    )
    try:
        pool.map_bytes(4 * MIB)
        with pytest.raises(RuntimeError, match="memcpy_htod.*failed"):
            pool.write_bytes(2 * MIB - 16, b"\xAB" * 32)
        assert pool._chunks[0].dirty is True
    finally:
        pool.destroy()

    # 2) _map_single_chunk rollback: failed mem_unmap leaves mapped=True and handle intact for destroy()
    unmap_rc = [99]
    released_handles: list[int] = []

    class _FailUnmapRollbackDrv:
        backend = "cuda"
        def granularity(self, _dev: int) -> int:
            return 2 * MIB
        def address_reserve(self, _size: int, _align: int) -> int:
            return 0x7100_0000
        def address_free(self, _va: int, _size: int) -> int:
            return 0
        def mem_create(self, _size: int, _dev: int, **_kw) -> int:
            return 42
        def mem_map(self, _va: int, _size: int, _h: int) -> int:
            return 0
        def mem_set_access(self, _va: int, _size: int, _dev: int) -> int:
            return 0
        def mem_unmap(self, _va: int, _size: int) -> int:
            return unmap_rc[0]
        def mem_release(self, h: int) -> int:
            released_handles.append(h)
            return 0
        def synchronize(self, _dev) -> None:
            pass

    def _boom_reload(_p, _off, _sz):
        raise RuntimeError("reload boom")

    pool2 = VmmPool(
        total_bytes=2 * MIB,
        device=torch.device("cuda:0"),
        chunk_bytes=2 * MIB,
        reload_fn=_boom_reload,
        vmm_driver=_FailUnmapRollbackDrv(),
    )
    with pytest.raises(RuntimeError, match="reload boom"):
        pool2.map_bytes(2 * MIB)
    # Because mem_unmap returned rc=99, chunk stays mapped=True with handle=42 intact (not released!)
    assert pool2._chunks[0].mapped is True
    assert pool2._chunks[0].handle == 42
    assert released_handles == []
    # Now destroy() cleans it up when unmap succeeds
    unmap_rc[0] = 0
    pool2.destroy()
    assert released_handles == [42]


def test_close_discards_dynamic_patchers_vbars_reset_device_scoped_and_partially_load_residency(monkeypatch):
    import sys
    import types

    dev = torch.device("cpu")
    # 1) close() discards id(self) from model.dynamic_patchers BEFORE refcount early return
    unpin_calls: list[int] = []
    m = nn.Linear(8, 8)
    p1 = VmmModelPatcherDynamic(
        model=m, load_device=dev, offload_device=dev, size=2 * MIB, chunk_bytes=2 * MIB, ephemeral_scratch=True
    )
    p2 = p1.clone()
    assert id(p1) in m.dynamic_patchers
    assert id(p2) in m.dynamic_patchers
    monkeypatch.setattr(p1, "unpin_all_weights", lambda: unpin_calls.append(1))
    monkeypatch.setattr(p2, "unpin_all_weights", lambda: unpin_calls.append(2))
    p2.close()
    assert id(p2) not in m.dynamic_patchers
    assert id(p1) in m.dynamic_patchers
    assert unpin_calls == []  # p1 still alive
    p1.close()
    assert id(p1) not in m.dynamic_patchers
    assert unpin_calls == [1]  # last patcher close triggers unpin_all_weights()

    # 2) vbars_reset_watermark_limits(device) calls global native reset ONLY when device is None
    native_reset_calls = [0]
    fake_pkg = types.ModuleType("comfy_aimdo")
    fake_ctrl = types.ModuleType("comfy_aimdo.control")
    fake_ctrl.lib = object()
    fake_ctrl.devctxs = {0: object()}
    fake_vbar_mod = types.ModuleType("comfy_aimdo.model_vbar")
    fake_vbar_mod.vbars_reset_watermark_limits = lambda: native_reset_calls.__setitem__(0, native_reset_calls[0] + 1)
    fake_pkg.control = fake_ctrl
    fake_pkg.model_vbar = fake_vbar_mod
    monkeypatch.setitem(sys.modules, "comfy_aimdo", fake_pkg)
    monkeypatch.setitem(sys.modules, "comfy_aimdo.control", fake_ctrl)
    monkeypatch.setitem(sys.modules, "comfy_aimdo.model_vbar", fake_vbar_mod)

    vbars_reset_watermark_limits(device=torch.device("cuda:0"))
    assert native_reset_calls[0] == 0
    vbars_reset_watermark_limits(device=None)
    assert native_reset_calls[0] == 1

    # 3) partially_load() ensures model weights move to load_device when ephemeral_scratch=True
    moved_to: list[torch.device] = []
    m_res = nn.Linear(4, 4)
    p_res = VmmModelPatcherDynamic(
        model=m_res, load_device=dev, offload_device=dev, size=2 * MIB, chunk_bytes=2 * MIB, ephemeral_scratch=True
    )
    try:
        # Simulate load_device == cuda:0 with real CUDA available and CPU-resident nn.Linear
        p_res.load_device = torch.device("cuda:0")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(m_res, "to", lambda target: (moved_to.append(torch.device(target)), m_res)[1])
        p_res.partially_load(torch.device("cuda:0"), 2 * MIB)
        assert moved_to == [torch.device("cuda:0")]
    finally:
        p_res.close()

    # 4) register_vbars_free_hook passes device to 2-arg hooks and keeps 1-arg compat
    seen_2arg: list[tuple[int, object]] = []
    seen_1arg: list[int] = []

    def _hook_2arg(remaining: int, device=None) -> int:
        seen_2arg.append((remaining, device))
        return 0

    def _hook_1arg(remaining: int) -> int:
        seen_1arg.append(remaining)
        return 0

    register_vbars_free_hook(_hook_2arg)
    register_vbars_free_hook(_hook_1arg)
    try:
        vbars_free(4096, device=torch.device("cuda:1"))
        assert seen_2arg == [(4096, torch.device("cuda:1"))]
        assert seen_1arg == [4096]
    finally:
        unregister_vbars_free_hook(_hook_2arg)
        unregister_vbars_free_hook(_hook_1arg)


def test_vbars_free_hook_keyword_only_device_dispatch():
    seen_kw: list[tuple[int, object]] = []
    seen_pos_only: list[tuple[int, object]] = []

    def _hook_kw_only(remaining: int, *, device=None) -> int:
        seen_kw.append((remaining, device))
        return 1024

    def _hook_pos_only(remaining: int, dev, /) -> int:
        seen_pos_only.append((remaining, dev))
        return 512

    register_vbars_free_hook(_hook_kw_only)
    register_vbars_free_hook(_hook_pos_only)
    try:
        freed = vbars_free(4096, device=torch.device("cuda:2"))
        assert freed == 1536
        assert seen_kw == [(4096, torch.device("cuda:2"))]
        assert seen_pos_only == [(3072, torch.device("cuda:2"))]
    finally:
        unregister_vbars_free_hook(_hook_kw_only)
        unregister_vbars_free_hook(_hook_pos_only)


def test_vmm_pool_content_valid_failed_restore_and_rollback_unmap():
    class _FaultyUnmapDriver:
        def __init__(self):
            self.fail_unmap = True
            self.next_handle = 100
            self.unmap_calls = 0
            self.release_calls = 0

        def granularity(self, device_index: int) -> int:
            return 2 * MIB

        def address_reserve(self, size: int, alignment: int) -> int:
            return 0x7000_0000_0000

        def address_free(self, va: int, size: int) -> int:
            return 0

        def mem_create(self, size: int, device_index: int, compression_type: int = 0) -> int:
            self.next_handle += 1
            return self.next_handle

        def mem_map(self, va: int, size: int, handle: int) -> int:
            return 0

        def mem_set_access(self, va: int, size: int, device_index: int) -> int:
            return 0

        def mem_unmap(self, va: int, size: int) -> int:
            self.unmap_calls += 1
            return 700 if self.fail_unmap else 0

        def mem_release(self, handle: int) -> int:
            self.release_calls += 1
            return 0

        def synchronize(self, device: Any) -> None:
            return None

    drv = _FaultyUnmapDriver()
    reload_attempts = [0]
    fail_reload = [True]

    def _reload(pool: VmmPool, off: int, sz: int) -> None:
        reload_attempts[0] += 1
        if fail_reload[0]:
            raise RuntimeError("injected restore failure")

    pool = VmmPool(
        total_bytes=4 * MIB,
        device=torch.device("cuda:0"),
        chunk_bytes=2 * MIB,
        preserve_bytes=0,
        reload_fn=_reload,
        vmm_driver=drv,
    )
    vbar = SlabModelVBAR(
        size=4 * MIB,
        device=torch.device("cuda:0"),
        vmm_pool=pool,
        page_size=2 * MIB,
        use_native_if_available=False,
    )
    try:
        # 1) Restore fails AND rollback mem_unmap fails -> chunk stays mapped for destroy()
        #    but content_valid is False and serial is zeroed.
        with pytest.raises(RuntimeError, match="injected restore failure"):
            vbar.fault(vbar.base_addr, 2 * MIB)

        c0 = pool._chunks[0]
        assert c0.mapped is True
        assert c0.content_valid is False
        assert c0.serial == 0
        assert c0.pin_count == 0

        # 2) read_bytes / write_bytes reject the invalid chunk.
        with pytest.raises(RuntimeError, match="invalid contents"):
            pool.read_bytes(0, 16)
        with pytest.raises(RuntimeError, match="invalid contents"):
            pool.write_bytes(0, b"0123456789abcdef")

        # 3) While cleanup mem_unmap still fails, a retry fault MUST raise instead of pinning!
        with pytest.raises(RuntimeError, match="cleanup mem_unmap failed"):
            vbar.fault(vbar.base_addr, 2 * MIB)
        assert c0.pin_count == 0
        assert c0.content_valid is False

        # 4) Once unmap and reload succeed, fault cleans up, remaps, restores, and pins cleanly.
        drv.fail_unmap = False
        fail_reload[0] = False
        sig = vbar.fault(vbar.base_addr, 2 * MIB)
        assert sig is not None
        assert c0.mapped is True
        assert c0.content_valid is True
        assert c0.serial > 0
        assert c0.pin_count == 1
        assert int(sig[0]) == c0.serial
        vbar.unpin(vbar.base_addr, 2 * MIB)
        assert c0.pin_count == 0
    finally:
        drv.fail_unmap = False
        vbar.close()


def test_vmm_patcher_non_slab_weights_backing_file_and_ephemeral_load_unload(monkeypatch):
    dev_cpu = torch.device("cpu")
    dev_cuda = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    with tempfile.TemporaryDirectory(prefix="comfy_vmm_nonslab_") as td:
        backing = Path(td) / "weights_backing.bin"

        # Test BOTH backing_file_path and ephemeral_scratch=True with an ordinary CPU nn.Linear
        for mode, kwargs in (
            ("backing_file_path", {"backing_file_path": backing}),
            ("ephemeral_scratch", {"ephemeral_scratch": True}),
        ):
            model = nn.Linear(16, 16)
            expected_model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            moves: list[torch.device] = []
            monkeypatch.setattr(
                model, "to", lambda target, _m=model, _mv=moves: (_mv.append(torch.device(target)), _m)[1]
            )

            patcher = VmmModelPatcherDynamic(
                model=model,
                load_device=dev_cpu,
                offload_device=dev_cpu,
                size=4 * MIB,
                chunk_bytes=2 * MIB,
                **kwargs,
            )
            try:
                # Simulate CUDA load_device with CPU offload_device on pure CPU test host.
                patcher.load_device = dev_cuda
                patcher.offload_device = dev_cpu

                # Budget smaller than ordinary weights must raise OOM rather than returning 0 and
                # leaving ordinary weights stranded on CPU (which would fail in CUDA forward).
                with pytest.raises(getattr(torch, "OutOfMemoryError", MemoryError)):
                    patcher.partially_load(dev_cuda, expected_model_bytes // 2)
                assert moves == [], f"{mode}: sub-weight budget must not move model"
                assert patcher._non_slab_loaded_bytes == 0
                assert patcher.loaded_size() == 0

                # Partial budget fitting ordinary weights loads them FIRST without exceeding budget.
                loaded_partial = patcher.partially_load(dev_cuda, 2 * MIB)
                assert loaded_partial == expected_model_bytes
                assert moves == [dev_cuda], f"{mode}: partial load must move ordinary weights first"
                assert patcher._non_slab_loaded_bytes == expected_model_bytes
                assert patcher.loaded_size() == expected_model_bytes <= 2 * MIB

                # Full load (extra_memory=0): backing_file_path maps the slab while keeping ordinary
                # weights resident; ephemeral_scratch without slab-bound tensors skips eager slab
                # mapping to avoid double-allocating VRAM. Because the mock model.to() is a no-op
                # on CPU, observed tensor devices remain cpu so partially_load rightly retries moving.
                patcher.partially_load(dev_cuda, 0)
                assert moves == [dev_cuda, dev_cuda], f"{mode}: observed CPU tensors should retry moving to load_device"
                assert patcher._non_slab_loaded_bytes == expected_model_bytes
                expected_slab_mapped = 4 * MIB if mode == "backing_file_path" else 0
                assert patcher.vmm_pool.mapped_bytes == expected_slab_mapped
                assert patcher.loaded_size() == expected_slab_mapped + expected_model_bytes

                # Full unload moves ordinary non-slab weights back to offload_device and zeroes loaded_size().
                freed = patcher.partially_unload(dev_cpu, 0)
                assert freed == expected_slab_mapped + expected_model_bytes
                assert moves[-1] == dev_cpu, f"{mode}: full unload must offload non-slab weights"
                assert patcher._non_slab_loaded_bytes == 0
                assert patcher.loaded_size() == 0
                assert patcher.current_loaded_device() == dev_cpu

                # Reload then close() must also offload non-slab weights rather than stranding them.
                moves.clear()
                patcher.partially_load(dev_cuda, 0)
                assert moves == [dev_cuda]
                assert patcher._non_slab_loaded_bytes == expected_model_bytes
                patcher.close()
                assert moves == [dev_cuda, dev_cpu]
                assert patcher._non_slab_loaded_bytes == 0
            finally:
                patcher.close()

    # Slab-bound tensor inside VMM pool must NOT trigger model.to() or non-slab byte accounting.
    slab_model = nn.Module()
    moves_slab: list[torch.device] = []
    monkeypatch.setattr(
        slab_model, "to", lambda target: (moves_slab.append(torch.device(target)), slab_model)[1]
    )
    p_slab = VmmModelPatcherDynamic(
        model=slab_model,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        p_slab.partially_load(dev_cpu, 0)
        slab_view = p_slab.as_tensor(0, (16, 16), torch.float32)
        slab_model.register_buffer("w_slab", slab_view)
        p_slab.load_device = dev_cuda
        p_slab.offload_device = dev_cpu
        p_slab.partially_load(dev_cuda, 0)
        assert moves_slab == []
        assert p_slab._non_slab_loaded_bytes == 0
        assert p_slab.loaded_size() == 2 * MIB
    finally:
        p_slab.close()


def test_u3_r3_unified_budget_clone_non_slab_offload_as_tensor_invalid_and_hook_bind(monkeypatch):
    dev_cpu = torch.device("cpu")
    dev_cuda = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # 1) Unified budget when extra_memory == self.size: 2 MiB ordinary weights + 2 MiB slab
    #    with a 2 MiB request must NOT allocate 4 MiB.
    big_linear = nn.Linear(512, 1024, bias=False)  # 512 * 1024 * 4 = 2 MiB
    big_bytes = sum(p.numel() * p.element_size() for p in big_linear.parameters())
    assert big_bytes == 2 * MIB
    moves_eq: list[torch.device] = []
    monkeypatch.setattr(
        big_linear, "to", lambda target: (moves_eq.append(torch.device(target)), big_linear)[1]
    )
    p_eq = VmmModelPatcherDynamic(
        model=big_linear,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        p_eq.load_device = dev_cuda
        p_eq.offload_device = dev_cpu
        loaded = p_eq.partially_load(dev_cuda, p_eq.size)
        assert loaded == 2 * MIB
        assert moves_eq == [dev_cuda]
        assert p_eq._non_slab_loaded_bytes == 2 * MIB
        assert p_eq.vmm_pool.mapped_bytes == 0
        assert p_eq.loaded_size() == 2 * MIB
    finally:
        p_eq.close()

    # 2) Hybrid model (slab-bound + 2 MiB ordinary weights) with extra_memory == self.size (2 MiB)
    #    must respect the same unified budget: load 2 MiB ordinary weights first, leave slab unmapped,
    #    and raise OOM when budget is smaller than the ordinary weights.
    hybrid_model = nn.Module()
    hybrid_model.register_parameter("w_ord", nn.Parameter(torch.zeros((512, 1024), dtype=torch.float32)))
    p_hyb = VmmModelPatcherDynamic(
        model=hybrid_model,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        p_hyb.partially_load(dev_cpu, 0)
        slab_buf = p_hyb.as_tensor(0, (16, 16), torch.float32)
        hybrid_model.register_buffer("w_slab", slab_buf)
        p_hyb.partially_unload(dev_cpu, 0)
        p_hyb.load_device = dev_cuda
        p_hyb.offload_device = dev_cpu
        hyb_moves: list[torch.device] = []
        monkeypatch.setattr(
            p_hyb,
            "_move_non_slab_weights",
            lambda target, force=False: (hyb_moves.append(torch.device(target)), (True, 2 * MIB))[1],
        )
        with pytest.raises(getattr(torch, "OutOfMemoryError", MemoryError)):
            p_hyb.partially_load(dev_cuda, 1 * MIB)
        assert hyb_moves == []
        assert p_hyb.vmm_pool.mapped_bytes == 0

        loaded_hyb = p_hyb.partially_load(dev_cuda, p_hyb.size)
        assert loaded_hyb == 2 * MIB
        assert hyb_moves == [dev_cuda]
        assert p_hyb.vmm_pool.mapped_bytes == 0
        assert p_hyb._non_slab_loaded_bytes == 2 * MIB
        assert p_hyb.loaded_size() == 2 * MIB
    finally:
        p_hyb.close()

    # 3) Shared non-slab accounting across clones: parent loads -> clone -> close parent -> close clone offloads.
    m_clone = nn.Linear(16, 16)
    clone_bytes = sum(p.numel() * p.element_size() for p in m_clone.parameters())
    moves_clone: list[torch.device] = []
    monkeypatch.setattr(
        m_clone, "to", lambda target: (moves_clone.append(torch.device(target)), m_clone)[1]
    )
    parent = VmmModelPatcherDynamic(
        model=m_clone,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    child = None
    try:
        parent.load_device = dev_cuda
        parent.offload_device = dev_cpu
        parent.partially_load(dev_cuda, 0)
        assert moves_clone == [dev_cuda]
        assert parent._non_slab_loaded_bytes == clone_bytes

        child = parent.clone()
        assert child._non_slab_loaded_bytes == clone_bytes
        assert child.loaded_size() == parent.loaded_size()

        # Closing parent defers cleanup while child is alive.
        parent.close()
        assert moves_clone == [dev_cuda]
        assert child._non_slab_loaded_bytes == clone_bytes

        # Closing child (last ref) must offload ordinary non-slab weights back to CPU.
        child.close()
        assert moves_clone == [dev_cuda, dev_cpu]
        assert child._non_slab_loaded_bytes == 0
        assert m_clone.model_loaded_weight_memory == 0
    finally:
        if child is not None:
            child.close()
        parent.close()

    # 4) VmmPool.as_tensor rejects overlapping chunk with content_valid=False (CPU and DLPack paths).
    pool = VmmPool(total_bytes=2 * MIB, device=dev_cpu, chunk_bytes=2 * MIB, ephemeral_scratch=True)
    try:
        pool.map_bytes(2 * MIB)
        pool._chunks[0].content_valid = False
        with pytest.raises(RuntimeError, match="invalid content"):
            pool.as_tensor(0, (4,), torch.float32, writable=False)

        dlpack_called = [0]
        monkeypatch.setattr(
            torch,
            "from_dlpack",
            lambda view: (dlpack_called.__setitem__(0, dlpack_called[0] + 1), torch.zeros(4))[1],
        )
        pool.is_cuda = True
        pool._injected_driver = False
        with pytest.raises(RuntimeError, match="invalid content"):
            pool.as_tensor(0, (4,), torch.float32, writable=False)
        assert dlpack_called[0] == 0
    finally:
        pool.is_cuda = False
        pool.destroy()

    # 5) register_vbars_free_hook uses Signature.bind(): hook(rem, dev, **kw) binds as pos_device.
    seen_pos_kw: list[tuple[int, object, dict]] = []

    def _hook_pos_and_kwargs(rem: int, dev, **kw) -> int:
        seen_pos_kw.append((rem, dev, dict(kw)))
        return 0

    def _hook_invalid(a, b, c) -> int:
        return 0

    with pytest.raises(TypeError):
        register_vbars_free_hook(_hook_invalid)

    register_vbars_free_hook(_hook_pos_and_kwargs)
    try:
        vbars_free(8192, device=torch.device("cuda:0"))
        assert seen_pos_kw == [(8192, torch.device("cuda:0"), {})]
    finally:
        unregister_vbars_free_hook(_hook_pos_and_kwargs)


def test_u3_r4_non_slab_view_accounting_oom_on_tight_budget_and_whole_chunk_budget(monkeypatch):
    dev_cpu = torch.device("cpu")
    dev_cuda = torch.device("cuda:0")
    oom_exc = getattr(torch, "OutOfMemoryError", MemoryError)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # 1) Disjoint views of one CPU storage must be budgeted as separate destination allocations
    #    matching model.to(cuda), while duplicate references to the same tensor object dedup by id().
    base_storage = torch.zeros(2 * MIB, dtype=torch.uint8)
    view_a = base_storage[: 1 * MIB]
    view_b = base_storage[1 * MIB :]
    assert view_a.untyped_storage().data_ptr() == view_b.untyped_storage().data_ptr()
    assert VmmModelPatcherDynamic._non_slab_tensor_bytes([view_a, view_b]) == 2 * MIB
    assert VmmModelPatcherDynamic._non_slab_tensor_bytes([view_a, view_a, view_b]) == 2 * MIB

    view_model = nn.Module()
    view_model.register_buffer("part_a", view_a)
    view_model.register_buffer("part_b", view_b)
    moves_view: list[torch.device] = []
    monkeypatch.setattr(
        view_model, "to", lambda target: (moves_view.append(torch.device(target)), view_model)[1]
    )
    p_view = VmmModelPatcherDynamic(
        model=view_model,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        p_view.load_device = dev_cuda
        p_view.offload_device = dev_cpu
        # 2) Budget of 1 MiB is insufficient for the two 1 MiB views (2 MiB total) -> must raise OOM!
        with pytest.raises(oom_exc):
            p_view.partially_load(dev_cuda, 1 * MIB)
        assert moves_view == []
        assert p_view._non_slab_loaded_bytes == 0
        assert p_view.vmm_pool.mapped_bytes == 0

        # Budget of 2 MiB fits both views (2 MiB total) without overflowing into the slab.
        loaded = p_view.partially_load(dev_cuda, 2 * MIB)
        assert loaded == 2 * MIB
        assert moves_view == [dev_cuda]
        assert p_view._non_slab_loaded_bytes == 2 * MIB
        assert p_view.vmm_pool.mapped_bytes == 0
        assert p_view.loaded_size() == 2 * MIB
    finally:
        p_view.close()

    # 3) Whole-chunk slab budget check: chunk_bytes (8 MiB) > page_bytes (2 MiB).
    #    A 2 MiB or 6 MiB budget MUST map 0 bytes (never trigger an 8 MiB chunk allocation);
    #    an 8 MiB or 10 MiB budget maps exactly 1 chunk (8 MiB).
    p_chunk = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=16 * MIB,
        chunk_bytes=8 * MIB,
        ephemeral_scratch=True,
    )
    try:
        assert p_chunk.vmm_pool is not None
        assert p_chunk.vmm_pool.page_bytes == 2 * MIB
        assert [c.size_bytes for c in p_chunk.vmm_pool._chunks] == [8 * MIB, 8 * MIB]

        assert p_chunk.partially_load(dev_cpu, 2 * MIB) == 0
        assert p_chunk.vmm_pool.mapped_bytes == 0

        assert p_chunk.partially_load(dev_cpu, 6 * MIB) == 0
        assert p_chunk.vmm_pool.mapped_bytes == 0

        assert p_chunk.partially_load(dev_cpu, 10 * MIB) == 8 * MIB
        assert p_chunk.vmm_pool.mapped_bytes == 8 * MIB

        assert p_chunk.partially_load(dev_cpu, 4 * MIB) == 0
        assert p_chunk.vmm_pool.mapped_bytes == 8 * MIB

        assert p_chunk.partially_load(dev_cpu, 8 * MIB) == 8 * MIB
        assert p_chunk.vmm_pool.mapped_bytes == 16 * MIB
    finally:
        p_chunk.close()


def test_u3_r5_ordinary_model_no_double_alloc_and_partial_oom_rollback(monkeypatch):
    dev_cpu = torch.device("cpu")
    dev_cuda = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    oom_cls = getattr(torch, "OutOfMemoryError", MemoryError)

    # 1) Ordinary model with default inferred size and no slab-bound tensors, no reload_fn,
    #    and no backing_file_path: ComfyUI's full-load sentinel extra_memory=1e32 must move
    #    ordinary weights once and NOT eagerly map the unused VMM slab (no VRAM double-alloc).
    model_ord = nn.Sequential(nn.Linear(512, 512, bias=False), nn.Linear(512, 512, bias=False))
    ord_bytes = sum(p.numel() * p.element_size() for p in model_ord.parameters())
    assert ord_bytes == 2 * MIB
    ord_moves: list[torch.device] = []
    monkeypatch.setattr(
        model_ord,
        "to",
        lambda target: (ord_moves.append(torch.device(target)), model_ord)[1],
    )
    p_ord = VmmModelPatcherDynamic(
        model=model_ord,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=0,  # default inferred size (~2 MiB)
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        p_ord.load_device = dev_cuda
        p_ord.offload_device = dev_cpu

        loaded = p_ord.partially_load(dev_cuda, 1e32)
        assert loaded == ord_bytes
        assert ord_moves == [dev_cuda]
        assert p_ord._non_slab_loaded_bytes == ord_bytes
        assert p_ord.vmm_pool is not None
        assert p_ord.vmm_pool.mapped_bytes == 0
        assert p_ord.loaded_size() == ord_bytes
        assert model_ord.model_loaded_weight_memory == ord_bytes

        # Explicit slab consumers can still map on demand via vmm_pool.map_bytes().
        mapped_on_demand = p_ord.vmm_pool.map_bytes(2 * MIB)
        assert mapped_on_demand == 2 * MIB
        assert p_ord.vmm_pool.mapped_bytes == 2 * MIB
    finally:
        p_ord.close()

    # 2) Partial model.to(target_dev) OOM rollback: simulate layer 0 moving to load_device
    #    before layer 1 raises OOM. Rollback must restore layer 0 to offload_device and keep
    #    _non_slab_loaded_bytes == 0 before re-raising.
    class _TrackedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor, fake_dev: torch.device):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
            obj._fake_dev = fake_dev
            return obj

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return self._fake_dev

        def to(self, *args, **kwargs):  # type: ignore[override]
            target = torch.device(args[0]) if args else torch.device(kwargs["device"])
            return _TrackedTensor(self.as_subclass(torch.Tensor).clone(), target)

    class _TrackedParam(nn.Parameter):
        @staticmethod
        def __new__(cls, data: torch.Tensor, fake_dev: torch.device):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
            obj._fake_dev = fake_dev
            return obj

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return self._fake_dev

        @property
        def data(self):  # type: ignore[override]
            return _TrackedTensor(self.as_subclass(torch.Tensor), self._fake_dev)

        @data.setter
        def data(self, value) -> None:  # type: ignore[override]
            self._fake_dev = value.device

    model_oom = nn.Module()
    layer0 = nn.Module()
    layer1 = nn.Module()
    layer0.register_parameter("weight", _TrackedParam(torch.ones(64, 64), dev_cpu))
    layer0.register_buffer("scale", _TrackedTensor(torch.ones(64), dev_cpu))
    layer1.register_parameter("weight", _TrackedParam(torch.ones(64, 64), dev_cpu))
    model_oom.add_module("layer0", layer0)
    model_oom.add_module("layer1", layer1)

    def _failing_to(target):
        tdev = torch.device(target)
        if tdev == dev_cuda:
            # Layer 0 param & buffer move onto GPU, then layer 1 OOMs.
            layer0._parameters["weight"].data = layer0._parameters["weight"].data.to(dev_cuda)
            layer0._buffers["scale"] = layer0._buffers["scale"].to(dev_cuda)
            raise oom_cls("simulated CUDA OOM on layer1")
        for m in (layer0, layer1):
            p = m._parameters["weight"]
            p.data = p.data.to(tdev)
        layer0._buffers["scale"] = layer0._buffers["scale"].to(tdev)
        return model_oom

    monkeypatch.setattr(model_oom, "to", _failing_to)

    p_oom = VmmModelPatcherDynamic(
        model=model_oom,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        p_oom.load_device = dev_cuda
        p_oom.offload_device = dev_cpu

        with pytest.raises(oom_cls):
            p_oom.partially_load(dev_cuda, 1e32)

        # Layer 0 param & buffer must have been rolled back to dev_cpu and residency counter must be 0.
        assert layer0._parameters["weight"].device == dev_cpu
        assert layer0._buffers["scale"].device == dev_cpu
        assert layer1._parameters["weight"].device == dev_cpu
        assert p_oom._non_slab_loaded_bytes == 0
        assert p_oom.loaded_size() == 0

        # 3) Cleanup reconciliation: even if a tensor is stranded on load_device while
        #    _non_slab_loaded_bytes == 0, partially_unload(), unpatch_model(), and close()
        #    must reconcile actual tensor devices and offload it back to offload_device.
        layer0._parameters["weight"].data = layer0._parameters["weight"].data.to(dev_cuda)
        assert p_oom._non_slab_loaded_bytes == 0
        assert layer0._parameters["weight"].device == dev_cuda
        freed_unpatch = p_oom.partially_unload(dev_cpu, 0)
        assert freed_unpatch == layer0._parameters["weight"].numel() * layer0._parameters["weight"].element_size()
        assert layer0._parameters["weight"].device == dev_cpu

        layer0._parameters["weight"].data = layer0._parameters["weight"].data.to(dev_cuda)
        assert p_oom._non_slab_loaded_bytes == 0
        p_oom.unpatch_model(dev_cpu, unpatch_weights=True)
        assert layer0._parameters["weight"].device == dev_cpu

        layer0._parameters["weight"].data = layer0._parameters["weight"].data.to(dev_cuda)
        assert p_oom._non_slab_loaded_bytes == 0
        p_oom.close()
        assert layer0._parameters["weight"].device == dev_cpu
    finally:
        p_oom.close()


def test_u3_r6_partial_resident_retry_and_failed_close_offload_retry(monkeypatch):
    dev_cpu = torch.device("cpu")
    dev_cuda = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    oom_cls = getattr(torch, "OutOfMemoryError", MemoryError)

    class _TrackedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor, fake_dev: torch.device):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
            obj._fake_dev = fake_dev
            return obj

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return self._fake_dev

        def to(self, *args, **kwargs):  # type: ignore[override]
            target = torch.device(args[0]) if args else torch.device(kwargs["device"])
            return _TrackedTensor(self.as_subclass(torch.Tensor).clone(), target)

    class _TrackedParam(nn.Parameter):
        @staticmethod
        def __new__(cls, data: torch.Tensor, fake_dev: torch.device):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
            obj._fake_dev = fake_dev
            return obj

        @property
        def device(self) -> torch.device:  # type: ignore[override]
            return self._fake_dev

        @property
        def data(self):  # type: ignore[override]
            return _TrackedTensor(self.as_subclass(torch.Tensor), self._fake_dev)

        @data.setter
        def data(self, value) -> None:  # type: ignore[override]
            self._fake_dev = value.device

    model = nn.Module()
    layers = []
    for idx in range(3):
        m = nn.Module()
        # Start with layer0 already resident on dev_cuda, layer1 & layer2 on dev_cpu.
        init_dev = dev_cuda if idx == 0 else dev_cpu
        m.register_parameter("weight", _TrackedParam(torch.ones(64, 64), init_dev))
        model.add_module(f"layer{idx}", m)
        layers.append(m)

    layer_bytes = layers[0]._parameters["weight"].numel() * layers[0]._parameters["weight"].element_size()
    total_bytes = 3 * layer_bytes

    state = {"fail_load_on_layer2": True, "fail_offload": False, "move_calls": 0}

    def _custom_to(target):
        tdev = torch.device(target)
        state["move_calls"] += 1
        if tdev == dev_cuda:
            if state["fail_load_on_layer2"]:
                # Move layer1 onto GPU, then OOM before layer2 completes.
                layers[1]._parameters["weight"].data = layers[1]._parameters["weight"].data.to(dev_cuda)
                raise oom_cls("simulated OOM on layer2")
            for m in layers:
                p = m._parameters["weight"]
                if p.device != dev_cuda:
                    p.data = p.data.to(dev_cuda)
            return model
        if state["fail_offload"]:
            raise RuntimeError("transient offload error")
        for m in layers:
            p = m._parameters["weight"]
            p.data = p.data.to(tdev)
        return model

    monkeypatch.setattr(model, "to", _custom_to)

    patcher = VmmModelPatcherDynamic(
        model=model,
        load_device=dev_cpu,
        offload_device=dev_cpu,
        size=2 * MIB,
        chunk_bytes=2 * MIB,
        ephemeral_scratch=True,
    )
    try:
        patcher.load_device = dev_cuda
        patcher.offload_device = dev_cpu

        # 1) First load fails mid-way on layer2: rollback restores ONLY layer1 (moved in this attempt),
        #    keeps pre-existing layer0 on dev_cuda, and records positive residency (layer_bytes).
        with pytest.raises(oom_cls):
            patcher.partially_load(dev_cuda, 1e32)
        assert layers[0]._parameters["weight"].device == dev_cuda
        assert layers[1]._parameters["weight"].device == dev_cpu
        assert layers[2]._parameters["weight"].device == dev_cpu
        assert patcher._non_slab_loaded_bytes == layer_bytes
        assert model.model_loaded_weight_memory == layer_bytes

        # 2) Retry with tight budget (< 2 * layer_bytes unmoved) must raise OOM rather than
        #    short-circuiting on _non_slab_loaded_bytes > 0 and leaving layer1/layer2 on CPU.
        state["fail_load_on_layer2"] = False
        with pytest.raises(oom_cls):
            patcher.partially_load(dev_cuda, layer_bytes)
        assert layers[1]._parameters["weight"].device == dev_cpu
        assert layers[2]._parameters["weight"].device == dev_cpu
        assert patcher._non_slab_loaded_bytes == layer_bytes

        # 3) Retry with exact budget for remaining unmoved bytes (2 * layer_bytes < total_bytes)
        #    moves layer1 & layer2 onto dev_cuda and updates residency to total_bytes.
        loaded = patcher.partially_load(dev_cuda, 2 * layer_bytes)
        assert loaded == 2 * layer_bytes
        assert all(m._parameters["weight"].device == dev_cuda for m in layers)
        assert patcher._non_slab_loaded_bytes == total_bytes
        assert model.model_loaded_weight_memory == total_bytes

        # Already fully resident -> subsequent partially_load returns 0 without moving.
        calls_before = state["move_calls"]
        assert patcher.partially_load(dev_cuda, 1e32) == 0
        assert state["move_calls"] == calls_before

        # 4) Failed final offload in close(): must preserve measured residency (never overwrite
        #    model_loaded_weight_memory with 0), keep _closed=False, and allow retry on a second
        #    close() WITHOUT decrementing _pool_refcount a second time.
        state["fail_offload"] = True
        patcher.close()
        assert patcher._refcount_released is True
        assert patcher._pool_refcount[0] == 0
        assert patcher._pending_final_offload is True
        assert patcher._closed is False
        assert patcher._non_slab_loaded_bytes == total_bytes
        assert model.model_loaded_weight_memory == total_bytes
        assert all(m._parameters["weight"].device == dev_cuda for m in layers)

        # Second close() retries offload cleanly and does NOT double-decrement _pool_refcount.
        state["fail_offload"] = False
        patcher.close()
        assert patcher._pool_refcount[0] == 0
        assert patcher._pending_final_offload is False
        assert patcher._closed is True
        assert patcher._non_slab_loaded_bytes == 0
        assert model.model_loaded_weight_memory == 0
        assert all(m._parameters["weight"].device == dev_cpu for m in layers)

        # Third close() is an idempotent no-op.
        patcher.close()
        assert patcher._pool_refcount[0] == 0
    finally:
        state["fail_offload"] = False
        patcher.close()
