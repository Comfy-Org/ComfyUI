"""VA-stable 2 MiB CUDA/ROCm VMM Dynamic ModelPatcher & Shadow-ARC expert slab cache.

Directly subclasses :class:`comfy.model_patcher.ModelPatcherDynamic` so ComfyUI's
native :func:`comfy.model_management.load_models_gpu`, :class:`LoadedModel`, and
:func:`comfy.model_management.free_memory` evict and reload VRAM physical
backing via ``cuMemUnmap`` / ``cuMemMap`` while preserving an immutable device
Virtual Address (VA) range (0 CUDA-graph recaptures, 0 bit diffs).
"""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import logging
import math
import mmap
import os
import platform
import copy
import threading
import time
import warnings
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import torch

import comfy.model_management
from comfy.model_patcher import CallbacksMP, ModelPatcher, ModelPatcherDynamic

_SUPPORTED_VMM_CALLBACK_KINDS = frozenset(
    {
        CallbacksMP.ON_LOAD,
        CallbacksMP.ON_CLONE,
        CallbacksMP.ON_DETACH,
        CallbacksMP.ON_UNLOAD_RAM,
    }
)

logger = logging.getLogger("comfy.vmm_slab_patcher")

MIB = 1024 * 1024
DEFAULT_PAGE_BYTES = 2 * MIB
DEFAULT_MAX_SHADOW_RAM_BYTES = 512 * MIB
_DIRECT_SPILL_CHUNK_BYTES = 16 * MIB
_DIRECT_ALIGN_BYTES = 4096

# Official comfy-aimdo ModelVBAR ABI constants (Comfy-Org/comfy-aimdo)
VBAR_PAGE_SIZE = 32 * MIB
VBAR_TENSOR_ALIGN = 512
VBAR_FAULT_SUCCESS = 0
VBAR_FAULT_OOM = 1
VBAR_FAULT_ERROR = 2
VBAR_RESIDENCY_RESIDENT = 1
VBAR_RESIDENCY_PINNED = 2

# CUDA Driver ABI pin matching comfy-aimdo src-cuda/dispatch.c
AIMDO_CUDA_ABI_VERSION = 12060
CU_GET_PROC_ADDRESS_DEFAULT = 0
CU_GET_PROC_ADDRESS_LEGACY_STREAM = 1 << 0
CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM = 1 << 1


class VmmReloadContractError(RuntimeError):
    """Raised when evicting dirty VMM ranges beyond preserve_bytes without a reload contract."""


def _posix_fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    """RAM-gated ``POSIX_FADV_DONTNEED`` (never unconditional, to avoid page-cache thrash)."""
    try:
        from comfy.aimdo_io_bridge import DEFAULT_DONTNEED_GATE
    except ImportError:
        return

    DEFAULT_DONTNEED_GATE.fadvise_dontneed(fd, offset, length)


def _write_file_direct_or_buffered(path: Path, offset: int, data: bytes) -> bool:
    """Write ``data`` to ``path`` at ``offset`` using O_DIRECT when aligned on Linux."""
    n = len(data)
    if n == 0:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    use_direct = (
        platform.system() == "Linux"
        and hasattr(os, "O_DIRECT")
        and (offset % _DIRECT_ALIGN_BYTES == 0)
        and (n % _DIRECT_ALIGN_BYTES == 0)
    )
    if use_direct:
        flags = os.O_RDWR | os.O_CREAT | os.O_DIRECT
        try:
            fd = os.open(str(path), flags, 0o600)
            try:
                buf = mmap.mmap(-1, n)
                try:
                    buf.write(data)
                    written = os.pwrite(fd, buf, offset)
                    if written != n:
                        raise OSError(f"short O_DIRECT pwrite: {written} != {n}")
                finally:
                    buf.close()
                _posix_fadvise_dontneed(fd, offset, n)
                return True
            finally:
                os.close(fd)
        except OSError:
            pass

    o_binary = getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT | o_binary, 0o600)
    try:
        if hasattr(os, "pwrite"):
            written = os.pwrite(fd, data, offset)
            if written != n:
                raise OSError(f"short pwrite: {written} != {n}")
        else:
            os.lseek(fd, offset, os.SEEK_SET)
            mv = memoryview(data)
            written = 0
            while written < n:
                w = os.write(fd, mv[written:])
                if w <= 0:
                    raise OSError(f"short write: {written} != {n}")
                written += w
        _posix_fadvise_dontneed(fd, offset, n)
    finally:
        os.close(fd)
    return False


def _read_file_direct_or_buffered(path: Path, offset: int, length: int) -> tuple[bytes, bool]:
    """Read ``length`` bytes from ``path`` at ``offset`` using O_DIRECT when aligned on Linux."""
    if length == 0:
        return b"", False
    use_direct = (
        platform.system() == "Linux"
        and hasattr(os, "O_DIRECT")
        and (offset % _DIRECT_ALIGN_BYTES == 0)
        and (length % _DIRECT_ALIGN_BYTES == 0)
    )
    if use_direct:
        try:
            fd = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
            try:
                buf = mmap.mmap(-1, length)
                try:
                    os.lseek(fd, offset, os.SEEK_SET)
                    nread = os.readv(fd, [buf])
                    if nread != length:
                        raise OSError(f"short O_DIRECT readv: {nread} != {length}")
                    out = buf[:length]
                finally:
                    buf.close()
                _posix_fadvise_dontneed(fd, offset, length)
                return out, True
            finally:
                os.close(fd)
        except OSError:
            pass

    o_binary = getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), os.O_RDONLY | o_binary)
    try:
        if hasattr(os, "pread"):
            out = os.pread(fd, length, offset)
        else:
            os.lseek(fd, offset, os.SEEK_SET)
            chunks: list[bytes] = []
            rem = length
            while rem > 0:
                part = os.read(fd, rem)
                if not part:
                    break
                chunks.append(part)
                rem -= len(part)
            out = b"".join(chunks)
        if len(out) != length:
            raise OSError(f"short pread: {len(out)} != {length}")
        _posix_fadvise_dontneed(fd, offset, length)
        return out, False
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# CUDA Driver VMM ctypes bindings (lazy; pure-CPU safe)
# ---------------------------------------------------------------------------


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_compressionType", ctypes.c_ubyte),
        ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
        ("allocFlags_usage", ctypes.c_ushort),
        ("allocFlags_reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


CU_MEM_ALLOCATION_TYPE_PINNED = 1
CU_MEM_LOCATION_TYPE_DEVICE = 1
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0

HIP_MEM_ALLOCATION_TYPE_PINNED = 1
HIP_MEM_LOCATION_TYPE_DEVICE = 1
HIP_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
HIP_MEM_ALLOC_GRANULARITY_MINIMUM = 0

# ---------------------------------------------------------------------------
# CUmemAllocationProp.allocFlags.compressionType (fail-closed generic compression / DCC)
# ---------------------------------------------------------------------------

CU_MEM_ALLOCATION_COMP_NONE = 0
CU_MEM_ALLOCATION_COMP_GENERIC = 1
# Verified against nvidia/cu13/include/cuda.h:
#   CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107
CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107

COMPRESSION_REASON_OK = "ok"
COMPRESSION_REASON_NOT_REQUESTED = "not_requested"
COMPRESSION_REASON_ATTR107_UNSUPPORTED = "attr107_unsupported"
# Deprecated alias retained for external callers importing the legacy symbol name
COMPRESSION_REASON_ATTR117_UNSUPPORTED = COMPRESSION_REASON_ATTR107_UNSUPPORTED
COMPRESSION_REASON_P2P_FAIL_CLOSED = "p2p_fail_closed"
COMPRESSION_REASON_RESTORE_FALLBACK_NO_SM_COPY = "restore_fallback_no_sm_copy"
COMPRESSION_REASON_WRITE_FALLBACK_NO_SM_COPY = "write_fallback_no_sm_copy"
COMPRESSION_REASON_DRIVER_GRANT_DOWNGRADE = "driver_granted_comp_none"
COMPRESSION_SUPPORTED_DRIVER_MODEL = "linux_tcc"
COMPRESSION_DEFAULT_DRIVER_MODEL = "unknown"


def resolve_vmm_compression(
    requested: bool,
    *,
    attr_107: Optional[int] = None,
    attr_117: Optional[int] = None,
    driver_model: str = COMPRESSION_DEFAULT_DRIVER_MODEL,
    num_gpus_p2p: bool = True,
) -> tuple[int, str]:
    """Resolve the VMM ``compressionType`` to request (fail-closed).

    Returns ``(CU_MEM_ALLOCATION_COMP_GENERIC, "ok")`` ONLY when compression is
    requested AND ``CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED`` (attr 107)
    equals 1 AND ``driver_model == "linux_tcc"`` AND no multi-GPU P2P peer access
    is enabled (``num_gpus_p2p is False``). Every other combination returns
    ``(CU_MEM_ALLOCATION_COMP_NONE, reason)`` with ``reason`` one of
    ``not_requested | attr107_unsupported | driver_model_<x>_unsupported |
    p2p_fail_closed``. Refusals of an explicit request are logged at WARNING.
    """
    if not bool(requested):
        return CU_MEM_ALLOCATION_COMP_NONE, COMPRESSION_REASON_NOT_REQUESTED
    if attr_107 is None and attr_117 is not None:
        warnings.warn(
            "attr_117 is deprecated (CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED is 107, not 117); "
            "pass attr_107 instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    attr_val = attr_107 if attr_107 is not None else (attr_117 if attr_117 is not None else 0)
    reason: Optional[str] = None
    try:
        attr_ok = not isinstance(attr_val, bool) and int(attr_val) == 1
    except (TypeError, ValueError):
        attr_ok = False
    dm = str(driver_model).strip().lower() if driver_model is not None else "unknown"
    if not attr_ok:
        reason = COMPRESSION_REASON_ATTR107_UNSUPPORTED
    elif dm != COMPRESSION_SUPPORTED_DRIVER_MODEL:
        reason = f"driver_model_{dm or 'unknown'}_unsupported"
    elif num_gpus_p2p is not False:
        # Fail-closed: anything other than an explicit False (True, None, truthy) refuses.
        reason = COMPRESSION_REASON_P2P_FAIL_CLOSED
    if reason is not None:
        logger.warning(
            "VMM COMP_GENERIC refused (reason=%s attr_107=%r driver_model=%r num_gpus_p2p=%r); "
            "falling back to CU_MEM_ALLOCATION_COMP_NONE",
            reason,
            attr_val,
            driver_model,
            num_gpus_p2p,
        )
        return CU_MEM_ALLOCATION_COMP_NONE, reason
    return CU_MEM_ALLOCATION_COMP_GENERIC, COMPRESSION_REASON_OK


def detect_vmm_backend(device: Optional[torch.device] = None) -> str:
    """Detect active GPU VMM backend ('cuda', 'rocm', or 'cpu')."""
    if device is not None and torch.device(device).type == "cpu":
        return "cpu"
    if getattr(torch.version, "hip", None):
        return "rocm"
    if getattr(torch.version, "cuda", None):
        return "cuda"
    return "cpu"


_OOM_EXCEPTION = getattr(torch, "OutOfMemoryError", MemoryError)


class _CudaVmmDriver:
    """Thin ctypes wrapper over libcuda.so VMM APIs pinned to AIMDO_CUDA_ABI_VERSION=12060.

    Matches official ``comfy-aimdo/src-cuda/dispatch.c`` by resolving VMM symbols via
    ``cuGetProcAddress_v2`` / ``cuGetProcAddress(..., cudaVersion=12060, flags)`` when
    available, falling back cleanly to direct ``ctypes`` symbol lookup.
    """

    backend: str = "cuda"

    def __init__(
        self,
        *,
        lib: Optional[Any] = None,
        abi_version: int = AIMDO_CUDA_ABI_VERSION,
        proc_address_flags: int = CU_GET_PROC_ADDRESS_DEFAULT,
    ) -> None:
        if lib is None:
            for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
                try:
                    lib = ctypes.CDLL(name)
                    break
                except OSError:
                    continue
        if lib is None:
            raise RuntimeError("Could not load libcuda.so for CUDA VMM")
        self.cu = lib
        self.abi_version = int(abi_version)
        self.proc_address_flags = int(proc_address_flags)
        self.resolved_via_get_proc_address: bool = False
        self.resolved_symbols: dict[str, str] = {}

        # Configure cuGetProcAddress_v2 / cuGetProcAddress if exported by driver
        self._get_proc_addr_v2 = getattr(self.cu, "cuGetProcAddress_v2", None)
        if self._get_proc_addr_v2 is not None and isinstance(self.cu, ctypes.CDLL):
            self._get_proc_addr_v2.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int),
            ]
            self._get_proc_addr_v2.restype = ctypes.c_int

        self._get_proc_addr = getattr(self.cu, "cuGetProcAddress", None)
        if self._get_proc_addr is not None and isinstance(self.cu, ctypes.CDLL):
            self._get_proc_addr.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            self._get_proc_addr.restype = ctypes.c_int

        self._fn_granularity = self._resolve_symbol(
            "cuMemGetAllocationGranularity",
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_CUmemAllocationProp), ctypes.c_int],
        )
        self._fn_addr_reserve = self._resolve_symbol(
            "cuMemAddressReserve",
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64],
        )
        self._fn_addr_free = self._resolve_symbol(
            "cuMemAddressFree",
            ctypes.c_int,
            [ctypes.c_uint64, ctypes.c_size_t],
        )
        self._fn_mem_create = self._resolve_symbol(
            "cuMemCreate",
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(_CUmemAllocationProp), ctypes.c_uint64],
        )
        self._fn_mem_map = self._resolve_symbol(
            "cuMemMap",
            ctypes.c_int,
            [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64],
        )
        self._fn_mem_set_access = self._resolve_symbol(
            "cuMemSetAccess",
            ctypes.c_int,
            [ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER(_CUmemAccessDesc), ctypes.c_size_t],
        )
        self._fn_mem_unmap = self._resolve_symbol(
            "cuMemUnmap",
            ctypes.c_int,
            [ctypes.c_uint64, ctypes.c_size_t],
        )
        self._fn_mem_release = self._resolve_symbol(
            "cuMemRelease",
            ctypes.c_int,
            [ctypes.c_uint64],
        )
        self._fn_memcpy_dtoh = self._resolve_symbol(
            "cuMemcpyDtoH",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t],
            fallback_name="cuMemcpyDtoH_v2",
        )
        self._fn_memcpy_htod = self._resolve_symbol(
            "cuMemcpyHtoD",
            ctypes.c_int,
            [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t],
            fallback_name="cuMemcpyHtoD_v2",
        )
        self._fn_ctx_sync = self._resolve_optional_symbol("cuCtxSynchronize", ctypes.c_int, [])
        # Compression grant verification (optional; absent on older drivers / mocks)
        self._fn_get_alloc_props = self._resolve_optional_symbol(
            "cuMemGetAllocationPropertiesFromHandle",
            ctypes.c_int,
            [ctypes.POINTER(_CUmemAllocationProp), ctypes.c_uint64],
        )

    def _resolve_symbol(
        self,
        symbol: str,
        restype: Any,
        argtypes: list[Any],
        *,
        fallback_name: Optional[str] = None,
    ) -> Any:
        # 1. Preferred: cuGetProcAddress_v2 / cuGetProcAddress pinned to AIMDO_CUDA_ABI_VERSION (12060)
        sym_bytes = symbol.encode("ascii")
        if self._get_proc_addr_v2 is not None:
            pfn = ctypes.c_void_p(0)
            status = ctypes.c_int(0)
            try:
                rc = self._get_proc_addr_v2(
                    sym_bytes,
                    ctypes.byref(pfn),
                    ctypes.c_int(self.abi_version),
                    ctypes.c_uint64(self.proc_address_flags),
                    ctypes.byref(status),
                )
                if rc == 0 and pfn.value:
                    self.resolved_via_get_proc_address = True
                    self.resolved_symbols[symbol] = f"cuGetProcAddress_v2(abi={self.abi_version})"
                    if isinstance(self.cu, ctypes.CDLL):
                        return ctypes.CFUNCTYPE(restype, *argtypes)(pfn.value)
                    return getattr(self.cu, fallback_name or symbol, getattr(self.cu, symbol))
            except Exception:
                pass

        if self._get_proc_addr is not None:
            pfn = ctypes.c_void_p(0)
            try:
                rc = self._get_proc_addr(
                    sym_bytes,
                    ctypes.byref(pfn),
                    ctypes.c_int(self.abi_version),
                    ctypes.c_uint64(self.proc_address_flags),
                )
                if rc == 0 and pfn.value:
                    self.resolved_via_get_proc_address = True
                    self.resolved_symbols[symbol] = f"cuGetProcAddress(abi={self.abi_version})"
                    if isinstance(self.cu, ctypes.CDLL):
                        return ctypes.CFUNCTYPE(restype, *argtypes)(pfn.value)
                    return getattr(self.cu, fallback_name or symbol, getattr(self.cu, symbol))
            except Exception:
                pass

        # 2. Direct CDLL / mock symbol fallback
        fn = getattr(self.cu, fallback_name, None) if fallback_name else None
        resolved_name = fallback_name if fn is not None else symbol
        if fn is None:
            fn = getattr(self.cu, symbol)
        if isinstance(self.cu, ctypes.CDLL):
            fn.argtypes = argtypes
            fn.restype = restype
        self.resolved_symbols[symbol] = f"direct:{resolved_name}"
        return fn

    def _resolve_optional_symbol(self, symbol: str, restype: Any, argtypes: list[Any]) -> Optional[Any]:
        try:
            return self._resolve_symbol(symbol, restype, argtypes)
        except Exception:
            return None

    def make_prop(
        self, device_index: int, compression_type: int = CU_MEM_ALLOCATION_COMP_NONE
    ) -> _CUmemAllocationProp:
        prop = _CUmemAllocationProp()
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = 0
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = int(device_index)
        prop.allocFlags_compressionType = (
            CU_MEM_ALLOCATION_COMP_GENERIC
            if int(compression_type) == CU_MEM_ALLOCATION_COMP_GENERIC
            else CU_MEM_ALLOCATION_COMP_NONE
        )
        return prop

    def get_allocation_compression(self, handle: int) -> Optional[int]:
        """Return the GRANTED ``compressionType`` of ``handle`` (None if unverifiable)."""
        if self._fn_get_alloc_props is None:
            return None
        prop = _CUmemAllocationProp()
        try:
            rc = self._fn_get_alloc_props(ctypes.byref(prop), ctypes.c_uint64(int(handle)))
        except Exception:
            return None
        if int(rc) != 0:
            return None
        return int(prop.allocFlags_compressionType)

    def granularity(self, device_index: int) -> int:
        prop = self.make_prop(device_index)
        gran = ctypes.c_size_t(0)
        rc = self._fn_granularity(
            ctypes.byref(gran), ctypes.byref(prop), CU_MEM_ALLOC_GRANULARITY_MINIMUM
        )
        if rc != 0:
            raise RuntimeError(f"cuMemGetAllocationGranularity failed rc={rc}")
        return int(gran.value)

    def address_reserve(self, total_bytes: int, align_bytes: int) -> int:
        va = ctypes.c_uint64(0)
        rc = self._fn_addr_reserve(
            ctypes.byref(va),
            ctypes.c_size_t(total_bytes),
            ctypes.c_size_t(align_bytes),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
        )
        if rc != 0 or va.value == 0:
            raise RuntimeError(f"cuMemAddressReserve({total_bytes}) failed rc={rc}")
        return int(va.value)

    def address_free(self, va_base: int, total_bytes: int) -> int:
        return int(self._fn_addr_free(ctypes.c_uint64(va_base), ctypes.c_size_t(total_bytes)))

    def mem_create(
        self, size_bytes: int, device_index: int, compression_type: int = CU_MEM_ALLOCATION_COMP_NONE
    ) -> int:
        prop = self.make_prop(device_index, compression_type=compression_type)
        h = ctypes.c_uint64(0)
        rc = self._fn_mem_create(
            ctypes.byref(h), ctypes.c_size_t(size_bytes), ctypes.byref(prop), ctypes.c_uint64(0)
        )
        if rc != 0:
            msg = f"cuMemCreate(sz={size_bytes}, compressionType={int(prop.allocFlags_compressionType)}) failed rc={rc}"
            if int(rc) == 2:  # CUDA_ERROR_OUT_OF_MEMORY
                raise _OOM_EXCEPTION(msg)
            raise RuntimeError(msg)
        return int(h.value)

    def mem_map(self, va_addr: int, size_bytes: int, handle: int) -> int:
        return int(
            self._fn_mem_map(
                ctypes.c_uint64(va_addr),
                ctypes.c_size_t(size_bytes),
                ctypes.c_size_t(0),
                ctypes.c_uint64(handle),
                ctypes.c_uint64(0),
            )
        )

    def mem_set_access(self, va_addr: int, size_bytes: int, device_index: int) -> int:
        access = _CUmemAccessDesc()
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = int(device_index)
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        return int(
            self._fn_mem_set_access(
                ctypes.c_uint64(va_addr),
                ctypes.c_size_t(size_bytes),
                ctypes.byref(access),
                ctypes.c_size_t(1),
            )
        )

    def mem_unmap(self, va_addr: int, size_bytes: int) -> int:
        return int(self._fn_mem_unmap(ctypes.c_uint64(va_addr), ctypes.c_size_t(size_bytes)))

    def mem_release(self, handle: int) -> int:
        return int(self._fn_mem_release(ctypes.c_uint64(handle)))

    def memcpy_dtoh(self, dst_ptr: Any, src_va: int, nbytes: int) -> int:
        return int(self._fn_memcpy_dtoh(dst_ptr, ctypes.c_uint64(src_va), ctypes.c_size_t(nbytes)))

    def memcpy_htod(self, dst_va: int, src_ptr: Any, nbytes: int) -> int:
        return int(self._fn_memcpy_htod(ctypes.c_uint64(dst_va), src_ptr, ctypes.c_size_t(nbytes)))

    def synchronize(self, device: torch.device) -> None:
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize(device)
        elif self._fn_ctx_sync is not None:
            self._fn_ctx_sync()


class _HipVmmDriver:
    """ROCm 7+ HIP VMM driver matching official ``comfy-aimdo/src-hip/dispatch.c``.

    Maps the 1:1 HIP VMM symbol table (``hipMemGetAllocationGranularity``,
    ``hipMemAddressReserve``, ``hipMemAddressFree``, ``hipMemCreate``, ``hipMemMap``,
    ``hipMemSetAccess``, ``hipMemUnmap``, ``hipMemRelease``, ``hipMemcpyDtoH``,
    ``hipMemcpyHtoD``) to the exact same interface as :class:`_CudaVmmDriver`.
    """

    backend: str = "rocm"
    abi_version: int = 70000
    resolved_via_get_proc_address: bool = False

    def __init__(self, *, lib: Optional[Any] = None) -> None:
        if lib is None:
            for name in ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so", "amdhip64.dll"):
                try:
                    lib = ctypes.CDLL(name)
                    break
                except OSError:
                    continue
        if lib is None:
            raise RuntimeError("Could not load libamdhip64.so for ROCm 7+ HIP VMM")
        self.hip = lib
        self.resolved_symbols: dict[str, str] = {}

        is_cdll = isinstance(self.hip, ctypes.CDLL)
        self._fn_granularity = self._bind(
            "hipMemGetAllocationGranularity",
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_CUmemAllocationProp), ctypes.c_int],
            is_cdll,
        )
        self._fn_addr_reserve = self._bind(
            "hipMemAddressReserve",
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64],
            is_cdll,
        )
        self._fn_addr_free = self._bind(
            "hipMemAddressFree",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_size_t],
            is_cdll,
        )
        self._fn_mem_create = self._bind(
            "hipMemCreate",
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.POINTER(_CUmemAllocationProp), ctypes.c_uint64],
            is_cdll,
        )
        self._fn_mem_map = self._bind(
            "hipMemMap",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64],
            is_cdll,
        )
        self._fn_mem_set_access = self._bind(
            "hipMemSetAccess",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_CUmemAccessDesc), ctypes.c_size_t],
            is_cdll,
        )
        self._fn_mem_unmap = self._bind(
            "hipMemUnmap",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_size_t],
            is_cdll,
        )
        self._fn_mem_release = self._bind(
            "hipMemRelease",
            ctypes.c_int,
            [ctypes.c_void_p],
            is_cdll,
        )
        self._fn_memcpy_dtoh = self._bind(
            "hipMemcpyDtoH",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
            is_cdll,
        )
        self._fn_memcpy_htod = self._bind(
            "hipMemcpyHtoD",
            ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
            is_cdll,
        )
        self._fn_dev_sync = getattr(self.hip, "hipDeviceSynchronize", None)
        if self._fn_dev_sync is not None and is_cdll:
            self._fn_dev_sync.argtypes = []
            self._fn_dev_sync.restype = ctypes.c_int

    def _bind(self, name: str, restype: Any, argtypes: list[Any], is_cdll: bool) -> Any:
        fn = getattr(self.hip, name)
        if is_cdll:
            fn.argtypes = argtypes
            fn.restype = restype
        self.resolved_symbols[name] = f"hip:{name}"
        return fn

    def make_prop(
        self, device_index: int, compression_type: int = CU_MEM_ALLOCATION_COMP_NONE
    ) -> _CUmemAllocationProp:
        # HIP VMM has no generic-compression allocation flag: compression_type is
        # accepted for interface parity and ignored (always COMP_NONE).
        prop = _CUmemAllocationProp()
        prop.type = HIP_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = 0
        prop.location.type = HIP_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = int(device_index)
        prop.allocFlags_compressionType = CU_MEM_ALLOCATION_COMP_NONE
        return prop

    def get_allocation_compression(self, handle: int) -> Optional[int]:
        """HIP never grants generic compression -> always COMP_NONE."""
        return CU_MEM_ALLOCATION_COMP_NONE

    def granularity(self, device_index: int) -> int:
        prop = self.make_prop(device_index)
        gran = ctypes.c_size_t(0)
        rc = self._fn_granularity(
            ctypes.byref(gran), ctypes.byref(prop), HIP_MEM_ALLOC_GRANULARITY_MINIMUM
        )
        if rc != 0:
            raise RuntimeError(f"hipMemGetAllocationGranularity failed rc={rc}")
        return int(gran.value)

    def address_reserve(self, total_bytes: int, align_bytes: int) -> int:
        va = ctypes.c_void_p(0)
        rc = self._fn_addr_reserve(
            ctypes.byref(va),
            ctypes.c_size_t(total_bytes),
            ctypes.c_size_t(align_bytes),
            ctypes.c_void_p(0),
            ctypes.c_uint64(0),
        )
        if rc != 0 or not va.value:
            raise RuntimeError(f"hipMemAddressReserve({total_bytes}) failed rc={rc}")
        return int(va.value)

    def address_free(self, va_base: int, total_bytes: int) -> int:
        return int(self._fn_addr_free(ctypes.c_void_p(va_base), ctypes.c_size_t(total_bytes)))

    def mem_create(
        self, size_bytes: int, device_index: int, compression_type: int = CU_MEM_ALLOCATION_COMP_NONE
    ) -> int:
        prop = self.make_prop(device_index, compression_type=compression_type)
        h = ctypes.c_void_p(0)
        rc = self._fn_mem_create(
            ctypes.byref(h), ctypes.c_size_t(size_bytes), ctypes.byref(prop), ctypes.c_uint64(0)
        )
        if rc != 0:
            msg = f"hipMemCreate(sz={size_bytes}) failed rc={rc}"
            if int(rc) == 2:  # hipErrorOutOfMemory
                raise _OOM_EXCEPTION(msg)
            raise RuntimeError(msg)
        return int(h.value or 0)

    def mem_map(self, va_addr: int, size_bytes: int, handle: int) -> int:
        return int(
            self._fn_mem_map(
                ctypes.c_void_p(va_addr),
                ctypes.c_size_t(size_bytes),
                ctypes.c_size_t(0),
                ctypes.c_void_p(handle),
                ctypes.c_uint64(0),
            )
        )

    def mem_set_access(self, va_addr: int, size_bytes: int, device_index: int) -> int:
        access = _CUmemAccessDesc()
        access.location.type = HIP_MEM_LOCATION_TYPE_DEVICE
        access.location.id = int(device_index)
        access.flags = HIP_MEM_ACCESS_FLAGS_PROT_READWRITE
        return int(
            self._fn_mem_set_access(
                ctypes.c_void_p(va_addr),
                ctypes.c_size_t(size_bytes),
                ctypes.byref(access),
                ctypes.c_size_t(1),
            )
        )

    def mem_unmap(self, va_addr: int, size_bytes: int) -> int:
        return int(self._fn_mem_unmap(ctypes.c_void_p(va_addr), ctypes.c_size_t(size_bytes)))

    def mem_release(self, handle: int) -> int:
        return int(self._fn_mem_release(ctypes.c_void_p(handle)))

    def memcpy_dtoh(self, dst_ptr: Any, src_va: int, nbytes: int) -> int:
        return int(self._fn_memcpy_dtoh(dst_ptr, ctypes.c_void_p(src_va), ctypes.c_size_t(nbytes)))

    def memcpy_htod(self, dst_va: int, src_ptr: Any, nbytes: int) -> int:
        return int(self._fn_memcpy_htod(ctypes.c_void_p(dst_va), src_ptr, ctypes.c_size_t(nbytes)))

    def synchronize(self, device: torch.device) -> None:
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize(device)
        elif self._fn_dev_sync is not None:
            self._fn_dev_sync()


def _create_vmm_driver(device: torch.device, backend: Optional[str] = None) -> Any:
    chosen = backend or detect_vmm_backend(device)
    if chosen == "rocm":
        return _HipVmmDriver()
    if chosen == "cuda":
        return _CudaVmmDriver()
    raise RuntimeError(f"Unsupported GPU VMM backend: {chosen!r}")


# ---------------------------------------------------------------------------
# Zero-copy DLPack View over VA-stable VMM device memory
# ---------------------------------------------------------------------------


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLPACK_DELETER_FUNC = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DLPACK_DELETER_FUNC),
]

_TORCH_TO_DLPACK_DTYPE: dict[torch.dtype, tuple[int, int]] = {
    torch.int8: (0, 8),
    torch.int16: (0, 16),
    torch.int32: (0, 32),
    torch.int64: (0, 64),
    torch.uint8: (1, 8),
    torch.float16: (2, 16),
    torch.float32: (2, 32),
    torch.float64: (2, 64),
    torch.bfloat16: (4, 16),
}

_LIVE_DLPACK_LOCK = threading.RLock()
_LIVE_DLPACK_HOLDERS: dict[int, Any] = {}

# Use c_void_p (NOT py_object!) for PyCapsule_Destructor so ctypes never
# INCREF/DECREFs a capsule whose refcount is already 0 during capsule_dealloc.
_PYCAPSULE_DESTRUCTOR = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

# Private PYFUNCTYPE prototypes so importing this module NEVER mutates
# process-global ctypes.pythonapi.PyCapsule_*.argtypes / .restype attributes.
_PYCAPSULE_NEW = ctypes.PYFUNCTYPE(
    ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
)(("PyCapsule_New", ctypes.pythonapi))
_PYCAPSULE_IS_VALID = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p
)(("PyCapsule_IsValid", ctypes.pythonapi))
_PYCAPSULE_GET_POINTER = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))


def _release_dlpack_key(key: Optional[int]) -> None:
    if not key:
        return
    with _LIVE_DLPACK_LOCK:
        holder = _LIVE_DLPACK_HOLDERS.pop(int(key), None)
    if holder is not None:
        pool = holder[0]
        if pool is not None:
            pool._on_dlpack_released()


@_DLPACK_DELETER_FUNC
def _dlpack_release_cb(ptr: Any) -> None:
    if not ptr:
        return
    key = ctypes.cast(ptr, ctypes.c_void_p).value
    _release_dlpack_key(key)


@_PYCAPSULE_DESTRUCTOR
def _dlpack_capsule_destructor(capsule_ptr: Any) -> None:
    """Release DLPack holder if the PyCapsule is GC'd unconsumed (still named ``dltensor``)."""
    try:
        if capsule_ptr and _PYCAPSULE_IS_VALID(capsule_ptr, b"dltensor"):
            ptr = _PYCAPSULE_GET_POINTER(capsule_ptr, b"dltensor")
            _release_dlpack_key(ptr)
    except Exception:
        pass


class _VmmDlpackView:
    """Zero-copy DLPack exporter pointing directly at a VA-stable VMM offset."""

    def __init__(
        self,
        pool: VmmPool,
        data_ptr: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device_type: int,
        device_id: int,
    ) -> None:
        self._pool = pool
        self._data_ptr = int(data_ptr)
        self._shape = tuple(int(s) for s in shape)
        self._dtype = dtype
        self._device_type = int(device_type)
        self._device_id = int(device_id)
        self._last_addr: Optional[int] = None

    def __dlpack_device__(self) -> tuple[int, int]:
        return (self._device_type, self._device_id)

    def __dlpack__(self, stream: Any = None) -> Any:
        code, bits = _TORCH_TO_DLPACK_DTYPE[self._dtype]
        ndim = len(self._shape)
        shape_arr = (ctypes.c_int64 * ndim)(*self._shape)
        strides = []
        stride = 1
        for dim in reversed(self._shape):
            strides.append(stride)
            stride *= dim
        strides.reverse()
        strides_arr = (ctypes.c_int64 * ndim)(*strides)

        managed = _DLManagedTensor()
        managed.dl_tensor.data = ctypes.c_void_p(self._data_ptr)
        managed.dl_tensor.device = _DLDevice(self._device_type, self._device_id)
        managed.dl_tensor.ndim = ndim
        managed.dl_tensor.dtype = _DLDataType(code, bits, 1)
        managed.dl_tensor.shape = shape_arr
        managed.dl_tensor.strides = strides_arr
        managed.dl_tensor.byte_offset = 0
        managed.manager_ctx = None
        managed.deleter = _dlpack_release_cb

        addr = ctypes.addressof(managed)
        self._last_addr = addr
        self._pool._on_dlpack_acquired()
        with _LIVE_DLPACK_LOCK:
            _LIVE_DLPACK_HOLDERS[addr] = (self._pool, managed, shape_arr, strides_arr)
        try:
            destructor_ptr = ctypes.cast(_dlpack_capsule_destructor, ctypes.c_void_p)
            return _PYCAPSULE_NEW(ctypes.c_void_p(addr), b"dltensor", destructor_ptr)
        except Exception:
            _release_dlpack_key(addr)
            self._last_addr = None
            raise


class _VmmCudaArrayView:
    """Zero-copy ``__cuda_array_interface__`` v3 view matching ``comfy_aimdo.torch``."""

    def __init__(self, ptr: int, size: int, *, writable: bool = True) -> None:
        self.__cuda_array_interface__ = {
            "shape": (int(size),),
            "typestr": "|u1",
            "data": (int(ptr), not bool(writable)),
            "version": 3,
        }


def get_tensor_from_raw_ptr(ptr: int, size: int, device: torch.device, *, writable: bool = True) -> torch.Tensor:
    """Drop-in equivalent of ``comfy_aimdo.torch.get_tensor_from_raw_ptr`` via CAI v3."""
    holder = _VmmCudaArrayView(ptr, size, writable=writable)
    return torch.as_tensor(holder, device=device)


def _resolve_explicit_device(device: Any) -> torch.device:
    """Resolve unindexed ``torch.device('cuda')`` once to the current CUDA device."""
    if isinstance(device, int):
        return torch.device(f"cuda:{device}" if device >= 0 else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        return torch.device(f"cuda:{idx}")
    return dev


def aimdo_to_tensor(alloc: tuple[Any, int, int], device: Optional[torch.device] = None) -> torch.Tensor:
    """Drop-in equivalent of ``comfy_aimdo.torch.aimdo_to_tensor(alloc, device)``."""
    vbar, ptr, size = alloc
    if isinstance(vbar, SlabModelVBAR) and not vbar.uses_native_aimdo and vbar.vmm_pool is not None:
        offset = int(ptr) - int(vbar.base_addr)
        # Route slab-backed tensors (CPU and GPU) through VmmPool.as_tensor(..., writable=True)
        # so both dirty-range tracking and DLPack export lifetime refcounting protect the export.
        return vbar.vmm_pool.as_tensor(offset, (int(size),), torch.uint8, writable=True)
    dev = (
        _resolve_explicit_device(device)
        if device is not None
        else torch.device(f"cuda:{getattr(vbar, 'device', 0)}")
    )
    return get_tensor_from_raw_ptr(int(ptr), int(size), dev)


# ---------------------------------------------------------------------------
# VA-stable 2 MiB CUDA / ROCm 7+ HIP VMM Pool
# ---------------------------------------------------------------------------


@dataclass
class VmmChunkRecord:
    chunk_idx: int
    offset_bytes: int
    size_bytes: int
    mapped: bool = False
    handle: int = 0
    shadow_cpu: Optional[bytes] = None
    dirty: bool = False
    spilled_to_backing: bool = False
    pin_count: int = 0
    serial: int = 0
    content_valid: bool = True
    # compressionType REQUESTED for this chunk on (re)map (persists across
    # unmap/remap so the compressed layout is preserved) and the verified GRANT.
    requested_compression_type: int = CU_MEM_ALLOCATION_COMP_NONE
    compression_type: int = CU_MEM_ALLOCATION_COMP_NONE
    compression_verified: bool = False
    compression_downgrade_reason: Optional[str] = None
    lent: bool = False


class VmmPool:
    """VA-stable VMM slab divided into 2 MiB-aligned physical chunks.

    The reserved Virtual Address (``va_base``) never moves across physical unmap
    and remap cycles, guaranteeing 0 CUDA-graph recaptures once remapped.

    Reload safety contract for data beyond ``preserve_bytes``:
      - Pass ``reload_fn(pool, offset_bytes, size_bytes)`` to reload immutable
        weights from safetensors/NVMe on remap (0 host RAM overhead), OR
      - Pass ``backing_file_path`` to spill/restore dirty chunks via bounded
        ``<= 16 MiB`` ``O_DIRECT`` I/O (keeping Host RAM ``<< 1 GiB``), OR
      - Pass ``ephemeral_scratch=True`` to explicitly opt in to discarding/zeroing
        ranges beyond ``preserve_bytes`` on eviction.
      - Evicting dirty data beyond ``preserve_bytes`` without one of these
        contracts raises :class:`VmmReloadContractError` instead of silently
        wiping data.
    """

    def __init__(
        self,
        total_bytes: int,
        device: torch.device,
        chunk_bytes: int = 256 * MIB,
        page_bytes: int = DEFAULT_PAGE_BYTES,
        preserve_bytes: int = 0,
        reload_fn: Optional[Callable[[VmmPool, int, int], None]] = None,
        backing_file_path: Optional[str | Path] = None,
        ephemeral_scratch: bool = False,
        max_shadow_ram_bytes: int = DEFAULT_MAX_SHADOW_RAM_BYTES,
        *,
        vmm_driver: Optional[Any] = None,
        vmm_backend: Optional[str] = None,
        on_mapped_change: Optional[Callable[[int], None]] = None,
        compression: bool = False,
        attr_107: Optional[int] = None,
        attr_117: Optional[int] = None,
        driver_model: str = COMPRESSION_DEFAULT_DRIVER_MODEL,
        num_gpus_p2p: bool = True,
        sm_copy_fn: Optional[Callable[[Any, Any, int], Any]] = None,
    ) -> None:
        if int(preserve_bytes) < 0:
            raise ValueError(f"preserve_bytes must be >= 0, got {preserve_bytes}")
        if int(max_shadow_ram_bytes) < 0:
            raise ValueError(f"max_shadow_ram_bytes must be >= 0, got {max_shadow_ram_bytes}")
        if int(preserve_bytes) > int(max_shadow_ram_bytes):
            raise ValueError(
                f"preserve_bytes ({int(preserve_bytes) / MIB:.1f} MiB) exceeds "
                f"max_shadow_ram_bytes ({int(max_shadow_ram_bytes) / MIB:.1f} MiB) Host RAM cap; "
                f"use backing_file_path (O_DIRECT) or reload_fn for multi-GiB lossless reload."
            )

        self._lock = threading.RLock()
        self._live_dlpack_exports: int = 0
        self._destroy_deferred: bool = False
        self.device = _resolve_explicit_device(device)
        self.device_index = self.device.index if self.device.index is not None else 0
        self._injected_driver = vmm_driver is not None
        self.is_cuda = (self.device.type == "cuda" and torch.cuda.is_available()) or self._injected_driver

        if self._injected_driver:
            self._drv: Optional[Any] = vmm_driver
            self.backend = getattr(vmm_driver, "backend", vmm_backend or "cuda")
            hw_gran = self._drv.granularity(self.device_index)
            self.page_bytes = max(hw_gran, ((page_bytes + hw_gran - 1) // hw_gran) * hw_gran)
        elif self.is_cuda:
            with torch.cuda.device(self.device_index):
                _ = torch.empty(1, device=self.device)
                self._drv = _create_vmm_driver(self.device, backend=vmm_backend)
                self.backend = self._drv.backend
                hw_gran = self._drv.granularity(self.device_index)
                self.page_bytes = max(hw_gran, ((page_bytes + hw_gran - 1) // hw_gran) * hw_gran)
        else:
            self._drv = None
            self.backend = "cpu"
            self.page_bytes = max(DEFAULT_PAGE_BYTES, page_bytes)

        self.total_bytes = ((int(total_bytes) + self.page_bytes - 1) // self.page_bytes) * self.page_bytes
        self.chunk_bytes = max(
            self.page_bytes,
            ((int(chunk_bytes) + self.page_bytes - 1) // self.page_bytes) * self.page_bytes,
        )
        self.preserve_bytes = min(int(preserve_bytes), self.total_bytes)
        self.max_shadow_ram_bytes = int(max_shadow_ram_bytes)
        self.reload_fn = reload_fn
        self.backing_file_path: Optional[Path] = Path(backing_file_path) if backing_file_path is not None else None
        self.ephemeral_scratch: bool = bool(ephemeral_scratch)
        self._on_mapped_change = on_mapped_change
        self.va_base: int = 0
        self._cpu_sim_buf: Optional[bytearray] = None
        self._chunks: list[VmmChunkRecord] = []
        self._unreleased_handles: list[int] = []
        self._freed: bool = False

        # Resolve compressionType ONCE (attr 107 + linux_tcc + P2P fail-closed)
        self.compression_requested: bool = bool(compression)
        self.compression_type, self.compression_reason = resolve_vmm_compression(
            bool(compression),
            attr_107=attr_107,
            attr_117=attr_117,
            driver_model=driver_model,
            num_gpus_p2p=num_gpus_p2p,
        )
        self.sm_copy_fn: Optional[Callable[[Any, Any, int], Any]] = sm_copy_fn
        self.compression_downgrades: list[tuple[int, str]] = []
        self.sm_copy_calls: int = 0
        self.sm_copy_bytes: int = 0
        self.memcpy_htod_calls: int = 0

        if self.is_cuda:
            assert self._drv is not None
            with self._cuda_device_context():
                self.va_base = self._drv.address_reserve(self.total_bytes, self.page_bytes)
        else:
            self._cpu_sim_buf = bytearray(self.total_bytes)
            self.va_base = 0x7F00_0000_0000

        off = 0
        idx = 0
        while off < self.total_bytes:
            sz = min(self.chunk_bytes, self.total_bytes - off)
            self._chunks.append(
                VmmChunkRecord(
                    chunk_idx=idx,
                    offset_bytes=off,
                    size_bytes=sz,
                    requested_compression_type=self.compression_type,
                )
            )
            off += sz
            idx += 1

        self.last_unmap_ms: float = 0.0
        self.last_remap_ms: float = 0.0
        self.unmap_count: int = 0
        self.remap_count: int = 0
        self._global_serial: int = 0
        self.last_lend_ms: float = 0.0
        self.last_reclaim_ms: float = 0.0
        self.lend_excluded_comp_generic: int = 0
        self._pageout_listeners: list[Callable[[int, int], Any]] = []

    @contextlib.contextmanager
    def _cuda_device_context(self) -> Iterator[None]:
        if self.is_cuda and not self._injected_driver and torch.cuda.is_available():
            with torch.cuda.device(self.device_index):
                yield
        else:
            yield

    def _on_dlpack_acquired(self) -> None:
        with self._lock:
            self._live_dlpack_exports += 1

    def _on_dlpack_released(self) -> None:
        with self._lock:
            if self._live_dlpack_exports > 0:
                self._live_dlpack_exports -= 1
            if self._live_dlpack_exports == 0 and self._destroy_deferred:
                self._destroy_deferred = False
                self._finalize_destroy_locked()

    @property
    def live_dlpack_exports(self) -> int:
        with self._lock:
            return self._live_dlpack_exports

    @property
    def mapped_bytes(self) -> int:
        with self._lock:
            return sum(c.size_bytes for c in self._chunks if c.mapped)

    @property
    def pinned_bytes(self) -> int:
        with self._lock:
            return sum(c.size_bytes for c in self._chunks if c.pin_count > 0)

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def _notify_mapped_change(self) -> None:
        if self._on_mapped_change is not None:
            try:
                self._on_mapped_change(self.mapped_bytes)
            except Exception:
                logger.debug("on_mapped_change callback raised", exc_info=True)

    def _overlapping_chunks(self, offset_bytes: int, length: int) -> list[VmmChunkRecord]:
        end = offset_bytes + length
        out: list[VmmChunkRecord] = []
        for c in self._chunks:
            c_end = c.offset_bytes + c.size_bytes
            if c_end > offset_bytes and c.offset_bytes < end:
                out.append(c)
        return out

    def _assert_range_mapped(self, offset_bytes: int, length: int) -> None:
        if self._freed:
            raise RuntimeError("VmmPool has been destroyed")
        if offset_bytes < 0 or length < 0 or offset_bytes + length > self.total_bytes:
            raise ValueError(
                f"VMM range [{offset_bytes}, {offset_bytes + length}) out of bounds ({self.total_bytes})"
            )
        for c in self._overlapping_chunks(offset_bytes, length):
            if not c.mapped:
                raise RuntimeError(
                    f"VMM range [{offset_bytes}, {offset_bytes + length}) overlaps unmapped chunk "
                    f"{c.chunk_idx} ([{c.offset_bytes}, {c.offset_bytes + c.size_bytes}))"
                )
            if not c.content_valid:
                raise RuntimeError(
                    f"VMM range [{offset_bytes}, {offset_bytes + length}) overlaps chunk "
                    f"{c.chunk_idx} with invalid contents (prior restore/rollback failed)"
                )

    def mark_range_dirty(self, offset_bytes: int, length: int) -> None:
        """Explicitly mark VMM chunks overlapping ``[offset_bytes, offset_bytes + length)`` dirty."""
        if offset_bytes < 0 or length < 0 or offset_bytes + length > self.total_bytes:
            raise ValueError(
                f"mark_range_dirty out of bounds: [{offset_bytes}, {offset_bytes + length}) > {self.total_bytes}"
            )
        for c in self._overlapping_chunks(offset_bytes, length):
            c.dirty = True

    def add_pageout_listener(self, listener: Callable[[int, int], Any]) -> None:
        with self._lock:
            if listener not in self._pageout_listeners:
                self._pageout_listeners.append(listener)

    def remove_pageout_listener(self, listener: Callable[[int, int], Any]) -> None:
        with self._lock:
            self._pageout_listeners = [fn for fn in self._pageout_listeners if fn is not listener]

    def _queue_pageout_notification(self, offset_bytes: int, size_bytes: int) -> None:
        """Queue a pageout range while holding ``self._lock`` for delivery AFTER lock release."""
        pending = getattr(self, "_pending_pageouts", None)
        if pending is None:
            pending = []
            self._pending_pageouts = pending
        pending.append((int(offset_bytes), int(size_bytes)))

    def _flush_pageout_listeners(self) -> None:
        """Deliver queued pageout notifications OUTSIDE ``self._lock`` to prevent lock-order inversions."""
        with self._lock:
            pending = getattr(self, "_pending_pageouts", None)
            if not pending:
                return
            events = list(pending)
            pending.clear()
            listeners = list(self._pageout_listeners)
        for offset_bytes, size_bytes in events:
            for fn in listeners:
                try:
                    fn(offset_bytes, size_bytes)
                except Exception:
                    logger.debug("VmmPool pageout listener raised", exc_info=True)

    def _notify_pageout_listeners(self, offset_bytes: int, size_bytes: int) -> None:
        listeners = list(self._pageout_listeners)
        for fn in listeners:
            try:
                fn(int(offset_bytes), int(size_bytes))
            except Exception:
                logger.debug("VmmPool pageout listener raised", exc_info=True)

    def range_residency_signature(self, offset_bytes: int, length: int) -> Optional[tuple[int, ...]]:
        """Return per-chunk serial generation tuple if every overlapping chunk is resident and valid."""
        with self._lock:
            if self._freed:
                return None
            if offset_bytes < 0 or length < 0 or offset_bytes + length > self.total_bytes:
                return None
            if length == 0:
                return ()
            sig: list[int] = []
            for c in self._overlapping_chunks(offset_bytes, length):
                if not c.mapped or not c.content_valid or c.serial <= 0:
                    return None
                sig.append(int(c.serial))
            return tuple(sig)

    def pin_range(
        self,
        offset_bytes: int,
        length: int,
        *,
        fault_if_unmapped: bool = True,
    ) -> Optional[tuple[int, ...]]:
        """Physically pin chunks overlapping ``[offset_bytes, offset_bytes + length)``.

        When ``fault_if_unmapped=True``, maps any unmapped chunks before incrementing
        ``pin_count``. Returns the resulting page-generation signature tuple, or ``None``
        if ``fault_if_unmapped=False`` and any overlapping chunk is unmapped/invalid.
        """
        with self._lock:
            if self._freed:
                raise RuntimeError("VmmPool has been destroyed")
            if offset_bytes < 0 or length < 0 or offset_bytes + length > self.total_bytes:
                raise ValueError(
                    f"pin_range [{offset_bytes}, {offset_bytes + length}) out of bounds ({self.total_bytes})"
                )
            if length == 0:
                return ()
            chunks = self._overlapping_chunks(offset_bytes, length)
            remapped = False
            if fault_if_unmapped:
                for c in chunks:
                    if not c.mapped or not c.content_valid:
                        self._map_single_chunk(c)
                        remapped = True
                if remapped:
                    self.remap_count += 1
                    self._notify_mapped_change()
            else:
                for c in chunks:
                    if not c.mapped or not c.content_valid or c.serial <= 0:
                        return None
            for c in chunks:
                c.pin_count += 1
            return tuple(int(c.serial) for c in chunks)

    def unpin_range(self, offset_bytes: int, length: int) -> None:
        """Release one physical pin reference from each chunk overlapping the range."""
        with self._lock:
            if offset_bytes < 0 or length <= 0 or offset_bytes + length > self.total_bytes:
                return
            for c in self._overlapping_chunks(offset_bytes, length):
                if c.pin_count > 0:
                    c.pin_count -= 1

    def _spill_chunk_to_backing(self, c: VmmChunkRecord) -> None:
        assert self.backing_file_path is not None
        # Stream chunk in bounded <= 16 MiB slices so Host RAM stays << 1 GiB
        rel = 0
        while rel < c.size_bytes:
            blk = min(_DIRECT_SPILL_CHUNK_BYTES, c.size_bytes - rel)
            abs_off = c.offset_bytes + rel
            if self.is_cuda:
                assert self._drv is not None
                buf = ctypes.create_string_buffer(blk)
                rc_cp = self._drv.memcpy_dtoh(
                    ctypes.cast(buf, ctypes.c_void_p),
                    self.va_base + abs_off,
                    blk,
                )
                if rc_cp != 0:
                    raise RuntimeError(f"{self.backend} memcpy_dtoh backing spill failed rc={rc_cp}")
                chunk_bytes = buf.raw
            else:
                assert self._cpu_sim_buf is not None
                chunk_bytes = bytes(self._cpu_sim_buf[abs_off : abs_off + blk])
            _write_file_direct_or_buffered(self.backing_file_path, abs_off, chunk_bytes)
            rel += blk
        c.spilled_to_backing = True

    def _restore_chunk_from_backing(self, c: VmmChunkRecord) -> None:
        assert self.backing_file_path is not None
        rel = 0
        while rel < c.size_bytes:
            blk = min(_DIRECT_SPILL_CHUNK_BYTES, c.size_bytes - rel)
            abs_off = c.offset_bytes + rel
            data, _ = _read_file_direct_or_buffered(self.backing_file_path, abs_off, blk)
            # COMP_GENERIC chunks restore via H2D staging + SM copy kernel
            self._h2d_upload(c, abs_off, data)
            rel += blk

    # ---- Compression-aware physical allocation & host->device upload ----

    def _chunk_needs_host_upload(self, c: VmmChunkRecord) -> bool:
        if c.spilled_to_backing and self.backing_file_path is not None:
            return True
        if c.shadow_cpu is not None:
            return True
        if (
            self.reload_fn is not None
            and not c.spilled_to_backing
            and (c.offset_bytes + c.size_bytes) > self.preserve_bytes
        ):
            return True
        return False

    def _record_compression_downgrade(self, c: VmmChunkRecord, reason: str) -> None:
        if c.compression_downgrade_reason != reason:
            self.compression_downgrades.append((c.chunk_idx, reason))
            logger.warning(
                "VMM chunk %d compression downgraded to COMP_NONE (reason=%s)", c.chunk_idx, reason
            )
        c.compression_downgrade_reason = reason

    def _resolve_chunk_compression_for_map(self, c: VmmChunkRecord) -> int:
        want = int(c.requested_compression_type)
        if (
            want == CU_MEM_ALLOCATION_COMP_GENERIC
            and self.sm_copy_fn is None
            and (not self.ephemeral_scratch or self._chunk_needs_host_upload(c))
        ):
            # Plain memcpy_htod into a compressed VA bypasses L2-ROP DCC: without an SM
            # copy kernel (unless explicitly ephemeral_scratch with no host upload), cleanly
            # allocate/re-create this chunk uncompressed instead.
            c.requested_compression_type = CU_MEM_ALLOCATION_COMP_NONE
            self._record_compression_downgrade(c, COMPRESSION_REASON_RESTORE_FALLBACK_NO_SM_COPY)
            want = CU_MEM_ALLOCATION_COMP_NONE
        return want

    def _alloc_physical(self, c: VmmChunkRecord, want: int) -> int:
        """``mem_create`` with ``want`` compressionType and verify the driver grant."""
        assert self._drv is not None
        if want == CU_MEM_ALLOCATION_COMP_GENERIC:
            h = self._drv.mem_create(c.size_bytes, self.device_index, compression_type=want)
            granted: int = want
            verified = False
            getter = getattr(self._drv, "get_allocation_compression", None)
            if getter is not None:
                try:
                    g = getter(h)
                except Exception:
                    g = None
                if g is not None:
                    verified = True
                    granted = (
                        CU_MEM_ALLOCATION_COMP_GENERIC
                        if int(g) == CU_MEM_ALLOCATION_COMP_GENERIC
                        else CU_MEM_ALLOCATION_COMP_NONE
                    )
            if granted != want:
                self._record_compression_downgrade(c, COMPRESSION_REASON_DRIVER_GRANT_DOWNGRADE)
            # Unverifiable grants stay COMP_GENERIC: SM-copy restore is correct either way.
            c.compression_type = granted
            c.compression_verified = verified
        else:
            # Legacy duck-typed drivers may not accept compression_type -> omit the kwarg.
            h = self._drv.mem_create(c.size_bytes, self.device_index)
            c.compression_type = CU_MEM_ALLOCATION_COMP_NONE
            c.compression_verified = True
        return int(h)

    def _release_handle_or_track(self, h: int, ctx: str) -> int:
        assert self._drv is not None
        if not h:
            return 0
        try:
            rc = self._drv.mem_release(h)
        except Exception:
            self._unreleased_handles.append(int(h))
            logger.warning("%s mem_release(%s) raised; queued handle %d for destroy retry", self.backend, ctx, h, exc_info=True)
            raise
        if rc != 0:
            self._unreleased_handles.append(int(h))
            logger.warning(
                "%s mem_release(%s) failed rc=%s; queued handle %d for destroy retry",
                self.backend,
                ctx,
                rc,
                h,
            )
        return int(rc)

    def _map_handle(self, c: VmmChunkRecord, h: int) -> None:
        assert self._drv is not None
        va_addr = self.va_base + c.offset_bytes
        rc = self._drv.mem_map(va_addr, c.size_bytes, h)
        if rc != 0:
            self._release_handle_or_track(h, f"chunk={c.chunk_idx} map_rollback")
            raise RuntimeError(f"{self.backend} mem_map(chunk={c.chunk_idx}) failed rc={rc}")
        rc = self._drv.mem_set_access(va_addr, c.size_bytes, self.device_index)
        if rc != 0:
            self._drv.mem_unmap(va_addr, c.size_bytes)
            self._release_handle_or_track(h, f"chunk={c.chunk_idx} access_rollback")
            raise RuntimeError(f"{self.backend} mem_set_access(chunk={c.chunk_idx}) failed rc={rc}")
        c.handle = int(h)

    def _h2d_upload(self, c: VmmChunkRecord, abs_off: int, data: bytes) -> None:
        """Upload host ``data`` into chunk ``c`` at absolute pool offset ``abs_off``.

        COMP_GENERIC chunks are written through ``sm_copy_fn(dst, staging_src, nbytes)``
        (H2D staging + SM ``st.global.v4`` copy kernel) so L2-ROP DCC compression is
        preserved; COMP_NONE chunks use plain ``memcpy_htod``. On the CPU simulation
        path ``dst`` is a writable ``memoryview`` slice of the CPU sim buffer and
        ``staging_src`` the host bytes; on the driver path ``dst`` is the device VA
        (int) and ``staging_src`` a ``ctypes.c_void_p`` host staging pointer.
        """
        n = len(data)
        if n == 0:
            return
        if abs_off < c.offset_bytes or abs_off + n > c.offset_bytes + c.size_bytes:
            raise ValueError(f"_h2d_upload range [{abs_off}, {abs_off + n}) outside chunk {c.chunk_idx}")
        use_sm = c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC
        if use_sm and self.sm_copy_fn is None:
            raise RuntimeError(
                f"Refusing plain memcpy_htod into COMP_GENERIC chunk {c.chunk_idx} (bypasses L2-ROP DCC) "
                f"without sm_copy_fn"
            )
        if self.is_cuda:
            assert self._drv is not None
            buf = ctypes.create_string_buffer(bytes(data), n)
            src = ctypes.cast(buf, ctypes.c_void_p)
            if use_sm:
                assert self.sm_copy_fn is not None
                rc = self.sm_copy_fn(self.va_base + abs_off, src, n)
                rc = 0 if rc is None else int(rc)
                if rc != 0:
                    raise RuntimeError(f"{self.backend} sm_copy_fn restore failed rc={rc}")
                self.sm_copy_calls += 1
                self.sm_copy_bytes += n
            else:
                rc = self._drv.memcpy_htod(self.va_base + abs_off, src, n)
                self.memcpy_htod_calls += 1
                if rc != 0:
                    raise RuntimeError(f"{self.backend} memcpy_htod restore failed rc={rc}")
        else:
            assert self._cpu_sim_buf is not None
            if use_sm:
                assert self.sm_copy_fn is not None
                dst = memoryview(self._cpu_sim_buf)[abs_off : abs_off + n]
                try:
                    rc = self.sm_copy_fn(dst, data, n)
                finally:
                    dst.release()
                rc = 0 if rc is None else int(rc)
                if rc != 0:
                    raise RuntimeError(f"cpu-sim sm_copy_fn restore failed rc={rc}")
                self.sm_copy_calls += 1
                self.sm_copy_bytes += n
            else:
                self._cpu_sim_buf[abs_off : abs_off + n] = data
                self.memcpy_htod_calls += 1

    def _read_chunk_raw(self, c: VmmChunkRecord) -> bytes:
        parts: list[bytes] = []
        rel = 0
        while rel < c.size_bytes:
            blk = min(_DIRECT_SPILL_CHUNK_BYTES, c.size_bytes - rel)
            abs_off = c.offset_bytes + rel
            if self.is_cuda:
                assert self._drv is not None
                buf = ctypes.create_string_buffer(blk)
                rc = self._drv.memcpy_dtoh(ctypes.cast(buf, ctypes.c_void_p), self.va_base + abs_off, blk)
                if rc != 0:
                    raise RuntimeError(f"{self.backend} memcpy_dtoh failed rc={rc}")
                parts.append(buf.raw)
            else:
                assert self._cpu_sim_buf is not None
                parts.append(bytes(self._cpu_sim_buf[abs_off : abs_off + blk]))
            rel += blk
        return b"".join(parts)

    def _recreate_chunk_uncompressed(self, c: VmmChunkRecord, reason: str) -> None:
        """Atomically re-create a mapped COMP_GENERIC chunk as COMP_NONE at the SAME VA."""
        if c.compression_type != CU_MEM_ALLOCATION_COMP_GENERIC or not c.mapped:
            return
        if c.pin_count > 0:
            raise RuntimeError(
                f"Refusing to recreate pinned COMP_GENERIC chunk {c.chunk_idx} uncompressed"
            )
        preserved = self._read_chunk_raw(c) if c.dirty else None
        if self.is_cuda:
            assert self._drv is not None
            va_addr = self.va_base + c.offset_bytes
            with self._cuda_device_context():
                # Allocate replacement handle BEFORE unmapping old handle so OOM leaves chunk intact.
                old_handle = c.handle
                old_comp = c.compression_type
                old_verified = c.compression_verified
                new_handle = self._alloc_physical(c, CU_MEM_ALLOCATION_COMP_NONE)
                new_handle_owned = True
                unmapped_old = False
                try:
                    self._drv.synchronize(self.device)
                    # Stash preserved dirty data before unmapping so any subsequent failure
                    # never loses dirty contents.
                    if preserved is not None:
                        c.shadow_cpu = preserved
                    rc1 = self._drv.mem_unmap(va_addr, c.size_bytes)
                    if rc1 != 0:
                        raise RuntimeError(
                            f"{self.backend} mem_unmap(chunk={c.chunk_idx}) failed rc={rc1}"
                        )
                    unmapped_old = True
                    c.mapped = False
                    c.handle = 0
                    self._release_handle_or_track(old_handle, f"old chunk={c.chunk_idx} recreate")
                    # _map_handle takes ownership of new_handle (and releases it on map/access error).
                    new_handle_owned = False
                    self._map_handle(c, new_handle)
                    c.mapped = True
                    c.requested_compression_type = CU_MEM_ALLOCATION_COMP_NONE
                    self._record_compression_downgrade(c, reason)
                    self._global_serial += 1
                    c.serial = self._global_serial
                    if preserved is not None:
                        self._h2d_upload(c, c.offset_bytes, preserved)
                        c.shadow_cpu = None
                except BaseException:
                    if not unmapped_old:
                        c.compression_type = old_comp
                        c.compression_verified = old_verified
                        if preserved is not None:
                            c.shadow_cpu = None
                    if new_handle_owned:
                        try:
                            self._release_handle_or_track(new_handle, f"new chunk={c.chunk_idx} rollback")
                        except Exception:
                            pass
                    raise
        else:
            # CPU sim: physical bytes stay in the sim buffer; mirror the bookkeeping only.
            c.requested_compression_type = CU_MEM_ALLOCATION_COMP_NONE
            self._record_compression_downgrade(c, reason)
            c.compression_type = CU_MEM_ALLOCATION_COMP_NONE
            c.compression_verified = True
            self._global_serial += 1
            c.serial = self._global_serial

    def _restore_chunk_contents(self, c: VmmChunkRecord) -> None:
        if c.spilled_to_backing and self.backing_file_path is not None:
            self._restore_chunk_from_backing(c)
        elif c.shadow_cpu is not None:
            self._h2d_upload(c, c.offset_bytes, c.shadow_cpu)
        if (
            self.reload_fn is not None
            and not c.spilled_to_backing
            and (c.offset_bytes + c.size_bytes) > self.preserve_bytes
        ):
            reload_off = max(c.offset_bytes, self.preserve_bytes)
            reload_sz = (c.offset_bytes + c.size_bytes) - reload_off
            if reload_sz > 0:
                self.reload_fn(self, reload_off, reload_sz)

    def _cleanup_invalid_chunk_locked(self, c: VmmChunkRecord) -> None:
        """Unmap and release a chunk left mapped with invalid contents after a failed rollback."""
        with self._cuda_device_context():
            if c.mapped:
                if self.is_cuda and self._drv is not None:
                    va_addr = self.va_base + c.offset_bytes
                    rc_unmap = self._drv.mem_unmap(va_addr, c.size_bytes)
                    if rc_unmap != 0:
                        raise RuntimeError(
                            f"Cannot recover invalid chunk {c.chunk_idx}: cleanup mem_unmap failed rc={rc_unmap}"
                        )
                c.mapped = False
            if c.handle:
                h = c.handle
                c.handle = 0
                if self.is_cuda and self._drv is not None:
                    self._release_handle_or_track(h, f"invalid_chunk_cleanup={c.chunk_idx}")
        c.content_valid = True

    def _map_single_chunk(self, c: VmmChunkRecord) -> None:
        if c.mapped and c.content_valid:
            return
        if c.mapped and not c.content_valid:
            self._cleanup_invalid_chunk_locked(c)
        want = self._resolve_chunk_compression_for_map(c)
        prev_lent = c.lent
        prev_serial = c.serial
        with self._cuda_device_context():
            if self.is_cuda:
                assert self._drv is not None
                h = self._alloc_physical(c, want)
                self._map_handle(c, h)
            else:
                # CPU simulation mirrors the compression bookkeeping (grant == request).
                c.handle = c.chunk_idx + 1
                c.compression_type = want
                c.compression_verified = True
            c.mapped = True
            c.content_valid = True
            c.lent = False
            self._global_serial += 1
            c.serial = self._global_serial
            restored = False
            try:
                self._restore_chunk_contents(c)
                restored = True
                # Clear duplicate host shadow copy ONLY after the entire restore succeeds
                # (including reload_fn), so any rollback preserves c.shadow_cpu intact.
                c.shadow_cpu = None
            finally:
                if not restored:
                    # Atomic rollback (covers Exception AND KeyboardInterrupt):
                    # never leave an uninitialized chunk marked content_valid.
                    c.lent = prev_lent
                    unmap_ok = True
                    if self.is_cuda and self._drv is not None:
                        va_addr = self.va_base + c.offset_bytes
                        try:
                            rc_unmap = self._drv.mem_unmap(va_addr, c.size_bytes)
                            if rc_unmap != 0:
                                unmap_ok = False
                                logger.warning(
                                    "Rollback mem_unmap failed for chunk %d rc=%s; marking content_valid=False for cleanup/destroy()",
                                    c.chunk_idx,
                                    rc_unmap,
                                )
                        except Exception:
                            unmap_ok = False
                            logger.warning(
                                "Rollback mem_unmap raised for chunk %d; marking content_valid=False for cleanup/destroy()",
                                c.chunk_idx,
                                exc_info=True,
                            )
                        if unmap_ok:
                            c.mapped = False
                            c.content_valid = True
                            c.serial = prev_serial
                            if c.handle:
                                h = c.handle
                                c.handle = 0
                                try:
                                    self._release_handle_or_track(h, f"rollback_chunk={c.chunk_idx}")
                                except Exception:
                                    pass
                        else:
                            # Physical mapping remains for destroy()/future cleanup, but contents
                            # are invalid and serial is zeroed so stale signatures never match.
                            c.content_valid = False
                            c.serial = 0
                    else:
                        c.mapped = False
                        c.content_valid = True
                        c.serial = prev_serial
                        c.handle = 0

    def map_range(self, offset_bytes: int, length: int) -> int:
        """Map all unmapped or invalid chunks overlapping ``[offset_bytes, offset_bytes + length)``."""
        with self._lock:
            if self._freed:
                raise RuntimeError("VmmPool has been destroyed")
            if offset_bytes < 0 or length < 0 or offset_bytes + length > self.total_bytes:
                raise ValueError(
                    f"map_range [{offset_bytes}, {offset_bytes + length}) out of bounds ({self.total_bytes})"
                )
            t0 = time.perf_counter()
            newly_mapped = 0
            remapped_any = False
            try:
                for c in self._overlapping_chunks(offset_bytes, length):
                    if not c.mapped or not c.content_valid:
                        was_mapped = c.mapped
                        self._map_single_chunk(c)
                        remapped_any = True
                        if not was_mapped:
                            newly_mapped += c.size_bytes
            finally:
                self.last_remap_ms = (time.perf_counter() - t0) * 1000.0
                if remapped_any:
                    self.remap_count += 1
                    self._notify_mapped_change()
            return newly_mapped

    def map_bytes(self, target_bytes: Optional[int] = None) -> int:
        """Map physical backing up to ``target_bytes`` onto the immutable VA range."""
        with self._lock:
            if self._freed:
                raise RuntimeError("VmmPool has been destroyed")
            want = self.total_bytes if target_bytes is None else min(self.total_bytes, int(target_bytes))
            t0 = time.perf_counter()
            newly_mapped = 0
            remapped_any = False
            current = self.mapped_bytes
            try:
                for c in self._chunks:
                    if not c.content_valid and c.mapped:
                        self._map_single_chunk(c)
                        remapped_any = True
                        continue
                    if current >= want:
                        break
                    if c.mapped:
                        continue
                    self._map_single_chunk(c)
                    current += c.size_bytes
                    newly_mapped += c.size_bytes
                    remapped_any = True
            finally:
                self.last_remap_ms = (time.perf_counter() - t0) * 1000.0
                if remapped_any:
                    self.remap_count += 1
                    self._notify_mapped_change()
            return newly_mapped

    def _is_chunk_unreloadable_dirty(self, c: VmmChunkRecord) -> bool:
        exceeds_preserve = (c.offset_bytes + c.size_bytes) > self.preserve_bytes
        return (
            exceeds_preserve
            and c.dirty
            and self.backing_file_path is None
            and self.reload_fn is None
            and not self.ephemeral_scratch
        )

    def unmap_bytes(
        self,
        bytes_to_free: int,
        save_shadow: bool = True,
        *,
        respect_pins: bool = False,
        skip_unreloadable: bool = False,
        pageout_callback: Optional[Callable[[int, int], bool]] = None,
    ) -> int:
        """Unmap physical backing from tail chunks while keeping ``va_base`` reserved."""
        with self._lock:
            if self._freed or bytes_to_free <= 0:
                return 0

            # Pre-flight contract check BEFORE unmapping any chunk so we never leave
            # a partially-evicted pool or silently wipe dirty data beyond preserve_bytes.
            planned: list[VmmChunkRecord] = []
            planned_bytes = 0
            for c in reversed(self._chunks):
                if planned_bytes >= bytes_to_free:
                    break
                if not c.mapped:
                    continue
                if respect_pins and c.pin_count > 0:
                    continue
                if skip_unreloadable and save_shadow and self._is_chunk_unreloadable_dirty(c):
                    continue
                planned.append(c)
                planned_bytes += c.size_bytes

            if save_shadow and not skip_unreloadable:
                self._preflight_reload_contract(planned)

            t0 = time.perf_counter()
            freed = 0
            try:
                if self.is_cuda and planned:
                    assert self._drv is not None
                    with self._cuda_device_context():
                        self._drv.synchronize(self.device)
                for c in planned:
                    if pageout_callback is not None:
                        try:
                            ok = pageout_callback(c.offset_bytes, c.size_bytes)
                        except Exception:
                            logger.exception("VBAR pageout callback failed")
                            ok = False
                        if ok is False:
                            continue
                    self._evict_chunk(c, save_shadow)
                    freed += c.size_bytes
            finally:
                self.last_unmap_ms = (time.perf_counter() - t0) * 1000.0
                if freed > 0:
                    self.unmap_count += 1
                    self._notify_mapped_change()
        self._flush_pageout_listeners()
        return freed

    def _preflight_reload_contract(self, planned: list[VmmChunkRecord]) -> None:
        for c in planned:
            exceeds_preserve = (c.offset_bytes + c.size_bytes) > self.preserve_bytes
            if (
                exceeds_preserve
                and c.dirty
                and self.backing_file_path is None
                and self.reload_fn is None
                and not self.ephemeral_scratch
            ):
                raise VmmReloadContractError(
                    f"Refusing to silently wipe dirty VMM chunk {c.chunk_idx} "
                    f"[{c.offset_bytes}, {c.offset_bytes + c.size_bytes}) beyond "
                    f"preserve_bytes={self.preserve_bytes}. Provide a reload_fn, "
                    f"an O_DIRECT backing_file_path, or explicitly opt in with "
                    f"ephemeral_scratch=True."
                )

    def _evict_chunk(self, c: VmmChunkRecord, save_shadow: bool) -> None:
        """Save (shadow / O_DIRECT spill) and release physical backing of one chunk."""
        effective_save = save_shadow and c.content_valid
        exceeds_preserve = (c.offset_bytes + c.size_bytes) > self.preserve_bytes
        if self.is_cuda:
            assert self._drv is not None
            va_addr = self.va_base + c.offset_bytes
            with self._cuda_device_context():
                if effective_save and exceeds_preserve and c.dirty and self.backing_file_path is not None:
                    self._spill_chunk_to_backing(c)
                elif effective_save and self.preserve_bytes > c.offset_bytes:
                    save_len = min(c.size_bytes, self.preserve_bytes - c.offset_bytes)
                    buf = ctypes.create_string_buffer(save_len)
                    rc_cp = self._drv.memcpy_dtoh(
                        ctypes.cast(buf, ctypes.c_void_p),
                        va_addr,
                        save_len,
                    )
                    if rc_cp != 0:
                        raise RuntimeError(f"{self.backend} memcpy_dtoh shadow save failed rc={rc_cp}")
                    c.shadow_cpu = buf.raw
                rc1 = self._drv.mem_unmap(va_addr, c.size_bytes)
                if rc1 != 0:
                    raise RuntimeError(f"{self.backend} mem_unmap(chunk={c.chunk_idx}) failed rc={rc1}")
                # Mark unmapped immediately after mem_unmap succeeds so a subsequent
                # mem_release failure never leaves c.mapped=True.
                old_handle = c.handle
                c.mapped = False
                c.content_valid = True
                c.handle = 0
                rc2 = self._release_handle_or_track(old_handle, f"chunk={c.chunk_idx} evict")
                if rc2 != 0:
                    raise RuntimeError(f"{self.backend} mem_release(chunk={c.chunk_idx}) failed rc={rc2}")
        else:
            if effective_save and exceeds_preserve and c.dirty and self.backing_file_path is not None:
                self._spill_chunk_to_backing(c)
            elif effective_save and self.preserve_bytes > c.offset_bytes and self._cpu_sim_buf is not None:
                save_len = min(c.size_bytes, self.preserve_bytes - c.offset_bytes)
                c.shadow_cpu = bytes(self._cpu_sim_buf[c.offset_bytes : c.offset_bytes + save_len])
            # Mirror real CUDA physical release on CPU simulation buffer by zeroing unmapped pages
            if self._cpu_sim_buf is not None:
                self._cpu_sim_buf[c.offset_bytes : c.offset_bytes + c.size_bytes] = bytes(c.size_bytes)
            c.handle = 0
            c.mapped = False
            c.content_valid = True
        self._queue_pageout_notification(c.offset_bytes, c.size_bytes)

    # ---- Slab-arena cooperative VRAM lend / reclaim ----

    @property
    def lent_bytes(self) -> int:
        with self._lock:
            return sum(c.size_bytes for c in self._chunks if c.lent and not c.mapped)

    def lendable_chunks(self) -> list[VmmChunkRecord]:
        """Mapped, unpinned chunks eligible for lossless cooperative lending (tail-first).

        Excludes:
          - ``COMP_GENERIC`` chunks unless an ``sm_copy_fn`` is available to
            restore them through the SM copy kernel on reclaim.
          - Dirty chunks beyond ``preserve_bytes`` that lack both ``reload_fn``
            and ``backing_file_path`` (cannot be restored losslessly on reclaim).
        """
        with self._lock:
            out: list[VmmChunkRecord] = []
            for c in reversed(self._chunks):
                if not c.mapped or not c.content_valid or c.pin_count > 0 or c.lent:
                    continue
                if c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC and self.sm_copy_fn is None:
                    continue
                exceeds_preserve = (c.offset_bytes + c.size_bytes) > self.preserve_bytes
                if (
                    c.dirty
                    and exceeds_preserve
                    and self.reload_fn is None
                    and self.backing_file_path is None
                ):
                    continue
                out.append(c)
            return out

    def lend_bytes(
        self,
        nbytes: int,
        *,
        pageout_callback: Optional[Callable[[int, int], bool]] = None,
    ) -> int:
        """Lend up to ``nbytes`` of physical VRAM (lossless evict; VA stays reserved)."""
        with self._lock:
            if self._freed or int(nbytes) <= 0:
                return 0
            planned: list[VmmChunkRecord] = []
            planned_bytes = 0
            self.lend_excluded_comp_generic = sum(
                1
                for c in self._chunks
                if c.mapped
                and c.pin_count == 0
                and c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC
                and self.sm_copy_fn is None
            )
            for c in self.lendable_chunks():
                if planned_bytes >= int(nbytes):
                    break
                planned.append(c)
                planned_bytes += c.size_bytes
            self._preflight_reload_contract(planned)

            t0 = time.perf_counter()
            lent = 0
            try:
                if self.is_cuda and planned:
                    assert self._drv is not None
                    with self._cuda_device_context():
                        self._drv.synchronize(self.device)
                for c in planned:
                    if pageout_callback is not None:
                        try:
                            ok = pageout_callback(c.offset_bytes, c.size_bytes)
                        except Exception:
                            logger.exception("VBAR pageout callback failed")
                            ok = False
                        if ok is False:
                            continue
                    self._evict_chunk(c, save_shadow=True)
                    c.lent = True
                    lent += c.size_bytes
            finally:
                self.last_lend_ms = (time.perf_counter() - t0) * 1000.0
                if lent > 0:
                    self.unmap_count += 1
                    self._notify_mapped_change()
        self._flush_pageout_listeners()
        return lent

    def reclaim_lent(self, *, max_bytes: Optional[int] = None) -> int:
        """Remap lent chunks onto their original VA and restore contents losslessly."""
        with self._lock:
            if self._freed:
                return 0
            limit = None if max_bytes is None else max(0, int(max_bytes))
            t0 = time.perf_counter()
            reclaimed = 0
            try:
                for c in self._chunks:
                    if not c.lent:
                        continue
                    if c.mapped:
                        c.lent = False
                        continue
                    if limit is not None and (reclaimed + c.size_bytes) > limit:
                        break
                    self._map_single_chunk(c)
                    reclaimed += c.size_bytes
            finally:
                self.last_reclaim_ms = (time.perf_counter() - t0) * 1000.0
                if reclaimed > 0:
                    self.remap_count += 1
                    self._notify_mapped_change()
            return reclaimed

    def write_bytes(self, offset_bytes: int, data: bytes) -> None:
        with self._lock:
            self._assert_range_mapped(offset_bytes, len(data))
            n = len(data)
            mv = memoryview(data)
            try:
                with self._cuda_device_context():
                    for c in self._overlapping_chunks(offset_bytes, n):
                        lo = max(offset_bytes, c.offset_bytes)
                        hi = min(offset_bytes + n, c.offset_bytes + c.size_bytes)
                        if hi <= lo:
                            continue
                        if c.compression_type == CU_MEM_ALLOCATION_COMP_GENERIC and self.sm_copy_fn is None:
                            self._recreate_chunk_uncompressed(c, COMPRESSION_REASON_WRITE_FALLBACK_NO_SM_COPY)
                        # Mark chunk dirty BEFORE issuing upload so a partial failure on a later
                        # chunk never leaves already-uploaded bytes misclassified as clean.
                        c.dirty = True
                        self._h2d_upload(c, lo, bytes(mv[lo - offset_bytes : hi - offset_bytes]))
            finally:
                mv.release()

    def read_bytes(self, offset_bytes: int, length: int) -> bytes:
        with self._lock:
            self._assert_range_mapped(offset_bytes, length)
            end = offset_bytes + length
            if self.is_cuda:
                assert self._drv is not None
                buf = ctypes.create_string_buffer(length)
                with self._cuda_device_context():
                    rc = self._drv.memcpy_dtoh(
                        ctypes.cast(buf, ctypes.c_void_p),
                        self.va_base + offset_bytes,
                        length,
                    )
                if rc != 0:
                    raise RuntimeError(f"{self.backend} memcpy_dtoh failed rc={rc}")
                return buf.raw
            assert self._cpu_sim_buf is not None
            return bytes(self._cpu_sim_buf[offset_bytes:end])

    def as_tensor(
        self,
        offset_bytes: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        writable: bool = True,
    ) -> torch.Tensor:
        """Create a zero-copy PyTorch tensor backed directly by this VMM pool's VA range."""
        with self._lock:
            if self._freed:
                raise RuntimeError("VmmPool has been destroyed")
            numel = 1
            for dim in shape:
                numel *= int(dim)
            nbytes = numel * torch.empty((), dtype=dtype).element_size()
            if offset_bytes < 0 or offset_bytes + nbytes > self.total_bytes:
                raise ValueError(
                    f"as_tensor slice [{offset_bytes}, {offset_bytes + nbytes}) out of bounds ({self.total_bytes})"
                )
            for c in self._overlapping_chunks(offset_bytes, nbytes):
                if not c.content_valid:
                    raise RuntimeError(
                        f"as_tensor range [{offset_bytes}, {offset_bytes + nbytes}) overlaps chunk "
                        f"{c.chunk_idx} ([{c.offset_bytes}, {c.offset_bytes + c.size_bytes})) with invalid content"
                    )
            if writable:
                self.mark_range_dirty(offset_bytes, nbytes)

            if self.is_cuda and not self._injected_driver:
                device_type = 10 if self.backend == "rocm" else 2  # kDLROCM vs kDLCUDA
                view = _VmmDlpackView(
                    pool=self,
                    data_ptr=self.va_base + offset_bytes,
                    shape=shape,
                    dtype=dtype,
                    device_type=device_type,
                    device_id=self.device_index,
                )
                try:
                    return torch.from_dlpack(view)
                except BaseException:
                    # Explicitly release holder if consumer raised before renaming the capsule
                    # (so the original exception propagates cleanly without relying on capsule_dealloc).
                    if view._last_addr is not None:
                        _release_dlpack_key(view._last_addr)
                        view._last_addr = None
                    raise

            if self._cpu_sim_buf is None:
                raw = self.read_bytes(offset_bytes, nbytes)
                return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
            mv = memoryview(self._cpu_sim_buf)[offset_bytes : offset_bytes + nbytes]
            return torch.frombuffer(mv, dtype=dtype).reshape(shape)

    def _finalize_address_free_locked(self) -> None:
        if self.is_cuda and self._drv is not None and self.va_base != 0:
            try:
                with self._cuda_device_context():
                    rc = self._drv.address_free(self.va_base, self.total_bytes)
                if rc != 0:
                    logger.warning("%s address_free failed rc=%s", self.backend, rc)
            except Exception:
                logger.warning("%s address_free raised", self.backend, exc_info=True)
        self.va_base = 0
        self._cpu_sim_buf = None

    def _finalize_destroy_locked(self) -> None:
        """Unmap/release all physical chunks and release the reserved VA range."""
        try:
            if self.is_cuda and self._drv is not None:
                with self._cuda_device_context():
                    try:
                        self._drv.synchronize(self.device)
                    except Exception:
                        logger.warning("%s synchronize failed during destroy", self.backend, exc_info=True)
                    for c in reversed(self._chunks):
                        if not c.mapped and c.handle == 0:
                            continue
                        va_addr = self.va_base + c.offset_bytes
                        if c.mapped:
                            try:
                                rc1 = self._drv.mem_unmap(va_addr, c.size_bytes)
                                if rc1 != 0:
                                    logger.warning(
                                        "%s destroy mem_unmap(chunk=%d) failed rc=%s",
                                        self.backend,
                                        c.chunk_idx,
                                        rc1,
                                    )
                            except Exception:
                                logger.warning(
                                    "%s destroy mem_unmap(chunk=%d) raised",
                                    self.backend,
                                    c.chunk_idx,
                                    exc_info=True,
                                )
                            c.mapped = False
                        if c.handle:
                            h = c.handle
                            c.handle = 0
                            try:
                                rc2 = self._drv.mem_release(h)
                                if rc2 != 0:
                                    logger.warning(
                                        "%s destroy mem_release(chunk=%d) failed rc=%s",
                                        self.backend,
                                        c.chunk_idx,
                                        rc2,
                                    )
                            except Exception:
                                logger.warning(
                                    "%s destroy mem_release(chunk=%d) raised",
                                    self.backend,
                                    c.chunk_idx,
                                    exc_info=True,
                                )
                    if self._unreleased_handles:
                        still_unreleased: list[int] = []
                        for h in self._unreleased_handles:
                            try:
                                rc_retry = self._drv.mem_release(h)
                                if rc_retry != 0:
                                    still_unreleased.append(h)
                                    logger.warning(
                                        "%s destroy retry mem_release(handle=%d) failed rc=%s",
                                        self.backend,
                                        h,
                                        rc_retry,
                                    )
                            except Exception:
                                still_unreleased.append(h)
                                logger.warning(
                                    "%s destroy retry mem_release(handle=%d) raised",
                                    self.backend,
                                    h,
                                    exc_info=True,
                                )
                        self._unreleased_handles = still_unreleased
            else:
                for c in self._chunks:
                    c.mapped = False
                    c.handle = 0
                self._unreleased_handles.clear()
        finally:
            self._finalize_address_free_locked()

    def destroy(self) -> None:
        """Best-effort unmap/release all physical chunks and release the reserved VA range.

        If live DLPack exports still reference this pool's VA range, defers
        ``mem_unmap``, ``mem_release``, AND ``address_free`` together until the
        last exported tensor is released.
        """
        with self._lock:
            if self._freed:
                return
            self._freed = True
            self._on_mapped_change = None
            if self._live_dlpack_exports > 0:
                self._destroy_deferred = True
                logger.warning(
                    "VmmPool.destroy() deferred unmap/release/address_free while %d live DLPack export(s) exist",
                    self._live_dlpack_exports,
                )
                return
            self._finalize_destroy_locked()

    def __del__(self) -> None:
        try:
            self.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Official comfy-aimdo ModelVBAR ABI Adapter + Global Priority List
# ---------------------------------------------------------------------------

_VBAR_REGISTRY_LOCK = threading.RLock()
_VBAR_REGISTRY: list[weakref.ref[SlabModelVBAR]] = []  # index 0 = highest priority, -1 = lowest priority
_SLAB_ARENA_REGISTRY: list[weakref.ref[SlabModelVBAR]] = []  # lendable slab arenas
_VBAR_PRESSURE_RELEASE_HOOKS: list[tuple[Callable[..., int], str]] = []


def _vbars_hook_dispatch_mode(hook: Callable[..., Any]) -> str:
    """Inspect ``hook`` once at registration time to determine its calling convention.

    Uses ``inspect.signature(hook).bind(...)`` in order:
      - ``sig.bind(0, device=None)`` -> ``"kw_device"``
      - ``sig.bind(0, None)`` -> ``"pos_device"``
      - ``sig.bind(0)`` -> ``"one_arg"``
      - Otherwise raises ``TypeError``.
    """
    try:
        sig = inspect.signature(hook)
    except (TypeError, ValueError):
        return "one_arg"
    for mode, args, kwargs in (
        ("kw_device", (0,), {"device": None}),
        ("pos_device", (0, None), {}),
        ("one_arg", (0,), {}),
    ):
        try:
            sig.bind(*args, **kwargs)
            return mode
        except TypeError:
            continue
    raise TypeError(
        f"vbars_free hook {hook!r} must accept (remaining_bytes), "
        f"(remaining_bytes, device), or (remaining_bytes, *, device=None); got signature {sig}"
    )


def register_vbars_free_hook(hook: Callable[..., int]) -> None:
    """Register a cooperative memory-pressure release callback invoked by :func:`vbars_free`.

    Hooks may accept ``(remaining_bytes)``, ``(remaining_bytes, device)``, or
    ``(remaining_bytes, *, device=None)``. The signature is inspected once at
    registration time.
    """
    if not callable(hook):
        raise TypeError(f"vbars_free hook must be callable, got {hook!r}")
    dispatch_mode = _vbars_hook_dispatch_mode(hook)
    with _VBAR_REGISTRY_LOCK:
        if not any(h is hook for h, _ in _VBAR_PRESSURE_RELEASE_HOOKS):
            _VBAR_PRESSURE_RELEASE_HOOKS.append((hook, dispatch_mode))


def unregister_vbars_free_hook(hook: Callable[..., int]) -> None:
    """Unregister a previously registered :func:`vbars_free` pressure-release callback."""
    with _VBAR_REGISTRY_LOCK:
        _VBAR_PRESSURE_RELEASE_HOOKS[:] = [
            (h, mode) for h, mode in _VBAR_PRESSURE_RELEASE_HOOKS if h is not hook
        ]


def _prune_registry_locked(registry: list[weakref.ref[SlabModelVBAR]]) -> list[SlabModelVBAR]:
    alive_refs: list[weakref.ref[SlabModelVBAR]] = []
    live: list[SlabModelVBAR] = []
    for ref in registry:
        obj = ref()
        if obj is not None and not obj._closed:
            alive_refs.append(ref)
            live.append(obj)
    registry[:] = alive_refs
    return live


def _remove_from_registry_locked(
    registry: list[weakref.ref[SlabModelVBAR]], target: SlabModelVBAR
) -> None:
    registry[:] = [ref for ref in registry if (obj := ref()) is not None and obj is not target]


def _finalize_vbar_resources(
    native_vbar: Optional[Any],
    owned_pool: Optional[VmmPool],
) -> None:
    """Weakref finalizer reclaiming native VBAR / owned pool VRAM & VA on GC."""
    if native_vbar is not None:
        try:
            native_vbar.close()
        except Exception:
            pass
    if owned_pool is not None:
        try:
            owned_pool.destroy()
        except Exception:
            pass


def slab_arena_register(vbar: SlabModelVBAR) -> None:
    """Register ``vbar`` as a lendable slab arena (weakref-tracked)."""
    with _VBAR_REGISTRY_LOCK:
        live = _prune_registry_locked(_SLAB_ARENA_REGISTRY)
        if not any(v is vbar for v in live):
            _SLAB_ARENA_REGISTRY.append(weakref.ref(vbar))


def slab_arena_unregister(vbar: SlabModelVBAR) -> None:
    with _VBAR_REGISTRY_LOCK:
        _remove_from_registry_locked(_SLAB_ARENA_REGISTRY, vbar)


def slab_arena_vbars(device: Any = None) -> list[SlabModelVBAR]:
    target_dev = _normalize_device_index(device)
    with _VBAR_REGISTRY_LOCK:
        live = _prune_registry_locked(_SLAB_ARENA_REGISTRY)
        return [v for v in live if target_dev is None or v.device == target_dev]


def slab_arena_lend(nbytes: int, device: Any = None) -> int:
    """Lend ``nbytes`` from registered slab arenas, lowest VBAR priority first."""
    want = int(nbytes)
    if want <= 0:
        return 0
    arenas = set(id(v) for v in slab_arena_vbars(device))
    with _VBAR_REGISTRY_LOCK:
        live_vbars = _prune_registry_locked(_VBAR_REGISTRY)
        ordered = [v for v in reversed(live_vbars) if id(v) in arenas]
    lent = 0
    for vbar in ordered:
        if lent >= want:
            break
        if vbar.in_forward:
            continue
        try:
            lent += vbar.lend_vram(want - lent)
        except RuntimeError:
            # Skip arenas that entered forward_scope concurrently
            continue
    return lent


def slab_arena_schedule_reclaim(
    device: Any = None, scheduler: Optional[Callable[[Callable[[], int]], Any]] = None
) -> int:
    """Mark every arena with lent bytes for deferred reclaim; returns #arenas scheduled."""
    n = 0
    for vbar in slab_arena_vbars(device):
        if vbar.lent_bytes > 0:
            vbar.schedule_reclaim(scheduler)
            n += 1
    return n


def slab_arena_node_boundary(device: Any = None) -> int:
    """ComfyUI node-boundary hook: run pending reclaims (never inside a forward).

    Best-effort per arena: if one arena hits OOM because a borrower still holds
    VRAM, its pending flag stays ``True`` and remaining arenas continue.
    """
    total = 0
    for vbar in slab_arena_vbars(device):
        try:
            total += vbar.run_pending_reclaim()
        except _OOM_EXCEPTION:
            logger.debug("slab_arena_node_boundary: OOM reclaiming arena, keeping pending")
    return total


def _normalize_device_index(device: Any) -> Optional[int]:
    if device is None:
        return None
    if isinstance(device, int):
        return int(device)
    dev = _resolve_explicit_device(device)
    if dev.type == "cpu":
        return -1
    return int(dev.index if dev.index is not None else 0)


def _try_create_native_aimdo_vbar(
    size: int,
    device_index: int,
    pageout_callback: Optional[Callable[[int, int], Any]],
) -> Optional[Any]:
    """Allocate an official ``comfy_aimdo.model_vbar.ModelVBAR`` when the C extension is active."""
    if device_index < 0:
        return None
    try:
        import comfy_aimdo.control as aimdo_ctrl
        import comfy_aimdo.model_vbar as aimdo_vbar
    except Exception:
        return None
    if getattr(aimdo_ctrl, "lib", None) is None or not getattr(aimdo_ctrl, "devctxs", None):
        return None
    try:
        aimdo_ctrl.get_devctx(int(device_index))
        return aimdo_vbar.ModelVBAR(int(size), int(device_index), pageout_callback=pageout_callback)
    except Exception:
        return None


class SlabModelVBAR:
    """Official ``comfy_aimdo.model_vbar.ModelVBAR`` ABI bridge for :class:`VmmPool`.

    - When official ``comfy_aimdo`` C extension is initialized on a live GPU device,
      optionally delegates directly to ``comfy_aimdo.model_vbar.ModelVBAR`` so
      PyTorch's ``CUDAPluggableAllocator`` sees the VMM slab natively.
    - When the C extension is absent (or on pure-CPU tests / standalone fallback),
      implements the exact ``ModelVBAR`` contract over :class:`VmmPool`:
      ``alloc`` (512 B aligned), ``fault`` (monotonic uint32 serial signature + pin),
      ``unpin``, ``pageout_callback``, ``loaded_size``, ``set_watermark`` /
      ``set_watermark_limit`` / ``get_watermark``, ``free_memory`` (cooperative
      unpinned tail eviction), ``get_nr_pages``, ``get_residency`` (bit0=resident,
      bit1=pinned), ``prioritize`` / ``deprioritize``, and global ``vbars_analyze()``
      / ``vbars_free()`` visibility.
    """

    def __init__(
        self,
        size: int,
        device: int | torch.device,
        *,
        pageout_callback: Optional[Callable[[int, int], Any]] = None,
        vmm_pool: Optional[VmmPool] = None,
        page_size: Optional[int] = None,
        use_native_if_available: bool = True,
        compression: bool = False,
        attr_107: Optional[int] = None,
        attr_117: Optional[int] = None,
        driver_model: str = COMPRESSION_DEFAULT_DRIVER_MODEL,
        num_gpus_p2p: bool = True,
        sm_copy_fn: Optional[Callable[[Any, Any, int], Any]] = None,
        slab_arena: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._device_obj = _resolve_explicit_device(device)
        self.device: int = -1 if self._device_obj.type == "cpu" else int(
            self._device_obj.index if self._device_obj.index is not None else 0
        )
        self.vmm_pool = vmm_pool
        self._pageout_callback = pageout_callback
        self.max_size: int = int(vmm_pool.total_bytes if vmm_pool is not None else size)
        self.offset: int = 0
        self._closed: bool = False
        self._native_vbar: Optional[Any] = None

        # Gate native comfy-aimdo ModelVBAR strictly so it never creates a split-brain
        # second VA reservation alongside an explicit vmm_pool, compression, or slab_arena.
        if (
            use_native_if_available
            and self.device >= 0
            and vmm_pool is None
            and not compression
            and not slab_arena
        ):
            self._native_vbar = _try_create_native_aimdo_vbar(self.max_size, self.device, pageout_callback)

        if self._native_vbar is not None:
            self.base_addr: int = int(self._native_vbar.base_addr)
            self.page_size: int = VBAR_PAGE_SIZE
            self._owns_pool = False
        else:
            if self.vmm_pool is None:
                self.vmm_pool = VmmPool(
                    total_bytes=max(int(size), DEFAULT_PAGE_BYTES),
                    device=self._device_obj,
                    chunk_bytes=page_size or DEFAULT_PAGE_BYTES,
                    ephemeral_scratch=True,
                    compression=compression,
                    attr_107=attr_107,
                    attr_117=attr_117,
                    driver_model=driver_model,
                    num_gpus_p2p=num_gpus_p2p,
                    sm_copy_fn=sm_copy_fn,
                )
                self._owns_pool = True
            else:
                self._owns_pool = False
            self.max_size = int(self.vmm_pool.total_bytes)
            self.base_addr = int(self.vmm_pool.va_base)
            self.page_size = int(page_size or self.vmm_pool.chunk_bytes)

        self._watermark_limit_bytes: int = self.max_size
        self._watermark_bytes: int = self.vmm_pool.mapped_bytes if self.vmm_pool is not None else 0
        self.pageout_calls: int = 0
        # Cooperative lend/reclaim state (reclaim is NEVER run inside a forward)
        self._forward_depth: int = 0
        self._reclaim_pending: bool = False
        self.reclaim_runs: int = 0
        self.reclaim_deferred_in_forward: int = 0

        self._finalizer = weakref.finalize(
            self,
            _finalize_vbar_resources,
            self._native_vbar,
            self.vmm_pool if self._owns_pool else None,
        )

        with _VBAR_REGISTRY_LOCK:
            _prune_registry_locked(_VBAR_REGISTRY)
            _VBAR_REGISTRY.insert(0, weakref.ref(self))
        if slab_arena:
            slab_arena_register(self)

    # ---- Slab-arena cooperative VRAM lend / reclaim ----

    @property
    def in_forward(self) -> bool:
        with self._lock:
            return self._forward_depth > 0

    @contextlib.contextmanager
    def forward_scope(self) -> Iterator[None]:
        """Mark the token critical path; ``lend_vram`` / ``reclaim_vram`` are refused while active."""
        with self._lock:
            self._forward_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._forward_depth -= 1

    @property
    def lent_bytes(self) -> int:
        with self._lock:
            if self._native_vbar is not None or self.vmm_pool is None:
                return 0
            return int(self.vmm_pool.lent_bytes)

    @property
    def reclaim_pending(self) -> bool:
        with self._lock:
            return self._reclaim_pending

    def lend_vram(self, nbytes: int) -> int:
        """Lend up to ``nbytes`` of unpinned physical VRAM (lossless, VA-stable).

        COMP_GENERIC chunks are excluded unless the pool has an ``sm_copy_fn`` to
        restore them through the SM copy kernel on reclaim. Refused while ``in_forward``.
        """
        with self._lock:
            if self._closed or self._native_vbar is not None or self.vmm_pool is None:
                return 0
            if self._forward_depth > 0:
                raise RuntimeError(
                    "lend_vram() must not run inside a forward (token critical path)"
                )
            lent = self.vmm_pool.lend_bytes(
                int(nbytes),
                pageout_callback=self._invoke_pageout if self._pageout_callback is not None else None,
            )
            self._watermark_bytes = self.vmm_pool.mapped_bytes
            return int(lent)

    def reclaim_vram(self) -> int:
        """Remap lent chunks (up to watermark limit) and restore contents (0.000000 byte diff).

        Reclaim takes ~25 ms on current GPUs, so it must run OFF
        the token critical path: calling it inside :meth:`forward_scope` raises; use
        :meth:`schedule_reclaim` to defer it to a node boundary / async callback.
        """
        with self._lock:
            if self._closed or self._native_vbar is not None or self.vmm_pool is None:
                return 0
            if self._forward_depth > 0:
                raise RuntimeError(
                    "reclaim_vram() must not run inside a forward (token critical path); "
                    "use schedule_reclaim() to defer it to a node boundary"
                )
            headroom = max(0, self._watermark_limit_bytes - self.vmm_pool.mapped_bytes)
            reclaimed = self.vmm_pool.reclaim_lent(max_bytes=headroom)
            self._watermark_bytes = max(self._watermark_bytes, self.vmm_pool.mapped_bytes)
            self.reclaim_runs += 1
            return int(reclaimed)

    def schedule_reclaim(self, scheduler: Optional[Callable[[Callable[[], int]], Any]] = None) -> None:
        """Defer reclaim off the token critical path.

        Marks a reclaim pending; it runs at the next :func:`slab_arena_node_boundary`
        (ComfyUI node boundary) or when ``scheduler`` (e.g. ``loop.call_soon`` /
        an executor ``submit``) invokes :meth:`run_pending_reclaim`. A pending
        reclaim that fires while a forward is active stays pending.
        """
        with self._lock:
            self._reclaim_pending = True
        if scheduler is not None:
            scheduler(self.run_pending_reclaim)

    def run_pending_reclaim(self) -> int:
        with self._lock:
            if not self._reclaim_pending or self._closed:
                return 0
            if self._forward_depth > 0:
                self.reclaim_deferred_in_forward += 1
                return 0
            try:
                reclaimed = self.reclaim_vram()
            except _OOM_EXCEPTION:
                self._reclaim_pending = True
                return 0
            # Clear pending flag ONLY when all lent bytes have been reclaimed
            # (keep pending if watermark limit clamped partial reclaim).
            if self.lent_bytes == 0:
                self._reclaim_pending = False
            return reclaimed

    @property
    def uses_native_aimdo(self) -> bool:
        return self._native_vbar is not None

    def _invoke_pageout(self, offset: int, size: int) -> bool:
        if self._pageout_callback is None:
            return True
        self.pageout_calls += 1
        try:
            res = self._pageout_callback(int(offset), int(size))
            return True if res is None else bool(res)
        except Exception:
            logger.exception("VBAR pageout callback failed")
            return False

    def prioritize(self, malloc_async_clamp: Optional[int] = None) -> None:
        if self._closed:
            return
        if self._native_vbar is not None:
            self._native_vbar.prioritize(malloc_async_clamp)
        with _VBAR_REGISTRY_LOCK:
            _remove_from_registry_locked(_VBAR_REGISTRY, self)
            _VBAR_REGISTRY.insert(0, weakref.ref(self))

    def deprioritize(self) -> None:
        if self._closed:
            return
        if self._native_vbar is not None:
            self._native_vbar.deprioritize()
        with _VBAR_REGISTRY_LOCK:
            _remove_from_registry_locked(_VBAR_REGISTRY, self)
            _VBAR_REGISTRY.append(weakref.ref(self))

    def alloc(self, num_bytes: int) -> tuple[SlabModelVBAR, int, int]:
        with self._lock:
            if self._closed:
                raise RuntimeError("VBAR is closed")
            if self._native_vbar is not None:
                _, addr, sz = self._native_vbar.alloc(int(num_bytes))
                self.offset = int(self._native_vbar.offset)
                return (self, int(addr), int(sz))
            self.offset = (self.offset + (VBAR_TENSOR_ALIGN - 1)) & ~(VBAR_TENSOR_ALIGN - 1)
            if self.offset + int(num_bytes) > self.max_size:
                raise _OOM_EXCEPTION("VBAR OOM")
            alloc_addr = self.base_addr + self.offset
            self.offset += int(num_bytes)
            return (self, int(alloc_addr), int(num_bytes))

    def _chunks_for_range(self, offset: int, size: int) -> list[VmmChunkRecord]:
        assert self.vmm_pool is not None
        if offset < 0 or size < 0 or offset + size > self.max_size:
            raise RuntimeError(f"Fault out of bounds: [{offset}, {offset + size}) > {self.max_size}")
        if size == 0:
            return []
        return self.vmm_pool._overlapping_chunks(offset, size)

    def _evict_unpinned_excluding_locked(self, protected: set[int], needed_bytes: int) -> int:
        """Self-evict unpinned mapped chunks NOT in ``protected`` to make room during OOM."""
        assert self.vmm_pool is not None
        if needed_bytes <= 0:
            return 0
        with self.vmm_pool._lock:
            planned: list[VmmChunkRecord] = []
            planned_bytes = 0
            for c in reversed(self.vmm_pool._chunks):
                if planned_bytes >= needed_bytes:
                    break
                if not c.mapped or c.pin_count > 0 or c.chunk_idx in protected:
                    continue
                if self.vmm_pool._is_chunk_unreloadable_dirty(c):
                    continue
                planned.append(c)
                planned_bytes += c.size_bytes
            if not planned:
                return 0
            try:
                self.vmm_pool._preflight_reload_contract(planned)
            except VmmReloadContractError:
                return 0
            freed = 0
            try:
                if self.vmm_pool.is_cuda:
                    assert self.vmm_pool._drv is not None
                    with self.vmm_pool._cuda_device_context():
                        self.vmm_pool._drv.synchronize(self.vmm_pool.device)
                for c in planned:
                    if self._pageout_callback is not None and not self._invoke_pageout(
                        c.offset_bytes, c.size_bytes
                    ):
                        continue
                    self.vmm_pool._evict_chunk(c, save_shadow=True)
                    freed += c.size_bytes
            finally:
                if freed > 0:
                    self.vmm_pool.unmap_count += 1
                    self.vmm_pool._notify_mapped_change()
            return freed

    def fault(self, alloc: int, size: int) -> Optional[Any]:
        """Map missing pages in ``[alloc, alloc + size)``, pin them, and return uint32 serial signature."""
        pool_to_flush: Optional[VmmPool] = None
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Fault failed: VBAR is closed")
                if self._native_vbar is not None:
                    return self._native_vbar.fault(int(alloc), int(size))
                assert self.vmm_pool is not None
                pool_to_flush = self.vmm_pool
                offset = int(alloc) - self.base_addr
                nbytes = int(size)
                if offset < 0 or nbytes < 0 or offset + nbytes > self.max_size:
                    raise RuntimeError(f"Fault failed: {VBAR_FAULT_ERROR}")

                # Hold vmm_pool._lock continuously across needed check, eviction/map_range, and pin
                # increment so partially_unload / vbars_free cannot evict between map and pin.
                with self.vmm_pool._lock:
                    chunks = self._chunks_for_range(offset, nbytes)
                    protected = {c.chunk_idx for c in chunks}
                    needed = sum(c.size_bytes for c in chunks if not c.mapped)
                    has_invalid = any(not c.content_valid for c in chunks)
                    if needed > 0 and (self.vmm_pool.mapped_bytes + needed) > self._watermark_limit_bytes:
                        excess = (self.vmm_pool.mapped_bytes + needed) - self._watermark_limit_bytes
                        self._evict_unpinned_excluding_locked(protected, excess)
                        if (self.vmm_pool.mapped_bytes + needed) > self._watermark_limit_bytes:
                            return None

                    if needed > 0 or has_invalid:
                        pre_mapped = {c.chunk_idx for c in chunks if c.mapped and c.content_valid}

                        def _rollback_partial() -> None:
                            rolled = 0
                            for c in chunks:
                                if c.mapped and c.chunk_idx not in pre_mapped and c.pin_count == 0:
                                    try:
                                        # save_shadow=True so any chunk whose shadow_cpu was cleared
                                        # after restoring is re-saved before unmapping on second-chunk OOM!
                                        self.vmm_pool._evict_chunk(c, save_shadow=True)
                                        rolled += c.size_bytes
                                    except Exception:
                                        logger.warning("Fault OOM rollback failed for chunk %d", c.chunk_idx, exc_info=True)
                            if rolled > 0:
                                self.vmm_pool._notify_mapped_change()

                        try:
                            self.vmm_pool.map_range(offset, nbytes)
                        except (_OOM_EXCEPTION, MemoryError):
                            _rollback_partial()
                            # Cooperative self-eviction of unpinned chunks outside target range, then retry once.
                            evicted = self._evict_unpinned_excluding_locked(protected, needed)
                            if evicted <= 0:
                                return None
                            try:
                                self.vmm_pool.map_range(offset, nbytes)
                            except (_OOM_EXCEPTION, MemoryError):
                                _rollback_partial()
                                return None

                    for c in chunks:
                        if not c.mapped or not c.content_valid:
                            raise RuntimeError(
                                f"Fault failed: chunk {c.chunk_idx} is not validly mapped"
                            )
                    for c in chunks:
                        c.pin_count += 1

                    self._watermark_bytes = max(self._watermark_bytes, self.vmm_pool.mapped_bytes)
                    sig_len = max(len(chunks), nbytes // max(1, self.page_size) + 2)
                    signature = (ctypes.c_uint32 * sig_len)()
                    for i, c in enumerate(chunks):
                        signature[i] = ctypes.c_uint32(c.serial & 0xFFFFFFFF)
                    return signature
        finally:
            if pool_to_flush is not None:
                pool_to_flush._flush_pageout_listeners()

    def unpin(self, alloc: int, size: int) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("VBAR unpin failed: closed")
            if self._native_vbar is not None:
                self._native_vbar.unpin(int(alloc), int(size))
                return
            assert self.vmm_pool is not None
            offset = int(alloc) - self.base_addr
            nbytes = int(size)
            if offset < 0 or nbytes < 0 or offset + nbytes > self.max_size:
                raise RuntimeError(f"VBAR unpin out of bounds: [{offset}, {offset + nbytes}) > {self.max_size}")
            with self.vmm_pool._lock:
                chunks = self._chunks_for_range(offset, nbytes)
                for c in chunks:
                    if c.pin_count <= 0:
                        raise RuntimeError("VBAR unpin failed")
                for c in chunks:
                    c.pin_count -= 1

    def loaded_size(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            if self._native_vbar is not None:
                return int(self._native_vbar.loaded_size())
            assert self.vmm_pool is not None
            return int(self.vmm_pool.mapped_bytes)

    def set_watermark_limit(self, size_bytes: int) -> None:
        with self._lock:
            if self._native_vbar is not None:
                self._native_vbar.set_watermark_limit(int(size_bytes))
            self._watermark_limit_bytes = max(0, min(self.max_size, int(size_bytes)))

    def set_watermark(self, size_bytes: int) -> None:
        with self._lock:
            if self._native_vbar is not None:
                self._native_vbar.set_watermark(int(size_bytes))
                return
            assert self.vmm_pool is not None
            target = max(0, min(self._watermark_limit_bytes, int(size_bytes)))
            cur = self.vmm_pool.mapped_bytes
            if target > cur:
                self.vmm_pool.map_bytes(target)
            elif target < cur:
                self.free_memory(cur - target)
            self._watermark_bytes = self.vmm_pool.mapped_bytes

    def free_memory(self, size_bytes: int) -> int:
        """Cooperatively evict up to ``size_bytes`` of UNPINNED tail pages."""
        with self._lock:
            if self._closed or int(size_bytes) <= 0:
                return 0
            if self._native_vbar is not None:
                return int(self._native_vbar.free_memory(int(size_bytes)))
            assert self.vmm_pool is not None
            freed = self.vmm_pool.unmap_bytes(
                int(size_bytes),
                save_shadow=True,
                respect_pins=True,
                skip_unreloadable=True,
                pageout_callback=self._invoke_pageout if self._pageout_callback is not None else None,
            )
            self._watermark_bytes = self.vmm_pool.mapped_bytes
            return int(freed)

    def get_nr_pages(self) -> int:
        with self._lock:
            if self._native_vbar is not None:
                return int(self._native_vbar.get_nr_pages())
            assert self.vmm_pool is not None
            return int(self.vmm_pool.num_chunks)

    def get_watermark(self) -> int:
        with self._lock:
            if self._native_vbar is not None:
                return int(self._native_vbar.get_watermark())
            assert self.vmm_pool is not None
            wm = 0
            for idx, c in enumerate(self.vmm_pool._chunks):
                if c.mapped:
                    wm = idx + 1
            return wm

    def get_residency(self) -> list[int]:
        """Return per-page status flags matching ``comfy_aimdo.ModelVBAR.get_residency()``:
        Bit 0 (& 1): resident in VRAM; Bit 1 (& 2): pinned.
        """
        with self._lock:
            if self._native_vbar is not None:
                return list(self._native_vbar.get_residency())
            assert self.vmm_pool is not None
            out: list[int] = []
            for c in self.vmm_pool._chunks:
                flags = (VBAR_RESIDENCY_RESIDENT if c.mapped else 0) | (
                    VBAR_RESIDENCY_PINNED if c.pin_count > 0 else 0
                )
                out.append(flags)
            return out

    def leaked_pin_count(self) -> int:
        return sum(1 for f in self.get_residency() if (f & VBAR_RESIDENCY_PINNED))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            fin = getattr(self, "_finalizer", None)
            if fin is not None:
                fin.detach()
        with _VBAR_REGISTRY_LOCK:
            _remove_from_registry_locked(_VBAR_REGISTRY, self)
            _remove_from_registry_locked(_SLAB_ARENA_REGISTRY, self)
        if self._native_vbar is not None:
            try:
                self._native_vbar.close()
            finally:
                self._native_vbar = None
        elif getattr(self, "_owns_pool", False) and self.vmm_pool is not None:
            self.vmm_pool.destroy()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def vbar_fault(alloc: tuple[Any, int, int]) -> Optional[Any]:
    vbar, addr, size = alloc
    return vbar.fault(addr, size)


def vbar_unpin(alloc: Optional[tuple[Any, int, int]]) -> None:
    if alloc is not None:
        vbar, addr, size = alloc
        vbar.unpin(addr, size)


def vbar_signature_compare(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if len(a) != len(b):
        raise ValueError(f"Signatures of mismatched length {len(a)} != {len(b)}")
    return memoryview(a) == memoryview(b)


def vbars_reset_watermark_limits(device: Any = None) -> None:
    target_dev = _normalize_device_index(device)
    with _VBAR_REGISTRY_LOCK:
        live = _prune_registry_locked(_VBAR_REGISTRY)
    for vbar in live:
        if target_dev is not None and vbar.device != target_dev:
            continue
        vbar.set_watermark_limit(vbar.max_size)
    if target_dev is None:
        try:
            import comfy_aimdo.control as aimdo_ctrl
            import comfy_aimdo.model_vbar as aimdo_vbar

            if getattr(aimdo_ctrl, "lib", None) is not None and getattr(aimdo_ctrl, "devctxs", None):
                aimdo_vbar.vbars_reset_watermark_limits()
        except Exception:
            pass


def vbars_analyze_detailed(device: Any = None, *, include_native: bool = True) -> dict[str, Any]:
    """Audit all active VBARs on ``device`` (resident bytes + leaked pin check)."""
    target_dev = _normalize_device_index(device)
    total_bytes = 0
    leaked_pins = 0
    per_vbar: list[dict[str, Any]] = []
    has_native_wrapper = False

    with _VBAR_REGISTRY_LOCK:
        snapshot = _prune_registry_locked(_VBAR_REGISTRY)

    for prio_idx, vbar in enumerate(snapshot):
        if target_dev is not None and vbar.device != target_dev:
            continue
        res_bytes = vbar.loaded_size()
        res_flags = vbar.get_residency()
        pinned_pages = sum(1 for f in res_flags if (f & VBAR_RESIDENCY_PINNED))
        resident_pages = sum(1 for f in res_flags if (f & VBAR_RESIDENCY_RESIDENT))
        if pinned_pages > 0:
            logger.warning(
                "vbars_analyze: VBAR base=0x%x has %d pinned page(s) still active",
                vbar.base_addr,
                pinned_pages,
            )
        if vbar.uses_native_aimdo:
            has_native_wrapper = True
        total_bytes += res_bytes
        leaked_pins += pinned_pages
        per_vbar.append(
            {
                "priority_rank": prio_idx,
                "device": vbar.device,
                "base_addr": vbar.base_addr,
                "max_size": vbar.max_size,
                "loaded_bytes": res_bytes,
                "nr_pages": len(res_flags),
                "resident_pages": resident_pages,
                "pinned_pages": pinned_pages,
                "watermark": vbar.get_watermark(),
                "uses_native_aimdo": vbar.uses_native_aimdo,
            }
        )

    native_bytes = 0
    if include_native and not has_native_wrapper and (target_dev is None or target_dev >= 0):
        try:
            import comfy_aimdo.control as aimdo_ctrl
            import comfy_aimdo.model_vbar as aimdo_vbar

            if getattr(aimdo_ctrl, "lib", None) is not None and getattr(aimdo_ctrl, "devctxs", None):
                native_bytes = int(aimdo_vbar.vbars_analyze(None if target_dev is None else target_dev))
                total_bytes += native_bytes
        except Exception:
            pass

    return {
        "total_resident_bytes": total_bytes,
        "native_aimdo_bytes": native_bytes,
        "vbar_count": len(per_vbar),
        "leaked_pin_pages": leaked_pins,
        "per_vbar": per_vbar,
    }


def vbars_analyze(device: Any = None, *, include_native: bool = True) -> int:
    """Return total resident VBAR bytes matching ``comfy_aimdo.model_vbar.vbars_analyze``."""
    return int(vbars_analyze_detailed(device=device, include_native=include_native)["total_resident_bytes"])


def vbars_free(size_bytes: int, device: Any = None) -> int:
    """Cooperative mid-forward OOM eviction walking VBARs from lowest to highest priority.

    Mirrors ``comfy-aimdo``'s ``vbars_free(size)`` triggered by ``CUDAPluggableAllocator``
    on activation spikes: evicts ONLY unpinned tail pages of the lowest-priority VBARs
    first, invoking each VBAR's ``pageout_callback`` before unmapping while keeping every
    VBAR's ``base_addr`` (VA range) immutable.
    """
    want = int(size_bytes)
    if want <= 0:
        return 0
    target_dev = _normalize_device_index(device)
    with _VBAR_REGISTRY_LOCK:
        # Lowest priority sits at the tail of _VBAR_REGISTRY
        live = _prune_registry_locked(_VBAR_REGISTRY)
        candidates = [
            v for v in reversed(live)
            if target_dev is None or v.device == target_dev
        ]

    freed_total = 0
    for vbar in candidates:
        remaining = want - freed_total
        if remaining <= 0:
            break
        freed_total += int(vbar.free_memory(remaining))
    if freed_total < want:
        with _VBAR_REGISTRY_LOCK:
            hooks = list(_VBAR_PRESSURE_RELEASE_HOOKS)
        for hook, dispatch_mode in hooks:
            remaining = want - freed_total
            if remaining <= 0:
                break
            try:
                if dispatch_mode == "kw_device":
                    freed_total += max(0, int(hook(remaining, device=device)))
                elif dispatch_mode == "pos_device":
                    freed_total += max(0, int(hook(remaining, device)))
                else:
                    freed_total += max(0, int(hook(remaining)))
            except Exception:
                logger.debug("vbars_free pressure hook failed", exc_info=True)
    return freed_total


def vbars_releasable_bytes(device: Any = None) -> int:
    """Return unpinned resident bytes across registered VBARs on ``device`` (or all devices)."""
    target_dev = _normalize_device_index(device)
    with _VBAR_REGISTRY_LOCK:
        live = _prune_registry_locked(_VBAR_REGISTRY)
        candidates = [v for v in live if target_dev is None or v.device == target_dev]
    releasable = 0
    for vbar in candidates:
        if vbar.vmm_pool is not None:
            releasable += max(0, int(vbar.vmm_pool.mapped_bytes) - int(vbar.vmm_pool.pinned_bytes))
        else:
            releasable += int(vbar.loaded_size())
    return releasable


# ---------------------------------------------------------------------------
# VmmModelPatcherDynamic (subclasses real comfy.model_patcher.ModelPatcherDynamic)
# ---------------------------------------------------------------------------


class VmmModelPatcherDynamic(ModelPatcherDynamic):
    """ComfyUI ``ModelPatcherDynamic`` subclass backed by VA-stable VMM + official ``ModelVBAR`` ABI.

    Integrates natively with ``comfy.model_management.load_models_gpu()``,
    ``LoadedModel``, ``comfy.model_management.free_memory()``, AND ``comfy-aimdo``'s
    ``model.dynamic_vbars`` / ``vbars_analyze()`` / ``vbars_free()`` mid-forward OOM
    cooperative eviction. Eviction unmaps physical VRAM pages via ``cuMemUnmap`` /
    ``hipMemUnmap`` while keeping the device VA range fixed (0 CUDA-graph recaptures).
    """

    def __new__(
        cls,
        model: Any = None,
        load_device: Any = None,
        offload_device: Any = None,
        size: int = 0,
        weight_inplace_update: bool = False,
        fast_disk: bool = True,
        **kwargs: Any,
    ):
        # Preserve VmmModelPatcherDynamic class even on CPU tests (do not downgrade to ModelPatcher)
        return object.__new__(cls)

    def __init__(
        self,
        model: torch.nn.Module,
        load_device: torch.device,
        offload_device: torch.device = torch.device("cpu"),
        size: int = 0,
        weight_inplace_update: bool = False,
        fast_disk: bool = True,
        *,
        chunk_bytes: int = 256 * MIB,
        preserve_bytes: int = 0,
        ram_cache: Optional[Any] = None,
        reload_fn: Optional[Callable[[VmmPool, int, int], None]] = None,
        backing_file_path: Optional[str | Path] = None,
        ephemeral_scratch: bool = False,
        max_shadow_ram_bytes: int = DEFAULT_MAX_SHADOW_RAM_BYTES,
        pageout_callback: Optional[Callable[[int, int], Any]] = None,
        vmm_driver: Optional[Any] = None,
        vmm_backend: Optional[str] = None,
        compression: bool = False,
        attr_107: Optional[int] = None,
        attr_117: Optional[int] = None,
        driver_model: str = COMPRESSION_DEFAULT_DRIVER_MODEL,
        num_gpus_p2p: bool = True,
        sm_copy_fn: Optional[Callable[[Any, Any, int], Any]] = None,
        slab_arena: bool = False,
        _shared_pool: Optional[VmmPool] = None,
        _shared_vbar: Optional[SlabModelVBAR] = None,
        _shared_refcount: Optional[list[int]] = None,
        _shared_refcount_lock: Optional[threading.Lock] = None,
        _shared_prev_dynamic_vbar: Optional[list[Any]] = None,
        _shared_non_slab_loaded_bytes: Optional[list[int]] = None,
    ) -> None:
        load_dev = _resolve_explicit_device(load_device)
        off_dev = _resolve_explicit_device(offload_device)
        if _shared_pool is None:
            has_content_contract = (
                reload_fn is not None
                or backing_file_path is not None
                or bool(ephemeral_scratch)
                or int(preserve_bytes) > 0
            )
            if not has_content_contract:
                raise ValueError(
                    "VmmModelPatcherDynamic requires an explicit content contract: "
                    "pass reload_fn, backing_file_path, ephemeral_scratch=True, or preserve_bytes > 0."
                )
        resolved_size = int(size)
        if resolved_size <= 0 and _shared_pool is None:
            try:
                computed = int(comfy.model_management.module_size(model))
            except Exception:
                logger.warning(
                    "comfy.model_management.module_size(model) failed; falling back to DEFAULT_PAGE_BYTES",
                    exc_info=True,
                )
                computed = 0
            resolved_size = computed if computed > 0 else DEFAULT_PAGE_BYTES

        ModelPatcher.__init__(
            self,
            model=model,
            load_device=load_dev,
            offload_device=off_dev,
            size=resolved_size,
            weight_inplace_update=weight_inplace_update,
            fast_disk=fast_disk,
        )
        if not hasattr(self.model, "comfy_writable"):
            self.model.comfy_writable = False
        if not hasattr(self.model, "dynamic_vbars"):
            self.model.dynamic_vbars = {}
        if not hasattr(self.model, "dynamic_pins"):
            self.model.dynamic_pins = {}
        self.register_load_device(self.load_device)
        if not hasattr(self.model, "dynamic_patchers"):
            self.model.dynamic_patchers = set()
        self.model.dynamic_patchers.add(id(self))
        self.non_dynamic_delegate_model = None

        self._ram_cache = ram_cache
        self._step_signatures: dict[tuple[int, int], Any] = {}
        self._max_step_signatures: int = 256
        self.mid_forward_reload_count: int = 0
        self._closed: bool = False
        self._refcount_released: bool = False
        self._pending_final_offload: bool = False
        self._vmm_init_kwargs: dict[str, Any] = {
            "chunk_bytes": chunk_bytes,
            "preserve_bytes": preserve_bytes,
            "ram_cache": ram_cache,
            "reload_fn": reload_fn,
            "backing_file_path": backing_file_path,
            "ephemeral_scratch": ephemeral_scratch,
            "max_shadow_ram_bytes": max_shadow_ram_bytes,
            "pageout_callback": pageout_callback,
            "vmm_driver": vmm_driver,
            "vmm_backend": vmm_backend,
            "compression": compression,
            "attr_107": attr_107,
            "attr_117": attr_117,
            "driver_model": driver_model,
            "num_gpus_p2p": num_gpus_p2p,
            "sm_copy_fn": sm_copy_fn,
            "slab_arena": slab_arena,
        }

        if _shared_pool is not None and _shared_vbar is not None and _shared_refcount is not None:
            self._pool_refcount_lock = _shared_refcount_lock or threading.Lock()
            with self._pool_refcount_lock:
                _shared_refcount[0] += 1
            self._pool_refcount = _shared_refcount
            self._shared_prev_dynamic_vbar = (
                _shared_prev_dynamic_vbar if _shared_prev_dynamic_vbar is not None else [False, None]
            )
            self._shared_non_slab_loaded_bytes: list[int] = (
                _shared_non_slab_loaded_bytes if _shared_non_slab_loaded_bytes is not None else [0]
            )
            self.vmm_pool: Optional[VmmPool] = _shared_pool
            self.vbar: SlabModelVBAR = _shared_vbar
            self.size = self.vmm_pool.total_bytes
            self.model.dynamic_vbars[self.load_device] = self.vbar
            return

        self._pool_refcount_lock = threading.Lock()
        self._pool_refcount: list[int] = [1]
        self._shared_non_slab_loaded_bytes: list[int] = [0]
        had_prev_vbar = self.load_device in self.model.dynamic_vbars
        prev_vbar = self.model.dynamic_vbars.get(self.load_device)
        prev_vbar_ref: Any = None
        if prev_vbar is not None:
            try:
                prev_vbar_ref = weakref.ref(prev_vbar)
            except TypeError:
                prev_vbar_ref = lambda _v=prev_vbar: _v
        self._shared_prev_dynamic_vbar: list[Any] = [had_prev_vbar, prev_vbar_ref]

        model_ref = weakref.ref(self.model)
        shared_non_slab = self._shared_non_slab_loaded_bytes

        def _sync_loaded_memory(mapped: int) -> None:
            m = model_ref()
            if m is not None:
                m.model_loaded_weight_memory = int(mapped) + int(shared_non_slab[0])

        self.vmm_pool = VmmPool(
            total_bytes=max(resolved_size, DEFAULT_PAGE_BYTES),
            device=load_dev,
            chunk_bytes=chunk_bytes,
            preserve_bytes=preserve_bytes,
            reload_fn=reload_fn,
            backing_file_path=backing_file_path,
            ephemeral_scratch=ephemeral_scratch,
            max_shadow_ram_bytes=max_shadow_ram_bytes,
            vmm_driver=vmm_driver,
            vmm_backend=vmm_backend,
            on_mapped_change=_sync_loaded_memory,
            compression=compression,
            attr_107=attr_107,
            attr_117=attr_117,
            driver_model=driver_model,
            num_gpus_p2p=num_gpus_p2p,
            sm_copy_fn=sm_copy_fn,
        )
        self.size = self.vmm_pool.total_bytes
        self.model.model_loaded_weight_memory = 0

        # Wire ModelVBAR pageout callback: fast no-op for immutable/reloadable weights,
        # delegates to user pageout_callback if supplied.
        def _default_pageout(offset: int, nbytes: int) -> bool:
            if pageout_callback is not None:
                res = pageout_callback(offset, nbytes)
                return True if res is None else bool(res)
            return True

        self.vbar = SlabModelVBAR(
            size=self.size,
            device=load_dev,
            pageout_callback=_default_pageout,
            vmm_pool=self.vmm_pool,
            page_size=self.vmm_pool.chunk_bytes,
            use_native_if_available=False,
            slab_arena=slab_arena,
        )
        self.model.dynamic_vbars[self.load_device] = self.vbar

    def register_load_device(self, device: Any) -> None:
        """Ensure ``self.model.dynamic_pins`` has a valid entry for ``device``.

        Delegates to :meth:`ModelPatcherDynamic.register_load_device` when
        ``comfy_aimdo`` is initialized, and falls back to an equivalent CPU-safe
        pin-state structure when running without native ``comfy_aimdo`` so
        ``acquire_prompt_ref()``, ``release_prompt_ref()``, and
        ``free_memory(..., for_dynamic=True)`` never raise ``KeyError``.
        """
        if not hasattr(self.model, "dynamic_pins"):
            self.model.dynamic_pins = {}
        if device in self.model.dynamic_pins:
            return
        try:
            ModelPatcherDynamic.register_load_device(self, device)
            return
        except Exception:
            pass
        self.model.dynamic_pins[device] = {
            "weights": (None, [], [-1], [0], [0], {}),
            "patches": (None, [], [-1], [0], [0], {}),
            "weights-loaded": (None, [], [-1], [0], [0], {}),
            "patches-loaded": (None, [], [-1], [0], [0], {}),
            "weights-fast": (None, [], [-1], [0], [0], {}),
            "patches-fast": (None, [], [-1], [0], [0], {}),
            "fast_disk": self.fast_disk,
            "writable": getattr(self.model, "comfy_writable", False),
            "hostbufs_initialized": False,
            "failed": False,
            "active": False,
            "prompt_refs": 0,
        }

    @staticmethod
    def _has_nested_entries(mapping: Any) -> bool:
        if not mapping:
            return False
        if isinstance(mapping, dict):
            return any(
                any(bool(v) for v in inner.values()) if isinstance(inner, dict) else bool(inner)
                for inner in mapping.values()
            )
        return bool(mapping)

    def _unsupported_callback_kinds(self) -> list[Any]:
        if not self.callbacks or not isinstance(self.callbacks, dict):
            return []
        unsupported: list[Any] = []
        for cb_kind, inner in self.callbacks.items():
            if cb_kind in _SUPPORTED_VMM_CALLBACK_KINDS:
                continue
            if isinstance(inner, dict):
                if any(bool(v) for v in inner.values()):
                    unsupported.append(cb_kind)
            elif bool(inner):
                unsupported.append(cb_kind)
        return unsupported

    def has_unsupported_patcher_features(self) -> bool:
        """Return True if this patcher carries patches/LoRAs/hooks requiring native ModelPatcher."""
        return bool(
            self.patches
            or self.object_patches
            or self._has_nested_entries(self.wrappers)
            or self._unsupported_callback_kinds()
            or self._has_nested_entries(getattr(self, "hook_patches", None))
            or self._has_nested_entries(getattr(self, "injections", None))
        )

    def route_to_native_if_unsupported(self) -> Any:
        """Route patched/LoRA models to native ``ModelPatcher`` before VMM allocation, preserving all state."""
        if not self.has_unsupported_patcher_features():
            return self
        if self.cached_patcher_init is not None:
            return self.clone(disable_dynamic=True)
        native = ModelPatcher(
            self.model,
            load_device=self.load_device,
            offload_device=self.offload_device,
            size=self.model_size(),
            weight_inplace_update=self.weight_inplace_update,
        )
        native.patches = {k: v[:] for k, v in self.patches.items()}
        native.patches_uuid = self.patches_uuid
        native.object_patches = self.object_patches.copy()
        native.weight_wrapper_patches = self.weight_wrapper_patches.copy()
        native.model_options = copy.deepcopy(getattr(self, "model_options", {}))
        native.force_cast_weights = bool(getattr(self, "force_cast_weights", False))
        native.attachments = dict(self.attachments)
        for k, c in self.callbacks.items():
            native.callbacks[k] = {k1: c1.copy() for k1, c1 in c.items()}
        for k, c in self.wrappers.items():
            native.wrappers[k] = {k1: c1.copy() for k1, c1 in c.items()}
        if getattr(self, "hooks", None) is not None:
            native.hooks = self.hooks.clone() if hasattr(self.hooks, "clone") else copy.copy(self.hooks)
        if getattr(self, "forced_hooks", None) is not None:
            native.forced_hooks = self.forced_hooks.clone() if hasattr(self.forced_hooks, "clone") else copy.copy(self.forced_hooks)
        if getattr(self, "hook_patches", None) is not None:
            native.hook_patches = dict(self.hook_patches)
        if getattr(self, "hook_patches_backup", None) is not None:
            native.hook_patches_backup = dict(self.hook_patches_backup)
        if getattr(self, "injections", None) is not None:
            native.injections = dict(self.injections)
        native.parent = getattr(self, "parent", None)
        return native

    def _check_unsupported_patcher_features(self) -> None:
        if self.patches:
            raise NotImplementedError(
                "VmmModelPatcherDynamic does not support weight patches/LoRAs yet; "
                "use ModelPatcher or clone(disable_dynamic=True)."
            )
        if self.object_patches:
            raise NotImplementedError(
                "VmmModelPatcherDynamic does not support object_patches yet; "
                "use ModelPatcher or clone(disable_dynamic=True)."
            )
        if self._has_nested_entries(self.wrappers):
            raise NotImplementedError(
                "VmmModelPatcherDynamic does not support wrappers yet; "
                "use ModelPatcher or clone(disable_dynamic=True)."
            )
        unsupported_cbs = self._unsupported_callback_kinds()
        if unsupported_cbs:
            raise NotImplementedError(
                f"VmmModelPatcherDynamic does not support callbacks {unsupported_cbs!r} yet; "
                "use ModelPatcher or clone(disable_dynamic=True)."
            )
        if self._has_nested_entries(getattr(self, "hook_patches", None)):
            raise NotImplementedError(
                "VmmModelPatcherDynamic does not support hook_patches yet; "
                "use ModelPatcher or clone(disable_dynamic=True)."
            )
        if self._has_nested_entries(getattr(self, "injections", None)):
            raise NotImplementedError(
                "VmmModelPatcherDynamic does not support injections yet; "
                "use ModelPatcher or clone(disable_dynamic=True)."
            )

    def clone(
        self,
        disable_dynamic: bool = False,
        model_override: Optional[Any] = None,
        force_deepcopy: bool = False,
    ) -> Any:
        """Clone patcher state while sharing the refcounted VA-stable pool & VBAR."""
        if force_deepcopy:
            raise NotImplementedError(
                "VmmModelPatcherDynamic does not support force_deepcopy=True; "
                "use clone(disable_dynamic=True)."
            )
        if disable_dynamic:
            return ModelPatcher.clone(
                self,
                disable_dynamic=True,
                model_override=model_override,
                force_deepcopy=False,
            )
        self._check_unsupported_patcher_features()
        if model_override is None:
            model_override = self.get_clone_model_override()

        n = VmmModelPatcherDynamic(
            model_override[0],
            self.load_device,
            self.offload_device,
            self.model_size(),
            weight_inplace_update=self.weight_inplace_update,
            fast_disk=self.fast_disk,
            _shared_pool=self.vmm_pool,
            _shared_vbar=self.vbar,
            _shared_refcount=self._pool_refcount,
            _shared_refcount_lock=self._pool_refcount_lock,
            _shared_prev_dynamic_vbar=self._shared_prev_dynamic_vbar,
            _shared_non_slab_loaded_bytes=self._shared_non_slab_loaded_bytes,
            **self._vmm_init_kwargs,
        )
        n.patches = {k: v[:] for k, v in self.patches.items()}
        n.patches_uuid = self.patches_uuid
        n.object_patches = self.object_patches.copy()
        n.weight_wrapper_patches = self.weight_wrapper_patches.copy()
        import comfy.utils

        n.model_options = comfy.utils.deepcopy_list_dict(self.model_options)
        n.parent = self
        n.force_cast_weights = self.force_cast_weights
        n.backup, n.backup_buffers, n.object_patches_backup, n.pinned = model_override[1]
        n.attachments = {}
        for k, v in self.attachments.items():
            n.attachments[k] = v.on_model_patcher_clone() if hasattr(v, "on_model_patcher_clone") else v
        for k, c in self.additional_models.items():
            n.additional_models[k] = [x.clone() for x in c]
        for k, c in self.callbacks.items():
            n.callbacks[k] = {k1: c1.copy() for k1, c1 in c.items()}
        for k, c in self.wrappers.items():
            n.wrappers[k] = {k1: c1.copy() for k1, c1 in c.items()}
        n.is_injected = self.is_injected
        n.skip_injection = self.skip_injection
        n.is_clip = self.is_clip
        n.hook_mode = self.hook_mode
        n.cached_patcher_init = self.cached_patcher_init
        n.is_multigpu_base_clone = self.is_multigpu_base_clone
        n.clone_base_uuid = self.clone_base_uuid
        for callback in self.get_all_callbacks(CallbacksMP.ON_CLONE):
            callback(self, n)
        return n

    # ---- ComfyUI ModelPatcher / ModelPatcherDynamic / LoadedModel / ModelVBAR contract ----

    def _vbar_get(self, create: bool = False) -> Optional[SlabModelVBAR]:
        return self.model.dynamic_vbars.get(self.load_device, self.vbar)

    def is_dynamic(self) -> bool:
        return True

    def model_size(self) -> int:
        return self.size

    def loaded_size(self) -> int:
        return self.vbar.loaded_size() + int(self._non_slab_loaded_bytes)

    def current_loaded_device(self) -> torch.device:
        return self.load_device if self.loaded_size() > 0 else self.offload_device

    def lowvram_patch_counter(self) -> int:
        return 0

    def model_dtype(self) -> torch.dtype:
        return super().model_dtype()

    def model_patches_models(self) -> list[Any]:
        return super().model_patches_models()

    def model_patches_to(self, device: Any) -> None:
        return super().model_patches_to(device)

    def _mapped_bytes_safe(self) -> int:
        if self.vmm_pool is not None:
            return int(self.vmm_pool.mapped_bytes)
        return int(self.vbar.loaded_size())

    def fault_and_pin(
        self,
        offset_bytes: int = 0,
        size_bytes: Optional[int] = None,
    ) -> tuple[Any, bool]:
        """Fault & pin ``[offset_bytes, offset_bytes + size_bytes)`` before CUDA-graph replay.

        Returns ``(signature, was_reloaded)`` where ``was_reloaded`` is ``True`` if
        ``vbar_signature_compare`` detected a mid-forward eviction since the prior step.
        """
        nbytes = self.size - int(offset_bytes) if size_bytes is None else int(size_bytes)
        key = (int(offset_bytes), nbytes)
        prev_sig = self._step_signatures.get(key)
        sig = self.vbar.fault(self.vbar.base_addr + int(offset_bytes), nbytes)
        if sig is None:
            raise _OOM_EXCEPTION(
                f"SlabModelVBAR fault OOM for range [{offset_bytes}, {offset_bytes + nbytes})"
            )
        reloaded = prev_sig is not None and not vbar_signature_compare(prev_sig, sig)
        if reloaded:
            self.mid_forward_reload_count += 1
        if key not in self._step_signatures and len(self._step_signatures) >= self._max_step_signatures:
            self._step_signatures.pop(next(iter(self._step_signatures)))
        self._step_signatures[key] = sig
        mapped = self._mapped_bytes_safe()
        self.model.model_loaded_weight_memory = mapped + int(self._non_slab_loaded_bytes)
        return sig, reloaded

    def unpin_range(self, offset_bytes: int = 0, size_bytes: Optional[int] = None) -> None:
        nbytes = self.size - int(offset_bytes) if size_bytes is None else int(size_bytes)
        self.vbar.unpin(self.vbar.base_addr + int(offset_bytes), nbytes)

    @contextlib.contextmanager
    def pinned_graph_step(
        self,
        offset_bytes: int = 0,
        size_bytes: Optional[int] = None,
    ) -> Iterator[tuple[Any, bool]]:
        """Pin active VBAR range across a CUDA-graph step with guaranteed unpin on exit/interrupt.

        The step runs inside :meth:`SlabModelVBAR.forward_scope`, so cooperative reclaim is
        refused / deferred for its duration (never on the token critical path).
        """
        with self.vbar.forward_scope():
            sig, reloaded = self.fault_and_pin(offset_bytes=offset_bytes, size_bytes=size_bytes)
            try:
                yield sig, reloaded
            finally:
                if not self.vbar._closed:
                    try:
                        self.unpin_range(offset_bytes=offset_bytes, size_bytes=size_bytes)
                    except Exception:
                        logger.warning("pinned_graph_step unpin_range failed", exc_info=True)

    # ---- Cooperative VRAM lend / reclaim ----

    @property
    def compression_type(self) -> int:
        if self.vmm_pool is None:
            return CU_MEM_ALLOCATION_COMP_NONE
        return int(self.vmm_pool.compression_type)

    @property
    def compression_reason(self) -> str:
        if self.vmm_pool is None:
            return COMPRESSION_REASON_NOT_REQUESTED
        return str(self.vmm_pool.compression_reason)

    def lend_vram(self, nbytes: int) -> int:
        lent = self.vbar.lend_vram(nbytes)
        self.model.model_loaded_weight_memory = self._mapped_bytes_safe() + int(self._non_slab_loaded_bytes)
        return lent

    def reclaim_vram(self) -> int:
        reclaimed = self.vbar.reclaim_vram()
        self.model.model_loaded_weight_memory = self._mapped_bytes_safe() + int(self._non_slab_loaded_bytes)
        return reclaimed

    def schedule_reclaim(self, scheduler: Optional[Callable[[Callable[[], int]], Any]] = None) -> None:
        self.vbar.schedule_reclaim(scheduler)

    def run_pending_reclaim(self) -> int:
        reclaimed = self.vbar.run_pending_reclaim()
        self.model.model_loaded_weight_memory = self._mapped_bytes_safe() + int(self._non_slab_loaded_bytes)
        return reclaimed

    def _is_tensor_slab_bound(self, t: torch.Tensor) -> bool:
        """Return True iff ``t``'s storage address lies inside the VMM slab VA range."""
        if t.device.type == "meta" or t.numel() == 0:
            return False
        ptr = int(t.data_ptr())
        pool = getattr(self, "vmm_pool", None)
        if pool is not None:
            if pool.va_base != 0 and pool.va_base <= ptr < (pool.va_base + pool.total_bytes):
                return True
            if pool._cpu_sim_buf is not None and t.device.type == "cpu":
                try:
                    sim_base = ctypes.addressof(ctypes.c_char.from_buffer(pool._cpu_sim_buf))
                    if sim_base <= ptr < (sim_base + pool.total_bytes):
                        return True
                except Exception:
                    pass
        vbar = getattr(self, "vbar", None)
        if vbar is not None and vbar.base_addr != 0:
            if vbar.base_addr <= ptr < (vbar.base_addr + vbar.max_size):
                return True
        return False

    def _collect_non_slab_tensors(self) -> tuple[list[torch.Tensor], bool]:
        """Return ``(non_slab_tensors, has_any_slab_bound_tensor)`` for ``self.model``."""
        model = getattr(self, "model", None)
        if not isinstance(model, torch.nn.Module):
            return [], False
        non_slab: list[torch.Tensor] = []
        has_slab_bound = False
        seen_ids: set[int] = set()
        for t in list(model.parameters()) + list(model.buffers()):
            if id(t) in seen_ids:
                continue
            seen_ids.add(id(t))
            if t.device.type == "meta":
                continue
            if self._is_tensor_slab_bound(t):
                has_slab_bound = True
            else:
                non_slab.append(t)
        return non_slab, has_slab_bound

    @staticmethod
    def _non_slab_tensor_bytes(tensors: list[torch.Tensor]) -> int:
        seen_ids: set[int] = set()
        total = 0
        for t in tensors:
            tid = id(t)
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            total += int(t.numel()) * int(t.element_size())
        return total

    def _can_move_non_slab_to(self, target_dev: torch.device) -> bool:
        pool = getattr(self, "vmm_pool", None)
        if target_dev.type == "cuda" and (
            not torch.cuda.is_available()
            or (pool is not None and pool._injected_driver)
        ):
            return False
        return True

    def _move_non_slab_weights(
        self, target_device: torch.device, *, force: bool = False
    ) -> tuple[bool, int]:
        """Move non-slab parameters/buffers on ``self.model`` to ``target_device``.

        Returns ``(moved_or_already_on_target, non_slab_bytes)``.
        """
        model = getattr(self, "model", None)
        if not isinstance(model, torch.nn.Module):
            return False, 0
        non_slab, has_slab_bound = self._collect_non_slab_tensors()
        if not non_slab:
            return False, 0
        target_dev = _resolve_explicit_device(target_device)
        if not self._can_move_non_slab_to(target_dev):
            return False, 0
        nbytes = self._non_slab_tensor_bytes(non_slab)
        needs_move = force or any(t.device != target_dev for t in non_slab)
        if needs_move:
            param_orig: list[tuple[torch.nn.Module, str, torch.device]] = []
            buf_orig: list[tuple[torch.nn.Module, str, torch.device]] = []
            for mod in model.modules():
                for pname, param in list(mod._parameters.items()):
                    if param is not None and param.device.type != "meta" and not self._is_tensor_slab_bound(param):
                        param_orig.append((mod, pname, param.device))
                for bname, buf in list(mod._buffers.items()):
                    if buf is not None and buf.device.type != "meta" and not self._is_tensor_slab_bound(buf):
                        buf_orig.append((mod, bname, buf.device))
            try:
                if not has_slab_bound:
                    model.to(target_dev)
                else:
                    # Preserve slab-bound parameter/buffer VA bindings; move only non-slab tensors.
                    for mod in model.modules():
                        for pname, param in list(mod._parameters.items()):
                            if param is not None and param.device.type != "meta" and not self._is_tensor_slab_bound(param):
                                if param.device != target_dev:
                                    param.data = param.data.to(target_dev)
                        for bname, buf in list(mod._buffers.items()):
                            if buf is not None and buf.device.type != "meta" and not self._is_tensor_slab_bound(buf):
                                if buf.device != target_dev:
                                    mod._buffers[bname] = buf.to(target_dev)
            except BaseException:
                # Roll back any non-slab tensors that already moved before the failure/OOM.
                for mod, pname, orig_dev in param_orig:
                    cur = mod._parameters.get(pname)
                    if cur is not None and cur.device.type != "meta" and cur.device != orig_dev:
                        try:
                            cur.data = cur.data.to(orig_dev)
                        except Exception:
                            logger.warning(
                                "Failed to roll back parameter %s to %s after move failure",
                                pname,
                                orig_dev,
                                exc_info=True,
                            )
                for mod, bname, orig_dev in buf_orig:
                    cur = mod._buffers.get(bname)
                    if cur is not None and cur.device.type != "meta" and cur.device != orig_dev:
                        try:
                            mod._buffers[bname] = cur.to(orig_dev)
                        except Exception:
                            logger.warning(
                                "Failed to roll back buffer %s to %s after move failure",
                                bname,
                                orig_dev,
                                exc_info=True,
                            )
                if self.load_device != self.offload_device:
                    actual_res = self._actual_non_slab_resident_bytes()
                    if target_dev == self.load_device or actual_res > 0:
                        self._non_slab_loaded_bytes = actual_res
                        model.model_loaded_weight_memory = self._mapped_bytes_safe() + int(
                            self._non_slab_loaded_bytes
                        )
                raise
        return True, nbytes

    def _actual_non_slab_resident_bytes(self) -> int:
        """Return total bytes of non-slab parameters/buffers currently resident on ``self.load_device``."""
        if self.load_device == self.offload_device:
            return 0
        non_slab, _ = self._collect_non_slab_tensors()
        if not non_slab:
            return 0
        resident = [t for t in non_slab if t.device == self.load_device]
        return self._non_slab_tensor_bytes(resident)

    @property
    def _non_slab_loaded_bytes(self) -> int:
        shared = getattr(self, "_shared_non_slab_loaded_bytes", None)
        return int(shared[0]) if shared else 0

    @_non_slab_loaded_bytes.setter
    def _non_slab_loaded_bytes(self, value: int) -> None:
        shared = getattr(self, "_shared_non_slab_loaded_bytes", None)
        if shared is not None:
            shared[0] = max(0, int(value))

    def _offload_non_slab_weights(self, target_device: Optional[torch.device] = None) -> int:
        """Offload non-slab weights back to ``offload_device`` and update ``_non_slab_loaded_bytes``."""
        actual_resident = self._actual_non_slab_resident_bytes()
        prev = max(int(self._non_slab_loaded_bytes), actual_resident)
        if prev <= 0:
            return 0
        off_dev = _resolve_explicit_device(target_device) if target_device is not None else self.offload_device
        self._move_non_slab_weights(off_dev, force=(off_dev != self.load_device))
        remaining = self._actual_non_slab_resident_bytes()
        self._non_slab_loaded_bytes = remaining
        return max(0, prev - remaining)

    def _maybe_load_non_slab_weights(
        self,
        *,
        unbounded: bool,
        remaining_budget: Optional[int],
    ) -> int:
        """Load ordinary non-slab weights onto ``self.load_device`` when budget allows."""
        if self.load_device == self.offload_device:
            return 0
        target_dev = _resolve_explicit_device(self.load_device)
        if not self._can_move_non_slab_to(target_dev):
            return 0
        non_slab, _ = self._collect_non_slab_tensors()
        if not non_slab:
            return 0
        actual_resident = self._actual_non_slab_resident_bytes()
        unmoved = [t for t in non_slab if t.device != target_dev]
        unmoved_bytes = self._non_slab_tensor_bytes(unmoved)
        if unmoved_bytes == 0:
            self._non_slab_loaded_bytes = actual_resident
            return 0
        if not unbounded and unmoved_bytes > 0 and (remaining_budget is None or remaining_budget < unmoved_bytes):
            raise _OOM_EXCEPTION(
                f"Ordinary non-slab weights require {unmoved_bytes} bytes on {target_dev}, "
                f"exceeding remaining budget {remaining_budget} bytes"
            )
        ok, moved_bytes = self._move_non_slab_weights(target_dev)
        if not ok:
            return 0
        actual_after = self._actual_non_slab_resident_bytes()
        self._non_slab_loaded_bytes = actual_after if actual_after > 0 else moved_bytes
        return unmoved_bytes

    def _map_slab_within_budget(
        self,
        *,
        unbounded: bool,
        remaining_budget: Optional[int],
    ) -> int:
        """Map VMM slab pages strictly within ``remaining_budget`` (or full slab if ``unbounded``)."""
        if self.vmm_pool is None:
            cur = self.vbar.loaded_size()
            if unbounded:
                target = self.size
            else:
                if remaining_budget is None or remaining_budget <= 0:
                    return 0
                page = max(1, int(self.vbar.page_size))
                fit = (remaining_budget // page) * page
                if fit <= 0:
                    return 0
                target = min(self.size, cur + fit)
            if target <= cur:
                return 0
            self.vbar.set_watermark(target)
            mapped = self.vbar.loaded_size()
            return max(0, mapped - cur)

        with self.vmm_pool._lock:
            mapped_before = self.vmm_pool.mapped_bytes
            if unbounded:
                target = self.size
            else:
                if remaining_budget is None or remaining_budget <= 0:
                    return 0
                fit = 0
                for c in self.vmm_pool._chunks:
                    if c.mapped:
                        continue
                    if fit + c.size_bytes > remaining_budget:
                        break
                    fit += c.size_bytes
                if fit <= 0:
                    return 0
                target = min(self.size, mapped_before + fit)
            if target <= mapped_before:
                return 0
            return self.vmm_pool.map_bytes(target)

    def partially_load(
        self,
        device_to: torch.device,
        extra_memory: int | float = 0,
        force_patch_weights: bool = False,
    ) -> int:
        """Map physical pages onto the exact same reserved VA range."""
        if extra_memory < 0:
            self.partially_unload(self.offload_device, int(-extra_memory), force_patch_weights=force_patch_weights)
            return 0
        self._check_unsupported_patcher_features()
        self.vbar.prioritize()

        unbounded = extra_memory == 0 or (isinstance(extra_memory, float) and math.isinf(extra_memory))
        budget_remaining: Optional[int] = None if unbounded else int(extra_memory)

        non_slab, has_slab_bound = self._collect_non_slab_tensors()
        non_slab_bytes = self._non_slab_tensor_bytes(non_slab)
        has_ordinary_non_slab = bool(non_slab) and self.load_device != self.offload_device

        non_slab_loaded = 0
        if has_ordinary_non_slab:
            non_slab_loaded = self._maybe_load_non_slab_weights(
                unbounded=unbounded,
                remaining_budget=budget_remaining,
            )
            if budget_remaining is not None:
                budget_remaining = max(0, budget_remaining - non_slab_loaded)

        pool = getattr(self, "vmm_pool", None)
        has_slab_backing = pool is not None and (
            pool.reload_fn is not None or pool.backing_file_path is not None
        )
        skip_eager_slab = (
            non_slab_bytes > 0
            and not has_slab_bound
            and not has_slab_backing
        )

        newly_mapped = 0
        if not skip_eager_slab and (unbounded or (budget_remaining is not None and budget_remaining > 0)):
            newly_mapped = self._map_slab_within_budget(
                unbounded=unbounded,
                remaining_budget=budget_remaining,
            )

        mapped = self._mapped_bytes_safe()
        self.model.model_loaded_weight_memory = mapped + self._non_slab_loaded_bytes
        for callback in self.get_all_callbacks(CallbacksMP.ON_LOAD):
            callback(self, device_to, extra_memory, force_patch_weights, unbounded)
        return newly_mapped + non_slab_loaded

    def partially_unload(
        self,
        device_to: Any,
        memory_to_free: int | float = 0,
        force_patch_weights: bool = False,
    ) -> int:
        """Unmap unpinned physical pages from tail chunks while keeping ``va_base`` immutable."""
        cur_slab = self._mapped_bytes_safe()
        cur_non_slab = max(int(self._non_slab_loaded_bytes), self._actual_non_slab_resident_bytes())
        cur_total = cur_slab + cur_non_slab
        full_unload = memory_to_free <= 0 or memory_to_free >= cur_total
        want_free = cur_slab if (memory_to_free <= 0 or memory_to_free >= cur_slab) else int(memory_to_free)
        # Route through self.vbar.free_memory so VBAR._lock -> vmm_pool._lock ordering
        # is synchronized with fault()/unpin() and respect_pins=True is always enforced.
        freed = self.vbar.free_memory(want_free)
        if cur_non_slab > 0 and (full_unload or freed < memory_to_free):
            off_dev = device_to if device_to is not None else self.offload_device
            freed += self._offload_non_slab_weights(off_dev)
        mapped = self._mapped_bytes_safe()
        self.model.model_loaded_weight_memory = mapped + int(self._non_slab_loaded_bytes)
        if (mapped + int(self._non_slab_loaded_bytes)) == 0:
            self.vbar.deprioritize()
        return freed

    def unpatch_model(self, device_to: Optional[torch.device] = None, unpatch_weights: bool = True) -> None:
        if unpatch_weights:
            loaded = max(self.loaded_size(), self._mapped_bytes_safe() + self._actual_non_slab_resident_bytes())
            if loaded > 0:
                self.partially_unload(device_to or self.offload_device, loaded)

    def detach(self, unpatch_all: bool = True) -> Any:
        if unpatch_all:
            self.unpatch_model(self.offload_device, unpatch_weights=True)
        for callback in self.get_all_callbacks(CallbacksMP.ON_DETACH):
            callback(self, unpatch_all)
        return self.model

    # ---- Host RAM pressure hooks ----

    def loaded_ram_size(self) -> int:
        if self._ram_cache is not None:
            return int(self._ram_cache.allocated_bytes)
        return 0

    def pinned_memory_size(self) -> int:
        if self._ram_cache is not None:
            return int(self._ram_cache.pinned_bytes)
        return 0

    def partially_unload_ram(self, ram_to_unload: int | float, subsets: Optional[list[str]] = None) -> int:
        if ram_to_unload > 0:
            for callback in self.get_all_callbacks(CallbacksMP.ON_UNLOAD_RAM):
                callback(self)
        if self._ram_cache is not None:
            target = self._ram_cache.allocated_bytes if ram_to_unload >= 1e18 else int(ram_to_unload)
            return int(self._ram_cache.release_ram(target, free_active=True))
        return 0

    def unpin_all_weights(self) -> None:
        for callback in self.get_all_callbacks(CallbacksMP.ON_UNLOAD_RAM):
            callback(self)
        if self._ram_cache is not None:
            self._ram_cache.release_ram(self._ram_cache.allocated_bytes, free_active=True)

    # ---- Convenience & Lifecycle ----

    @property
    def va_base(self) -> int:
        return self.vbar.base_addr

    def as_tensor(
        self,
        offset_bytes: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        writable: bool = True,
    ) -> torch.Tensor:
        if self.vmm_pool is None:
            raise RuntimeError("as_tensor requires a VmmPool backing")
        return self.vmm_pool.as_tensor(offset_bytes, shape, dtype, writable=writable)

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        model = getattr(self, "model", None)
        dynamic_patchers = getattr(model, "dynamic_patchers", None)
        if isinstance(dynamic_patchers, set) and id(self) in dynamic_patchers:
            dynamic_patchers.discard(id(self))
            if not dynamic_patchers:
                try:
                    self.unpin_all_weights()
                except Exception:
                    logger.warning("unpin_all_weights failed during VmmModelPatcherDynamic.close()", exc_info=True)
        ref_lock = getattr(self, "_pool_refcount_lock", None)
        refcount = getattr(self, "_pool_refcount", None)
        should_destroy = bool(getattr(self, "_pending_final_offload", False))
        if not getattr(self, "_refcount_released", False):
            self._refcount_released = True
            if ref_lock is not None and refcount is not None:
                with ref_lock:
                    refcount[0] -= 1
                    should_destroy = should_destroy or (refcount[0] <= 0)
            else:
                should_destroy = True
        if not should_destroy:
            self._closed = True
            return
        # Mark final cleanup pending immediately on last-ref release so even BaseException
        # (e.g. KeyboardInterrupt during offload) allows a subsequent close() to retry cleanup.
        self._pending_final_offload = True
        offload_failed = False
        try:
            self._offload_non_slab_weights(self.offload_device)
        except Exception:
            offload_failed = True
            logger.warning("Failed to offload non-slab weights during VmmModelPatcherDynamic.close()", exc_info=True)
        remaining_non_slab = self._actual_non_slab_resident_bytes()
        if offload_failed:
            remaining_non_slab = max(remaining_non_slab, int(self._non_slab_loaded_bytes))
            self._non_slab_loaded_bytes = remaining_non_slab
        elif remaining_non_slab > 0:
            self._non_slab_loaded_bytes = remaining_non_slab
        vbar = getattr(self, "vbar", None)
        if vbar is not None:
            vbar.close()
        if model is not None and hasattr(model, "dynamic_vbars"):
            if model.dynamic_vbars.get(self.load_device) is vbar:
                prev_info = getattr(self, "_shared_prev_dynamic_vbar", None)
                prev_vbar = (
                    prev_info[1]()
                    if (prev_info and prev_info[0] and callable(prev_info[1]))
                    else None
                )
                if prev_vbar is not None and not getattr(prev_vbar, "_closed", False):
                    model.dynamic_vbars[self.load_device] = prev_vbar
                else:
                    model.dynamic_vbars.pop(self.load_device, None)
        pool = getattr(self, "vmm_pool", None)
        if pool is not None:
            pool.destroy()
        mapped_after = self._mapped_bytes_safe()
        if offload_failed or remaining_non_slab > 0:
            self._pending_final_offload = True
            self._closed = False
            if model is not None:
                model.model_loaded_weight_memory = mapped_after + remaining_non_slab
        else:
            self._pending_final_offload = False
            self._closed = True
            if model is not None:
                model.model_loaded_weight_memory = mapped_after

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
# ---------------------------------------------------------------------------
# 2-Hit Admission (Shadow-ARC) Fixed-VA Expert Slab Cache Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpertSlabSlot:
    """Immutable fixed-VA descriptor for one resident MoE expert slab slot."""

    slot_idx: int
    offset_bytes: int
    size_bytes: int
    va_addr: int


@dataclass(frozen=True)
class ExpertAccessResult:
    """Outcome of accessing an expert in :class:`ShadowArcExpertSlabCache`."""

    expert_key: Any
    hit: bool
    admitted: bool
    bypassed: bool
    slot: Optional[ExpertSlabSlot]
    evicted_key: Optional[Any] = None
    ghost_origin: Optional[str] = None  # "B1" | "B2" | None


@dataclass(frozen=True)
class ShadowArcStats:
    """Snapshot of :class:`ShadowArcExpertSlabCache` residency & admission counters."""

    num_slots: int
    slot_bytes: int
    resident_slots: int
    pinned_slots: int
    t1_len: int
    t2_len: int
    b1_len: int
    b2_len: int
    p_target: int
    hits: int
    misses: int
    bypass_count: int
    admissions: int
    evictions: int
    b1_hits: int
    b2_hits: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return 0.0 if total == 0 else float(self.hits) / float(total)


class ShadowArcExpertSlabCache:
    """2-hit admission (Shadow-ARC) fixed-VA expert slab cache controller.

    Designed for VRAM-constrained GPUs (e.g. 8 GB class GPUs running ``>= W4``
    quantized MoE models with abundant host RAM):

    - **Fixed-VA slot table**: ``num_slots`` slots of ``slot_bytes`` sit at
      immutable virtual addresses (``base_va + i * slot_bytes``) so CUDA graphs
      and indirect expert-pointer tables never observe VA churn.
    - **2-hit admission (scan-resistant)**: cold 1-hit experts are recorded in
      the ``B1`` shadow ghost directory and served via host-RAM bypass without
      evicting hot resident experts. Only on a 2nd reference (a hit in ``B1``
      or ``B2``) is an expert admitted into a fixed-VA resident slot.
    - **Adaptive recency/frequency balance (ARC)**: adjusts target split ``p``
      between ``T1`` (recency) and ``T2`` (frequency) on ``B1`` / ``B2`` shadow
      hits, while respecting active slot pins during replacement.
    """

    def __init__(
        self,
        num_slots: int,
        slot_bytes: int,
        *,
        base_va: int = 0x100000000,
        ghost_capacity: Optional[int] = None,
        two_hit_admission: bool = True,
        vmm_pool: Optional[VmmPool] = None,
        load_fn: Optional[Callable[[Any, ExpertSlabSlot], Any]] = None,
    ) -> None:
        if isinstance(num_slots, bool) or int(num_slots) <= 0:
            raise ValueError(f"num_slots must be a positive int, got {num_slots!r}")
        if isinstance(slot_bytes, bool) or int(slot_bytes) <= 0:
            raise ValueError(f"slot_bytes must be a positive int, got {slot_bytes!r}")
        self.num_slots: int = int(num_slots)
        self.slot_bytes: int = int(slot_bytes)
        self.vmm_pool: Optional[VmmPool] = vmm_pool
        self._load_fn: Optional[Callable[[Any, ExpertSlabSlot], Any]] = load_fn
        if vmm_pool is not None:
            needed = self.num_slots * self.slot_bytes
            if vmm_pool.total_bytes < needed:
                raise ValueError(
                    f"VmmPool total_bytes ({vmm_pool.total_bytes}) < required slab bytes ({needed})"
                )
            eff_base = int(vmm_pool.va_base)
        else:
            eff_base = int(base_va)
        self.base_va: int = eff_base
        self.ghost_capacity: int = (
            max(self.num_slots, int(ghost_capacity))
            if ghost_capacity is not None
            else self.num_slots * 2
        )
        self.two_hit_admission: bool = bool(two_hit_admission)

        self._lock = threading.RLock()
        self._slots: tuple[ExpertSlabSlot, ...] = tuple(
            ExpertSlabSlot(
                slot_idx=i,
                offset_bytes=i * self.slot_bytes,
                size_bytes=self.slot_bytes,
                va_addr=self.base_va + i * self.slot_bytes,
            )
            for i in range(self.num_slots)
        )
        self._free_slots: list[int] = list(range(self.num_slots - 1, -1, -1))
        self._t1: OrderedDict[Any, int] = OrderedDict()
        self._t2: OrderedDict[Any, int] = OrderedDict()
        self._b1: OrderedDict[Any, None] = OrderedDict()
        self._b2: OrderedDict[Any, None] = OrderedDict()
        self._pin_counts: dict[Any, int] = {}
        self._phys_pin_counts: dict[Any, int] = {}
        self._slot_generations: dict[int, tuple[int, ...]] = {}
        self._p: int = 0

        self._hits: int = 0
        self._misses: int = 0
        self._bypass_count: int = 0
        self._admissions: int = 0
        self._evictions: int = 0
        self._b1_hits: int = 0
        self._b2_hits: int = 0
        self._stale_invalidations: int = 0

        self._pageout_listener: Optional[Callable[[int, int], Any]] = None
        if self.vmm_pool is not None:
            cache_ref = weakref.ref(self)

            def _on_pageout(offset_bytes: int, size_bytes: int) -> None:
                c = cache_ref()
                if c is not None:
                    c._on_vmm_pageout(offset_bytes, size_bytes)

            self._pageout_listener = _on_pageout
            self.vmm_pool.add_pageout_listener(_on_pageout)

    @property
    def total_slab_bytes(self) -> int:
        return self.num_slots * self.slot_bytes

    def slot_descriptor(self, slot_idx: int) -> ExpertSlabSlot:
        return self._slots[int(slot_idx)]

    def slot_generation(self, slot_idx: int) -> Optional[tuple[int, ...]]:
        with self._lock:
            return self._slot_generations.get(int(slot_idx))

    def _is_slot_physically_valid_locked(self, slot_idx: int) -> bool:
        if self.vmm_pool is None:
            return True
        expected = self._slot_generations.get(slot_idx)
        if expected is None:
            return False
        slot = self._slots[slot_idx]
        cur = self.vmm_pool.range_residency_signature(slot.offset_bytes, slot.size_bytes)
        return cur is not None and cur == expected

    def _release_phys_pins_locked(self, expert_key: Any, slot_idx: int) -> None:
        phys_n = self._phys_pin_counts.pop(expert_key, 0)
        if phys_n > 0 and self.vmm_pool is not None:
            slot = self._slots[slot_idx]
            for _ in range(phys_n):
                self.vmm_pool.unpin_range(slot.offset_bytes, slot.size_bytes)

    def _invalidate_key_locked(self, expert_key: Any, *, to_ghost: bool = True) -> bool:
        slot_idx = self._t1.pop(expert_key, None)
        from_t2 = False
        if slot_idx is None:
            slot_idx = self._t2.pop(expert_key, None)
            from_t2 = slot_idx is not None
        if slot_idx is None:
            return False
        self._pin_counts.pop(expert_key, None)
        self._release_phys_pins_locked(expert_key, slot_idx)
        self._slot_generations.pop(slot_idx, None)
        if slot_idx not in self._free_slots:
            self._free_slots.append(slot_idx)
        if to_ghost:
            ghost = self._b2 if from_t2 else self._b1
            ghost[expert_key] = None
            ghost.move_to_end(expert_key)
            self._trim_ghosts_locked()
        self._stale_invalidations += 1
        return True

    def _on_vmm_pageout(self, offset_bytes: int, size_bytes: int) -> None:
        """Invalidate any resident logical slot whose VA range overlaps an evicted VMM chunk."""
        end = int(offset_bytes) + int(size_bytes)
        with self._lock:
            to_invalidate: list[Any] = []
            for queue in (self._t1, self._t2):
                for key, slot_idx in list(queue.items()):
                    slot = self._slots[slot_idx]
                    s_end = slot.offset_bytes + slot.size_bytes
                    if s_end > offset_bytes and slot.offset_bytes < end:
                        to_invalidate.append(key)
            for key in to_invalidate:
                self._invalidate_key_locked(key, to_ghost=True)

    def lookup(self, expert_key: Any) -> Optional[ExpertSlabSlot]:
        """Non-mutating lookup returning the fixed-VA slot if physically resident, else ``None``."""
        with self._lock:
            idx = self._t2.get(expert_key)
            if idx is None:
                idx = self._t1.get(expert_key)
            if idx is None:
                return None
            if not self._is_slot_physically_valid_locked(idx):
                self._invalidate_key_locked(expert_key, to_ghost=True)
                return None
            return self._slots[idx]

    def pin(self, expert_key: Any) -> bool:
        """Pin a resident expert both logically and physically in ``vmm_pool``."""
        with self._lock:
            slot_idx = self._t2.get(expert_key)
            if slot_idx is None:
                slot_idx = self._t1.get(expert_key)
            if slot_idx is None:
                return False
            if self.vmm_pool is not None:
                slot = self._slots[slot_idx]
                expected = self._slot_generations.get(slot_idx)
                sig = self.vmm_pool.pin_range(
                    slot.offset_bytes,
                    slot.size_bytes,
                    fault_if_unmapped=False,
                )
                if sig is None or expected is None or sig != expected:
                    if sig is not None:
                        self.vmm_pool.unpin_range(slot.offset_bytes, slot.size_bytes)
                    self._invalidate_key_locked(expert_key, to_ghost=True)
                    return False
                self._phys_pin_counts[expert_key] = self._phys_pin_counts.get(expert_key, 0) + 1
            self._pin_counts[expert_key] = self._pin_counts.get(expert_key, 0) + 1
            return True

    def unpin(self, expert_key: Any) -> None:
        with self._lock:
            cur = self._pin_counts.get(expert_key, 0)
            if cur <= 1:
                self._pin_counts.pop(expert_key, None)
            else:
                self._pin_counts[expert_key] = cur - 1
            if self.vmm_pool is not None:
                phys_cur = self._phys_pin_counts.get(expert_key, 0)
                if phys_cur > 0:
                    slot_idx = self._t2.get(expert_key)
                    if slot_idx is None:
                        slot_idx = self._t1.get(expert_key)
                    if phys_cur <= 1:
                        self._phys_pin_counts.pop(expert_key, None)
                    else:
                        self._phys_pin_counts[expert_key] = phys_cur - 1
                    if slot_idx is not None:
                        slot = self._slots[slot_idx]
                        self.vmm_pool.unpin_range(slot.offset_bytes, slot.size_bytes)

    @contextlib.contextmanager
    def pin_scope(self, expert_keys: Sequence[Any]):
        pinned: list[Any] = []
        try:
            for k in expert_keys:
                if self.pin(k):
                    pinned.append(k)
            yield pinned
        finally:
            for k in reversed(pinned):
                self.unpin(k)

    def _trim_ghosts_locked(self) -> None:
        while len(self._b1) > self.ghost_capacity:
            self._b1.popitem(last=False)
        while len(self._b2) > self.ghost_capacity:
            self._b2.popitem(last=False)

    def _pop_unpinned_lru_locked(self, queue: OrderedDict[Any, int]) -> Optional[tuple[Any, int]]:
        for k in list(queue.keys()):
            if self._pin_counts.get(k, 0) == 0:
                slot_idx = queue.pop(k)
                self._slot_generations.pop(slot_idx, None)
                return k, slot_idx
        return None

    def _replace_locked(self, *, in_b2: bool) -> Optional[tuple[Any, int]]:
        """Select and evict one unpinned victim slot according to ARC target ``p``."""
        prefer_t1 = len(self._t1) > 0 and (
            len(self._t1) > self._p or (in_b2 and len(self._t1) == self._p)
        )
        if prefer_t1:
            victim = self._pop_unpinned_lru_locked(self._t1)
            if victim is not None:
                vk, vslot = victim
                self._b1[vk] = None
                self._b1.move_to_end(vk)
                self._evictions += 1
                self._trim_ghosts_locked()
                return vk, vslot
            victim = self._pop_unpinned_lru_locked(self._t2)
            if victim is not None:
                vk, vslot = victim
                self._b2[vk] = None
                self._b2.move_to_end(vk)
                self._evictions += 1
                self._trim_ghosts_locked()
                return vk, vslot
            return None

        victim = self._pop_unpinned_lru_locked(self._t2)
        if victim is not None:
            vk, vslot = victim
            self._b2[vk] = None
            self._b2.move_to_end(vk)
            self._evictions += 1
            self._trim_ghosts_locked()
            return vk, vslot
        victim = self._pop_unpinned_lru_locked(self._t1)
        if victim is not None:
            vk, vslot = victim
            self._b1[vk] = None
            self._b1.move_to_end(vk)
            self._evictions += 1
            self._trim_ghosts_locked()
            return vk, vslot
        return None

    def _admit_into_slot_locked(
        self,
        expert_key: Any,
        *,
        target_queue: OrderedDict[Any, int],
        in_b2: bool,
        ghost_origin: Optional[str],
        load_fn: Optional[Callable[[Any, ExpertSlabSlot], Any]] = None,
        pin: bool = False,
    ) -> ExpertAccessResult:
        evicted_key: Optional[Any] = None
        if self._free_slots:
            slot_idx = self._free_slots.pop()
        else:
            replaced = self._replace_locked(in_b2=in_b2)
            if replaced is None:
                self._bypass_count += 1
                return ExpertAccessResult(
                    expert_key=expert_key,
                    hit=False,
                    admitted=False,
                    bypassed=True,
                    slot=None,
                    evicted_key=None,
                    ghost_origin=ghost_origin,
                )
            evicted_key, slot_idx = replaced

        slot = self._slots[slot_idx]
        eff_load_fn = load_fn if load_fn is not None else self._load_fn
        phys_pinned = False
        gen: Optional[tuple[int, ...]] = None
        try:
            if self.vmm_pool is not None:
                gen = self.vmm_pool.pin_range(
                    slot.offset_bytes,
                    slot.size_bytes,
                    fault_if_unmapped=True,
                )
                if gen is None:
                    raise RuntimeError(f"Failed to fault/pin VMM pages for expert slot {slot_idx}")
                phys_pinned = True
            if eff_load_fn is not None:
                eff_load_fn(expert_key, slot)
            if self.vmm_pool is not None:
                gen = self.vmm_pool.range_residency_signature(slot.offset_bytes, slot.size_bytes)
                if gen is None:
                    raise RuntimeError(f"VMM slot {slot_idx} lost physical residency during transfer")
                self._slot_generations[slot_idx] = gen
        except BaseException:
            if phys_pinned and self.vmm_pool is not None:
                self.vmm_pool.unpin_range(slot.offset_bytes, slot.size_bytes)
            self._slot_generations.pop(slot_idx, None)
            if slot_idx not in self._free_slots:
                self._free_slots.append(slot_idx)
            raise

        # Publish logical residency ONLY after physical pages are resident and transfer completed.
        target_queue[expert_key] = slot_idx
        target_queue.move_to_end(expert_key)
        self._admissions += 1
        if pin:
            self._pin_counts[expert_key] = self._pin_counts.get(expert_key, 0) + 1
            if phys_pinned:
                self._phys_pin_counts[expert_key] = self._phys_pin_counts.get(expert_key, 0) + 1
        elif phys_pinned and self.vmm_pool is not None:
            self.vmm_pool.unpin_range(slot.offset_bytes, slot.size_bytes)

        return ExpertAccessResult(
            expert_key=expert_key,
            hit=False,
            admitted=True,
            bypassed=False,
            slot=slot,
            evicted_key=evicted_key,
            ghost_origin=ghost_origin,
        )

    def access(
        self,
        expert_key: Any,
        *,
        load_fn: Optional[Callable[[Any, ExpertSlabSlot], Any]] = None,
        pin: bool = False,
    ) -> ExpertAccessResult:
        """Record an expert access, returning its fixed-VA slot or bypass decision."""
        with self._lock:
            if expert_key in self._t1:
                slot_idx = self._t1[expert_key]
                if self._is_slot_physically_valid_locked(slot_idx):
                    self._t1.pop(expert_key)
                    self._t2[expert_key] = slot_idx
                    self._t2.move_to_end(expert_key)
                    if not pin or self.pin(expert_key):
                        self._hits += 1
                        return ExpertAccessResult(
                            expert_key=expert_key,
                            hit=True,
                            admitted=False,
                            bypassed=False,
                            slot=self._slots[slot_idx],
                        )
                else:
                    self._invalidate_key_locked(expert_key, to_ghost=True)

            if expert_key in self._t2:
                slot_idx = self._t2[expert_key]
                if self._is_slot_physically_valid_locked(slot_idx):
                    self._t2.move_to_end(expert_key)
                    if not pin or self.pin(expert_key):
                        self._hits += 1
                        return ExpertAccessResult(
                            expert_key=expert_key,
                            hit=True,
                            admitted=False,
                            bypassed=False,
                            slot=self._slots[slot_idx],
                        )
                else:
                    self._invalidate_key_locked(expert_key, to_ghost=True)

            self._misses += 1

            if expert_key in self._b1:
                self._b1_hits += 1
                delta = max(1, len(self._b2) // max(1, len(self._b1)))
                self._p = min(self.num_slots, self._p + delta)
                self._b1.pop(expert_key, None)
                return self._admit_into_slot_locked(
                    expert_key,
                    target_queue=self._t2,
                    in_b2=False,
                    ghost_origin="B1",
                    load_fn=load_fn,
                    pin=pin,
                )

            if expert_key in self._b2:
                self._b2_hits += 1
                delta = max(1, len(self._b1) // max(1, len(self._b2)))
                self._p = max(0, self._p - delta)
                self._b2.pop(expert_key, None)
                return self._admit_into_slot_locked(
                    expert_key,
                    target_queue=self._t2,
                    in_b2=True,
                    ghost_origin="B2",
                    load_fn=load_fn,
                    pin=pin,
                )

            if self.two_hit_admission:
                self._b1[expert_key] = None
                self._b1.move_to_end(expert_key)
                self._trim_ghosts_locked()
                self._bypass_count += 1
                return ExpertAccessResult(
                    expert_key=expert_key,
                    hit=False,
                    admitted=False,
                    bypassed=True,
                    slot=None,
                    evicted_key=None,
                    ghost_origin=None,
                )

            return self._admit_into_slot_locked(
                expert_key,
                target_queue=self._t1,
                in_b2=False,
                ghost_origin=None,
                load_fn=load_fn,
                pin=pin,
            )

    def evict_unpinned_detailed(
        self,
        max_slots: Optional[int] = None,
        *,
        unmap_vmm: bool = False,
    ) -> dict[str, int]:
        """Cooperatively evict unpinned logical slots and report logical vs physical freed bytes separately."""
        with self._lock:
            limit = self.num_slots if max_slots is None else max(0, int(max_slots))
            evicted = 0
            while evicted < limit:
                victim = self._pop_unpinned_lru_locked(self._t1)
                if victim is not None:
                    vk, vslot = victim
                    self._b1[vk] = None
                    self._b1.move_to_end(vk)
                    self._free_slots.append(vslot)
                    self._evictions += 1
                    evicted += 1
                    continue
                victim = self._pop_unpinned_lru_locked(self._t2)
                if victim is not None:
                    vk, vslot = victim
                    self._b2[vk] = None
                    self._b2.move_to_end(vk)
                    self._free_slots.append(vslot)
                    self._evictions += 1
                    evicted += 1
                    continue
                break
            self._trim_ghosts_locked()
            logical_bytes = evicted * self.slot_bytes
            pool = self.vmm_pool

        if pool is None:
            physical_freed = logical_bytes
        elif unmap_vmm and logical_bytes > 0:
            physical_freed = int(pool.unmap_bytes(logical_bytes, save_shadow=False, respect_pins=True))
        else:
            physical_freed = 0
        return {
            "logical_slots_evicted": evicted,
            "logical_bytes_evicted": logical_bytes,
            "physical_bytes_freed": physical_freed,
        }

    def evict_unpinned(self, max_slots: Optional[int] = None, *, unmap_vmm: bool = False) -> int:
        """Cooperatively evict up to ``max_slots`` unpinned slots, returning physically reclaimed bytes."""
        return self.evict_unpinned_detailed(max_slots=max_slots, unmap_vmm=unmap_vmm)["physical_bytes_freed"]

    def clear(self) -> int:
        """Clear all resident and shadow entries (releases physical pins and resets slots to free)."""
        with self._lock:
            freed = (len(self._t1) + len(self._t2)) * self.slot_bytes
            if self.vmm_pool is not None:
                for key, slot_idx in list(self._t1.items()) + list(self._t2.items()):
                    self._release_phys_pins_locked(key, slot_idx)
            self._t1.clear()
            self._t2.clear()
            self._b1.clear()
            self._b2.clear()
            self._pin_counts.clear()
            self._phys_pin_counts.clear()
            self._slot_generations.clear()
            self._free_slots = list(range(self.num_slots - 1, -1, -1))
            self._p = 0
            return freed

    def stats(self) -> ShadowArcStats:
        with self._lock:
            return ShadowArcStats(
                num_slots=self.num_slots,
                slot_bytes=self.slot_bytes,
                resident_slots=len(self._t1) + len(self._t2),
                pinned_slots=sum(1 for c in self._pin_counts.values() if c > 0),
                t1_len=len(self._t1),
                t2_len=len(self._t2),
                b1_len=len(self._b1),
                b2_len=len(self._b2),
                p_target=self._p,
                hits=self._hits,
                misses=self._misses,
                bypass_count=self._bypass_count,
                admissions=self._admissions,
                evictions=self._evictions,
                b1_hits=self._b1_hits,
                b2_hits=self._b2_hits,
            )
