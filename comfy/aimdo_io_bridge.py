"""Host RAM cache release, aimdo batch file I/O bridge, and zero-commit PLE mmap reader.

Registers PLE / cold-MoE host cache slabs directly with ComfyUI's
:func:`comfy.memory_management.set_ram_cache_release_state` so
:func:`comfy.memory_management.extra_ram_release` immediately shrinks resident
host slabs (e.g. ``256 -> 0 MiB``) while preserving ``O_DIRECT`` / ``io_uring``
(Linux) or Win11 ``IoRing`` demand paging with ``mincore == 0``.
"""

from __future__ import annotations

import collections
import ctypes
import inspect
import mmap
import os
import platform
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, MutableMapping, Optional, Sequence

import torch

import comfy.memory_management

MIB = 1024 * 1024
PAGE_SIZE = 4096
PROT_READ = 0x1
MAP_PRIVATE = 0x02
MAP_NORESERVE = 0x4000
MADV_RANDOM = 1
MADV_DONTNEED = 4
POSIX_FADV_DONTNEED = 4

# comfy-aimdo RAM-pressure cold-bypass environment controls (xfer-file-plat.c)
AIMDO_DONTNEED_AVAIL_MIB_ENV = "AIMDO_DONTNEED_AVAIL_MIB"
AIMDO_FORCE_COLD_ENV = "AIMDO_FORCE_COLD"

# Unconditional DONTNEED causes severe page-cache thrash; gate on host RAM pressure.
DEFAULT_DONTNEED_PRESSURE_THRESHOLD = 0.85
# Bounded host staging pool (default cap <= 64 MiB).
HOST_POOL_DEFAULT_CAP_BYTES = 64 * MIB


def read_host_ram_pressure() -> float:
    """Host RAM pressure in ``[0, 1]`` = ``1 - MemAvailable / MemTotal`` (Linux).

    Returns ``0.0`` (no pressure -> no DONTNEED) when ``/proc/meminfo`` is unavailable,
    so the gate fails toward NOT thrashing the page cache.
    """
    total = avail = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1])
                if total is not None and avail is not None:
                    break
    except (OSError, ValueError, IndexError):
        return 0.0
    if not total or avail is None:
        return 0.0
    return min(1.0, max(0.0, 1.0 - float(avail) / float(total)))


def read_host_ram_available_bytes() -> int:
    """Return available host RAM in bytes (matching ``comfy_execution/caching.py``).

    Uses ``psutil.virtual_memory().available`` when installed, falling back to
    ``MemAvailable`` from ``/proc/meminfo`` on Linux, or ``0`` if unavailable.
    """
    try:
        import psutil  # type: ignore[import-untyped]

        return max(0, int(psutil.virtual_memory().available))
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return max(0, int(line.split()[1]) * 1024)
    except (OSError, ValueError, IndexError):
        pass
    return 0


class RamGatedDontneed:
    """Issue ``POSIX_FADV_DONTNEED`` / ``MADV_DONTNEED`` ONLY under host RAM pressure.

    ``should_dontneed()`` is True only when ``pressure_fn() > threshold``; the
    threshold must lie in ``(0, 1]`` so DONTNEED can never become unconditional.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_DONTNEED_PRESSURE_THRESHOLD,
        pressure_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        thr = float(threshold)
        if not (0.0 < thr <= 1.0):
            raise ValueError(f"DONTNEED pressure threshold must be in (0, 1], got {threshold!r}")
        self.threshold = thr
        self.pressure_fn: Callable[[], float] = pressure_fn or read_host_ram_pressure
        self.issued: int = 0
        self.skipped: int = 0

    def should_dontneed(self) -> bool:
        try:
            pressure = float(self.pressure_fn())
        except Exception:
            pressure = 0.0
        return pressure > self.threshold

    def fadvise_dontneed(self, fd: int, offset: int, length: int) -> bool:
        if not self.should_dontneed():
            self.skipped += 1
            return False
        if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
            self.skipped += 1
            return False
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            self.skipped += 1
            return False
        self.issued += 1
        return True

    def madvise_dontneed(self, mm: Any) -> bool:
        if not self.should_dontneed() or not hasattr(mm, "madvise"):
            self.skipped += 1
            return False
        try:
            mm.madvise(MADV_DONTNEED)
        except (OSError, ValueError):
            self.skipped += 1
            return False
        self.issued += 1
        return True


DEFAULT_DONTNEED_GATE = RamGatedDontneed()


class HostPoolExhausted(MemoryError):
    """Raised when a :class:`HostPool` acquisition would exceed its byte cap."""


class HostPool:
    """Bounded, thread-safe, reusable host staging pool for VRAM lend/reclaim (default cap 64 MiB).

    ``allocated_bytes`` (live + cached free buffers) never exceeds ``cap_bytes``:
    cached free buffers are evicted FIFO first, then :class:`HostPoolExhausted` is raised.
    """

    def __init__(self, cap_bytes: int = HOST_POOL_DEFAULT_CAP_BYTES) -> None:
        if isinstance(cap_bytes, bool):
            raise ValueError(f"HostPool cap_bytes must be an int (not bool), got {cap_bytes!r}")
        cap = int(cap_bytes)
        if cap <= 0:
            raise ValueError(f"HostPool cap_bytes must be > 0, got {cap_bytes!r}")
        self.cap_bytes = cap
        self._lock = threading.Lock()
        self._free: collections.deque[tuple[int, bytearray]] = collections.deque()
        self._live: dict[int, tuple[int, bytearray]] = {}
        self._live_bytes: int = 0
        self._cached_bytes: int = 0
        self.peak_bytes: int = 0

    @property
    def live_bytes(self) -> int:
        with self._lock:
            return self._live_bytes

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return self._cached_bytes

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._live_bytes + self._cached_bytes

    def acquire(self, nbytes: int, *, zero: bool = False) -> bytearray:
        if isinstance(nbytes, bool):
            raise ValueError(f"HostPool.acquire nbytes must be an int (not bool), got {nbytes!r}")
        n = int(nbytes)
        if n <= 0:
            raise ValueError(f"HostPool.acquire nbytes must be > 0, got {nbytes!r}")
        if n > self.cap_bytes:
            raise HostPoolExhausted(f"HostPool request {n} B exceeds cap {self.cap_bytes} B")
        with self._lock:
            for idx, (sz, b) in enumerate(self._free):
                if sz == n:
                    del self._free[idx]
                    self._cached_bytes -= sz
                    self._live[id(b)] = (sz, b)
                    self._live_bytes += sz
                    if zero:
                        b[:] = bytes(n)
                    return b
            while self._free and (self._live_bytes + self._cached_bytes + n) > self.cap_bytes:
                ev_sz, _ = self._free.popleft()
                self._cached_bytes -= ev_sz
            if (self._live_bytes + self._cached_bytes + n) > self.cap_bytes:
                raise HostPoolExhausted(
                    f"HostPool cap {self.cap_bytes} B exhausted (live={self._live_bytes} B, request={n} B)"
                )
            buf = bytearray(n)
            self._live[id(buf)] = (n, buf)
            self._live_bytes += n
            total = self._live_bytes + self._cached_bytes
            if total > self.peak_bytes:
                self.peak_bytes = total
            return buf

    def release(self, buf: bytearray) -> None:
        with self._lock:
            entry = self._live.pop(id(buf), None)
            if entry is None:
                raise ValueError("HostPool.release: buffer not owned by this pool")
            orig_size, orig_buf = entry
            if orig_buf is not buf:
                # Restore entry if id() collided with a different object
                self._live[id(orig_buf)] = entry
                raise ValueError("HostPool.release: buffer not owned by this pool")
            self._live_bytes -= orig_size
            if len(buf) != orig_size:
                raise ValueError(
                    f"HostPool.release: buffer was resized from {orig_size} B to {len(buf)} B"
                )
            self._free.append((orig_size, buf))
            self._cached_bytes += orig_size

    def clear(self) -> int:
        with self._lock:
            freed = self._cached_bytes
            self._free.clear()
            self._cached_bytes = 0
            return freed


def get_process_vmrss_bytes() -> int:
    """Read process VmRSS from ``/proc/self/status`` on Linux (0 on non-Linux)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return 0


def _is_mincore_measurable(path: str | Path, st: os.stat_result) -> bool:
    """Return False when Linux >= 5.2 ``mincore()`` cannot measure residency.

    On Linux >= 5.2 (CVE-2019-5489 mitigation), ``mincore()`` reports all pages
    as resident for files that the caller neither owns nor has write access to.
    """
    if platform.system() != "Linux":
        return False
    if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
        try:
            if not os.access(str(path), os.W_OK):
                return False
        except OSError:
            return False
    return True


def check_file_mincore_resident_pages(path: str | Path) -> int:
    """Count 4 KiB pages of ``path`` currently resident in the Linux OS page cache.

    Returns ``-1`` on non-Linux systems or when ``mincore()`` residency cannot be
    measured reliably (e.g. Linux >= 5.2 non-owned read-only files).
    """
    if platform.system() != "Linux":
        return -1
    p = Path(path)
    st = p.stat()
    size = st.st_size
    if size <= 0:
        return 0
    if not _is_mincore_measurable(p, st):
        return -1
    num_pages = (size + PAGE_SIZE - 1) // PAGE_SIZE
    libc = ctypes.CDLL("libc.so.6")
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    libc.mincore.restype = ctypes.c_int

    PROT_READ = 1
    MAP_SHARED = 1
    MAP_FAILED = ctypes.c_void_p(-1).value

    fd = os.open(str(p), os.O_RDONLY)
    try:
        addr = libc.mmap(None, ctypes.c_size_t(size), PROT_READ, MAP_SHARED, fd, 0)
        if not addr or addr == MAP_FAILED:
            return -1
        try:
            vec = (ctypes.c_ubyte * num_pages)()
            rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec)
            if rc != 0:
                return -1
            return sum(1 for b in vec if (b & 1) != 0)
        finally:
            libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
    finally:
        os.close(fd)


class DirectNvmeDemandPager:
    """Direct NVMe demand pager for cold PLE & MoE shards with ``mincore == 0``.

    Uses Linux ``O_DIRECT`` (+ ``POSIX_FADV_DONTNEED`` to defeat copy-on-write
    compressed filesystem fallback such as btrfs ``compress=zstd``) for
    ``O_DIRECT io_uring``, and exposes ``win11_ioring`` metadata on Windows.
    """

    def __init__(
        self,
        backing_path: str | Path,
        align: int = PAGE_SIZE,
        *,
        dontneed_gate: Optional[RamGatedDontneed] = None,
        cold_shard_mincore_zero: bool = False,
    ) -> None:
        self.backing_path = Path(backing_path)
        self.align = int(align)
        self.dontneed_gate = dontneed_gate or DEFAULT_DONTNEED_GATE
        # Default False: route POSIX_FADV_DONTNEED through the RAM-pressure gate so
        # shared clean page-cache entries are not evicted unnecessarily. Set True to
        # explicitly opt in to unconditional cold-shard POSIX_FADV_DONTNEED.
        self.cold_shard_mincore_zero = bool(cold_shard_mincore_zero)
        self.o_direct_supported = hasattr(os, "O_DIRECT") and platform.system() == "Linux"
        self.io_backend = (
            "linux_o_direct_io_uring"
            if self.o_direct_supported
            else ("win11_ioring" if platform.system() == "Windows" else "posix_direct_fallback")
        )

    def write_aligned_fixture(self, payload: bytes) -> int:
        padded_len = ((len(payload) + self.align - 1) // self.align) * self.align
        data = payload + b"\x00" * (padded_len - len(payload))
        flags = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        use_direct = self.o_direct_supported
        try:
            fd = os.open(str(self.backing_path), flags | (os.O_DIRECT if use_direct else 0), 0o644)
        except OSError:
            use_direct = False
            fd = os.open(str(self.backing_path), flags, 0o644)
        try:
            if use_direct and hasattr(os, "writev"):
                buf = mmap.mmap(-1, padded_len)
                try:
                    buf[:padded_len] = data
                    view = memoryview(buf)
                    try:
                        written = 0
                        while written < padded_len:
                            n = os.writev(fd, [view[written:]])
                            if n <= 0:
                                break
                            written += n
                    finally:
                        view.release()
                finally:
                    buf.close()
            else:
                mv = memoryview(data)
                written = 0
                while written < padded_len:
                    n = os.write(fd, mv[written:])
                    if n <= 0:
                        break
                    written += n
            os.fsync(fd)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(fd, 0, padded_len, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return padded_len

    def read_aligned_direct(
        self, offset: int, length: int, *, allow_short: bool = False
    ) -> tuple[bytes, bool]:
        if offset < 0 or length < 0:
            raise ValueError(f"offset and length must be >= 0, got offset={offset}, length={length}")
        if offset % self.align != 0 or length % self.align != 0:
            raise ValueError(f"Direct NVMe paging requires {self.align}-byte aligned offset/length")
        if length == 0:
            return b"", False

        used_direct = False
        o_binary = getattr(os, "O_BINARY", 0)
        flags = os.O_RDONLY | o_binary
        if self.o_direct_supported:
            flags |= os.O_DIRECT
        try:
            fd = os.open(str(self.backing_path), flags)
            used_direct = self.o_direct_supported
        except OSError:
            fd = os.open(str(self.backing_path), os.O_RDONLY | o_binary)
            used_direct = False

        try:
            os.lseek(fd, offset, os.SEEK_SET)
            if hasattr(os, "readv"):
                buf = mmap.mmap(-1, length)
                try:
                    view = memoryview(buf)
                    try:
                        total = 0
                        while total < length:
                            n = os.readv(fd, [view[total:]])
                            if n <= 0:
                                break
                            total += n
                        out = bytes(view[:total])
                    finally:
                        view.release()
                finally:
                    buf.close()
            else:
                chunks: list[bytes] = []
                total = 0
                while total < length:
                    part = os.read(fd, length - total)
                    if not part:
                        break
                    chunks.append(part)
                    total += len(part)
                out = b"".join(chunks)
            if len(out) < length and not allow_short:
                raise EOFError(
                    f"Short read from {self.backing_path} at offset {offset}: "
                    f"expected {length} bytes, got {len(out)}"
                )
            # Explicit opt-in cold-shard mode issues unconditional POSIX_FADV_DONTNEED;
            # otherwise DONTNEED is RAM-gated to avoid page-cache thrashing.
            if self.cold_shard_mincore_zero:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            else:
                self.dontneed_gate.fadvise_dontneed(fd, offset, length)
            return out, used_direct
        finally:
            os.close(fd)


@dataclass
class _HostSlab:
    name: str
    size_bytes: int
    mm: mmap.mmap
    base_ptr: int = 0
    pinned: bool = False


def _callback_accepts_free_active(cb: Any) -> bool:
    """Inspect ``cb`` once at registration time to determine if it accepts ``free_active``."""
    try:
        sig = inspect.signature(cb)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "free_active" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class _InstalledRamDispatcher:
    """Per-installation callback registered with ``comfy.memory_management``.

    Each installation captures its own upstream ``prev_cb`` / ``prev_headroom``
    and ``prev_accepts_free_active``. When superseded by a newer installation
    (for example, after an external extension wraps this callable and a bridge
    re-registers), the old installation is marked ``retired = True`` so any
    external wrapper delegating back into it forwards *only* to its own
    original ``prev_cb`` without forming a recursion cycle.
    """

    def __init__(
        self,
        owner: _RamReleaseDispatcher,
        prev_cb: Any,
        prev_headroom: int,
        prev_accepts_free_active: bool,
    ) -> None:
        self._owner = owner
        self.prev_cb = prev_cb
        self.prev_headroom = prev_headroom
        self.prev_accepts_free_active = prev_accepts_free_active
        self.retired: bool = False

    def _call_prev(self, target: int, free_active: bool) -> int:
        if self.prev_cb is None:
            return 0
        if self.prev_accepts_free_active:
            return int(self.prev_cb(target, free_active=free_active) or 0)
        return int(self.prev_cb(target) or 0)

    def __call__(self, target: int, free_active: bool = False) -> int:
        with self._owner._lock:
            retired = self.retired
            bridges = [] if retired else self._owner._live_bridges_locked()

        freed = self._call_prev(target, free_active)
        if retired:
            return freed
        for bridge in bridges:
            freed += int(bridge.release_to_target(target, free_active=free_active) or 0)
        return freed


class _RamReleaseDispatcher:
    """Process-wide shared dispatcher for :class:`RamCacheReleaseBridge` registrations.

    Holds per-installation dispatchers and an ordered list of active bridges so
    bridges can register and close in any order (e.g. A then B, close A then B)
    without ever reinstalling a closed bridge, leaking headroom, or forming a
    callback cycle when an external wrapper delegates into a prior installation.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_installer: Optional[_InstalledRamDispatcher] = None
        self._any_modified_headroom: bool = False
        self._last_written_headroom: Optional[int] = None
        # Active bridges in registration order
        self._entries: list[weakref.ref[RamCacheReleaseBridge]] = []
        # Explicit headroom overrides in update order (most recent override at the tail)
        self._headroom_overrides: list[tuple[weakref.ref[RamCacheReleaseBridge], int]] = []

    def _prune_locked(self) -> None:
        self._entries = [ref for ref in self._entries if ref() is not None]
        self._headroom_overrides = [
            (ref, hr) for ref, hr in self._headroom_overrides if ref() is not None
        ]

    def _live_bridges_locked(self) -> list[RamCacheReleaseBridge]:
        self._prune_locked()
        return [b for ref in self._entries if (b := ref()) is not None]

    def register(
        self,
        bridge: RamCacheReleaseBridge,
        headroom: Optional[int] = None,
    ) -> Callable[..., int]:
        with self._lock:
            self._prune_locked()
            current_cb = comfy.memory_management.extra_ram_release_callback
            current_hr = comfy.memory_management.RAM_CACHE_HEADROOM

            if self._active_installer is None or current_cb is not self._active_installer:
                prev_installer = self._active_installer
                if prev_installer is not None:
                    prev_installer.retired = True
                prev_accepts = (
                    _callback_accepts_free_active(current_cb) if current_cb is not None else False
                )
                if (
                    prev_installer is not None
                    and self._any_modified_headroom
                    and self._last_written_headroom is not None
                    and current_hr == self._last_written_headroom
                ):
                    baseline_hr = prev_installer.prev_headroom
                else:
                    baseline_hr = current_hr
                    self._any_modified_headroom = False
                    self._headroom_overrides.clear()

                self._active_installer = _InstalledRamDispatcher(
                    owner=self,
                    prev_cb=current_cb,
                    prev_headroom=baseline_hr,
                    prev_accepts_free_active=prev_accepts,
                )
            elif (
                self._any_modified_headroom
                and self._last_written_headroom is not None
                and current_hr != self._last_written_headroom
            ):
                # External caller changed headroom while keeping our dispatcher callback:
                # adopt the external headroom as the new baseline and drop stale overrides.
                self._active_installer.prev_headroom = current_hr
                self._any_modified_headroom = False
                self._last_written_headroom = None
                self._headroom_overrides.clear()

            if not any(ref() is bridge for ref in self._entries):
                self._entries.append(weakref.ref(bridge))

            explicit_hr: Optional[int] = None
            if headroom is not None:
                if not self._any_modified_headroom or self._last_written_headroom is None:
                    self._active_installer.prev_headroom = current_hr
                explicit_hr = max(0, int(headroom))
                bridge.headroom_bytes = explicit_hr
                self._any_modified_headroom = True
                self._headroom_overrides = [
                    (ref, hr)
                    for ref, hr in self._headroom_overrides
                    if (obj := ref()) is not None and obj is not bridge
                ]
                self._headroom_overrides.append((weakref.ref(bridge), explicit_hr))

            hr_to_set = explicit_hr if explicit_hr is not None else current_hr
            comfy.memory_management.set_ram_cache_release_state(self._active_installer, hr_to_set)
            if self._any_modified_headroom:
                self._last_written_headroom = hr_to_set
            else:
                self._last_written_headroom = None
            return self._active_installer

    def unregister(self, bridge: RamCacheReleaseBridge) -> None:
        with self._lock:
            self._entries = [
                ref
                for ref in self._entries
                if (obj := ref()) is not None and obj is not bridge
            ]
            self._headroom_overrides = [
                (ref, hr)
                for ref, hr in self._headroom_overrides
                if (obj := ref()) is not None and obj is not bridge
            ]
            installer = self._active_installer
            cur_cb = comfy.memory_management.extra_ram_release_callback
            cur_hr = comfy.memory_management.RAM_CACHE_HEADROOM
            owns_headroom = (
                installer is not None
                and self._any_modified_headroom
                and self._last_written_headroom is not None
                and cur_hr == self._last_written_headroom
            )
            if not self._entries:
                if installer is not None:
                    next_cb = installer.prev_cb if cur_cb is installer else cur_cb
                    next_hr = installer.prev_headroom if owns_headroom else cur_hr
                    if next_cb is not cur_cb or next_hr != cur_hr:
                        comfy.memory_management.set_ram_cache_release_state(next_cb, next_hr)
                    installer.retired = True
                self._active_installer = None
                self._any_modified_headroom = False
                self._last_written_headroom = None
                self._headroom_overrides.clear()
            elif owns_headroom:
                assert installer is not None
                if self._headroom_overrides:
                    next_hr = self._headroom_overrides[-1][1]
                    comfy.memory_management.set_ram_cache_release_state(cur_cb, next_hr)
                    self._last_written_headroom = next_hr
                else:
                    next_hr = installer.prev_headroom
                    comfy.memory_management.set_ram_cache_release_state(cur_cb, next_hr)
                    self._last_written_headroom = None
                    self._any_modified_headroom = False
            elif (
                installer is not None
                and self._any_modified_headroom
                and self._last_written_headroom is not None
                and cur_hr != self._last_written_headroom
            ):
                # External caller modified headroom; relinquish ownership without overwriting it.
                installer.prev_headroom = cur_hr
                self._any_modified_headroom = False
                self._last_written_headroom = None
                self._headroom_overrides.clear()


_RAM_RELEASE_DISPATCHER = _RamReleaseDispatcher()


class RamCacheReleaseBridge:
    """Manages host PLE / cold-MoE slabs and hooks ``comfy.memory_management``.

    Calling :meth:`register_with_comfy` chains :meth:`release_to_target` onto
    :func:`comfy.memory_management.set_ram_cache_release_state`, matching the
    upstream ``extra_ram_release(target, free_active=False)`` contract where
    ``target`` is the desired available host RAM in bytes (see
    ``comfy_execution/caching.py:ram_release``).

    Note: ``execution.py`` resets ``comfy.memory_management.extra_ram_release_callback``
    at the start of each prompt via ``set_ram_cache_release_state(...)``. Call
    :meth:`register_with_comfy` at prompt boundaries to re-chain onto the active
    executor callback.
    """

    def __init__(
        self,
        headroom_bytes: int = 0,
        *,
        dontneed_gate: Optional[RamGatedDontneed] = None,
        host_pool_cap_bytes: int = HOST_POOL_DEFAULT_CAP_BYTES,
        avail_ram_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        self.headroom_bytes = max(0, int(headroom_bytes))
        self.dontneed_gate = dontneed_gate or DEFAULT_DONTNEED_GATE
        self.host_pool = HostPool(host_pool_cap_bytes)
        self._avail_ram_fn: Callable[[], int] = avail_ram_fn or read_host_ram_available_bytes
        self._lock = threading.RLock()
        self._slabs: list[_HostSlab] = []
        self._registered: bool = False
        self._prev_callback: Any = None
        self._prev_headroom: int = 0
        self._modified_headroom: bool = False
        self._chained_callback: Any = None
        self.last_release_ms: float = 0.0
        self.total_released_bytes: int = 0

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return sum(s.size_bytes for s in self._slabs)

    @property
    def pinned_bytes(self) -> int:
        with self._lock:
            return sum(s.size_bytes for s in self._slabs if s.pinned)

    def allocate_slab(
        self,
        name: str,
        size_bytes: int,
        *,
        touch_pages: bool = True,
        pin_cuda: bool = False,
    ) -> int:
        """Allocate an anonymous page-aligned host slab (optionally touched & CUDA-pinned)."""
        size_aligned = ((int(size_bytes) + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        mm = mmap.mmap(-1, size_aligned)
        base_ptr = 0
        pinned = False
        try:
            if touch_pages:
                view = memoryview(mm)
                try:
                    view[::PAGE_SIZE] = b"\x5a" * (size_aligned // PAGE_SIZE)
                finally:
                    view.release()

            if pin_cuda and torch.cuda.is_available():
                try:
                    base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
                    # cudaHostRegisterDefault = 0
                    rc = torch.cuda.cudart().cudaHostRegister(base_ptr, size_aligned, 0)
                    if rc == 0:
                        pinned = True
                    else:
                        base_ptr = 0
                except Exception:
                    base_ptr = 0
                    pinned = False

            with self._lock:
                self._slabs.append(
                    _HostSlab(name=name, size_bytes=size_aligned, mm=mm, base_ptr=base_ptr, pinned=pinned)
                )
        except BaseException:
            if pinned and base_ptr != 0 and torch.cuda.is_available():
                try:
                    torch.cuda.cudart().cudaHostUnregister(base_ptr)
                except Exception:
                    pass
            try:
                mm.close()
            except Exception:
                pass
            raise
        return size_aligned

    def _free_slab(self, slab: _HostSlab) -> int:
        if slab.pinned and slab.base_ptr != 0 and torch.cuda.is_available():
            try:
                torch.cuda.cudart().cudaHostUnregister(slab.base_ptr)
            except Exception:
                pass
            slab.pinned = False
        # munmap below always returns the pages; MADV_DONTNEED only under RAM pressure.
        self.dontneed_gate.madvise_dontneed(slab.mm)
        slab.mm.close()
        return slab.size_bytes

    def release_ram(self, bytes_to_free: int, free_active: bool = False) -> int:
        """Explicitly release at least ``bytes_to_free`` bytes of resident host slabs.

        Returns ``0`` when ``bytes_to_free <= 0`` (never wipes slabs on a non-positive
        request). Use :meth:`release_all` to explicitly release every slab.
        """
        want = int(bytes_to_free)
        if want <= 0:
            return 0
        t0 = time.perf_counter()
        freed = 0
        with self._lock:
            while self._slabs and freed < want:
                slab = self._slabs.pop()
                freed += self._free_slab(slab)
            self.last_release_ms = (time.perf_counter() - t0) * 1000.0
            self.total_released_bytes += freed
        return freed

    def release_to_target(self, target_avail_bytes: int, free_active: bool = False) -> int:
        """Release host slabs only if available host RAM is below ``target_avail_bytes``.

        Matches ComfyUI's ``extra_ram_release(target, free_active=False)`` semantics
        (``comfy_execution/caching.py``), where ``target`` is desired available host
        RAM in bytes rather than a raw byte count to free.
        """
        want_avail = int(target_avail_bytes)
        if want_avail <= 0:
            return 0
        avail = int(self._avail_ram_fn())
        if avail >= want_avail:
            return 0
        need = want_avail - avail
        return self.release_ram(need, free_active=free_active)

    def release_all(self, free_active: bool = True) -> int:
        """Explicitly unpin and release every slab managed by this bridge."""
        t0 = time.perf_counter()
        freed = 0
        with self._lock:
            while self._slabs:
                slab = self._slabs.pop()
                freed += self._free_slab(slab)
            self.last_release_ms = (time.perf_counter() - t0) * 1000.0
            self.total_released_bytes += freed
        return freed

    def register_with_comfy(self, headroom: Optional[int] = None) -> None:
        """Register this bridge with the shared ``extra_ram_release_callback`` dispatcher.

        Preserves any previously installed callback (inspecting its signature once
        at registration time to determine ``(target, free_active=...)`` vs legacy
        single-arg ``(target)`` calling convention), then calls
        :meth:`release_to_target` across all active bridges so host slabs are freed
        ONLY if available host RAM is still below ``target``.

        Leaves ``RAM_CACHE_HEADROOM`` untouched unless ``headroom`` is explicitly
        passed. Safe to re-call at prompt boundaries: if ``execution.py`` replaced
        ``extra_ram_release_callback`` since the previous registration, the shared
        dispatcher transparently re-wraps the newly installed callback.
        """
        with self._lock:
            self._chained_callback = _RAM_RELEASE_DISPATCHER.register(self, headroom=headroom)
            self._registered = True

    def unregister_from_comfy(self) -> None:
        with self._lock:
            if not self._registered:
                return
            _RAM_RELEASE_DISPATCHER.unregister(self)
            self._registered = False
            self._chained_callback = None
            self._prev_callback = None
            self._modified_headroom = False

    def close(self) -> None:
        self.release_all(free_active=True)
        hp = getattr(self, "host_pool", None)
        if hp is not None:
            hp.clear()
        self.unregister_from_comfy()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# comfy-aimdo hostbuf_file_reader_read_batch bridge + RAM-pressure cold-bypass
# ---------------------------------------------------------------------------


_AIMDO_READ_BATCH_CFUNC = ctypes.CFUNCTYPE(
    ctypes.c_bool,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_bool,
)

_AIMDO_READ_SINGLE_CFUNC = ctypes.CFUNCTYPE(
    ctypes.c_bool,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.c_bool,
)

_AIMDO_SET_COLD_POLICY_CFUNC = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int,
    ctypes.c_uint64,
)

_AIMDO_RECLAIM_CFUNC = ctypes.CFUNCTYPE(
    ctypes.c_bool,
    ctypes.c_int,
)

_AIMDO_CLEANUP_CFUNC = ctypes.CFUNCTYPE(
    None,
)


def _bind_private_cfunc(lib: ctypes.CDLL, sym_name: str, cfunc_type: Any) -> Optional[Any]:
    """Bind a CDLL symbol to a private ``CFUNCTYPE`` without mutating ``lib.<sym>.argtypes``."""
    raw = getattr(lib, sym_name, None)
    if raw is None:
        return None
    addr = ctypes.cast(raw, ctypes.c_void_p).value
    if not addr:
        return None
    return cfunc_type(addr)


_LAST_COLD_POLICY_FORCE: Optional[int] = None
_LAST_COLD_POLICY_THRESH: Optional[int] = None


def configure_aimdo_cold_bypass(
    avail_mib_threshold: Optional[int] = None,
    *,
    force_cold: Optional[bool] = None,
    env: Optional[MutableMapping[str, str]] = None,
    lib: Optional[Any] = None,
) -> dict[str, Optional[str]]:
    """Wire ``AIMDO_DONTNEED_AVAIL_MIB`` and ``AIMDO_FORCE_COLD`` for ``comfy-aimdo``.

    Matches ``comfy-aimdo/src-posix/xfer-file-plat.c`` and ``src-win/xfer-file-plat.c``:
      - ``AIMDO_DONTNEED_AVAIL_MIB``: MiB threshold below which ``mark_cold=True`` reads
        engage O_DIRECT / DONTNEED bypass (``0`` disables threshold-based cold bypass).
      - ``AIMDO_FORCE_COLD``: ``"1"`` forces cold bypass unconditionally; ``"0"`` disables.
    When ``env is None`` and at least one policy argument is explicitly provided,
    updates the C policy setter directly if ``comfy-aimdo`` exports
    ``xfer_file_set_cold_policy``. A no-arg call is read-only and never overwrites
    the library's policy.
    """
    global _LAST_COLD_POLICY_FORCE, _LAST_COLD_POLICY_THRESH

    if avail_mib_threshold is not None and isinstance(avail_mib_threshold, bool):
        raise ValueError(f"avail_mib_threshold must be an int (not bool), got {avail_mib_threshold!r}")
    thresh: Optional[int] = None
    if avail_mib_threshold is not None:
        thresh = int(avail_mib_threshold)
        if thresh < 0:
            raise ValueError(
                f"avail_mib_threshold must be >= 0, got {avail_mib_threshold!r}"
            )

    target_env = os.environ if env is None else env
    if thresh is not None:
        target_env[AIMDO_DONTNEED_AVAIL_MIB_ENV] = str(thresh)
    if force_cold is not None:
        target_env[AIMDO_FORCE_COLD_ENV] = "1" if force_cold else "0"

    if env is None and (thresh is not None or force_cold is not None):
        if force_cold is not None:
            eff_force = 1 if force_cold else 0
        elif AIMDO_FORCE_COLD_ENV in target_env:
            eff_force = 1 if target_env[AIMDO_FORCE_COLD_ENV] == "1" else 0
        elif _LAST_COLD_POLICY_FORCE is not None:
            eff_force = _LAST_COLD_POLICY_FORCE
        else:
            eff_force = 0

        if thresh is not None:
            eff_thresh = thresh
        else:
            raw_t = target_env.get(AIMDO_DONTNEED_AVAIL_MIB_ENV)
            if raw_t is not None and raw_t.isdigit():
                eff_thresh = int(raw_t)
            elif _LAST_COLD_POLICY_THRESH is not None:
                eff_thresh = _LAST_COLD_POLICY_THRESH
            else:
                eff_thresh = 0

        _LAST_COLD_POLICY_FORCE = eff_force
        _LAST_COLD_POLICY_THRESH = eff_thresh

        target_lib = lib if lib is not None else _load_default_aimdo_lib()
        if isinstance(target_lib, ctypes.CDLL):
            setter = _bind_private_cfunc(target_lib, "xfer_file_set_cold_policy", _AIMDO_SET_COLD_POLICY_CFUNC)
            if setter is not None:
                setter(ctypes.c_int(eff_force), ctypes.c_uint64(eff_thresh))

    return {
        AIMDO_DONTNEED_AVAIL_MIB_ENV: target_env.get(AIMDO_DONTNEED_AVAIL_MIB_ENV),
        AIMDO_FORCE_COLD_ENV: target_env.get(AIMDO_FORCE_COLD_ENV),
    }


def _resolve_file_handle(file_obj: Any, *, is_os_handle: bool = False) -> int:
    if isinstance(file_obj, bool):
        raise TypeError(f"file_obj must be a file object or int fd/handle (not bool), got {file_obj!r}")
    if isinstance(file_obj, int):
        fd = int(file_obj)
        if os.name == "nt" and not is_os_handle:
            import msvcrt  # type: ignore

            return int(msvcrt.get_osfhandle(fd))
        return fd
    fd = int(file_obj.fileno())
    if os.name == "nt":
        import msvcrt  # type: ignore

        return int(msvcrt.get_osfhandle(fd))
    return fd


def _load_default_aimdo_lib() -> Any:
    try:
        from comfy_aimdo import control  # type: ignore

        return getattr(control, "lib", None)
    except Exception:
        return None


class AimdoBatchFileReader:
    """Bridge over ``comfy-aimdo``'s ``hostbuf_file_reader_read_batch`` ABI.

    Automatically configures the exact C ctypes signature:
      ``bool hostbuf_file_reader_read_batch(int device, uint64_t file_handle,
            const uint64_t *file_offsets, const uint64_t *sizes,
            const uint64_t *device_ptrs, size_t count,
            cudaStream_t stream, bool mark_cold)``

    Gracefully falls back to ``hostbuf_file_reader_read`` per item when running
    against an older ``comfy-aimdo`` binary that lacks ``hostbuf_file_reader_read_batch``,
    and degrades cleanly when ``comfy-aimdo`` is not installed.
    """

    def __init__(
        self,
        lib: Optional[Any] = None,
        *,
        auto_load: bool = True,
    ) -> None:
        self._explicit_lib = lib is not None
        self._auto_load = bool(auto_load)
        self._lib = lib if lib is not None else (_load_default_aimdo_lib() if auto_load else None)
        self._read_batch_fn: Any = None
        self._read_single_fn: Any = None
        self._reclaim_fn: Any = None
        self._cleanup_fn: Any = None
        self._bind_symbols()

    def _bind_symbols(self) -> None:
        self._read_batch_fn = None
        self._read_single_fn = None
        self._reclaim_fn = None
        self._cleanup_fn = None
        if self._lib is None:
            return
        is_cdll = isinstance(self._lib, ctypes.CDLL)

        if is_cdll:
            # Bind private CFUNCTYPE wrappers so we NEVER mutate global control.lib.<sym>.argtypes.
            self._read_batch_fn = _bind_private_cfunc(
                self._lib, "hostbuf_file_reader_read_batch", _AIMDO_READ_BATCH_CFUNC
            )
            self._read_single_fn = _bind_private_cfunc(
                self._lib, "hostbuf_file_reader_read", _AIMDO_READ_SINGLE_CFUNC
            )
            self._reclaim_fn = _bind_private_cfunc(
                self._lib, "hostbuf_file_reader_reclaim", _AIMDO_RECLAIM_CFUNC
            )
            self._cleanup_fn = _bind_private_cfunc(
                self._lib, "hostbuf_file_reader_cleanup", _AIMDO_CLEANUP_CFUNC
            )
        else:
            self._read_batch_fn = getattr(self._lib, "hostbuf_file_reader_read_batch", None)
            self._read_single_fn = getattr(self._lib, "hostbuf_file_reader_read", None)
            self._reclaim_fn = getattr(self._lib, "hostbuf_file_reader_reclaim", None)
            self._cleanup_fn = getattr(self._lib, "hostbuf_file_reader_cleanup", None)

    def refresh(self) -> bool:
        """Refresh bindings if ``comfy_aimdo.control.lib`` initialized after construction."""
        if self._explicit_lib or not self._auto_load:
            return self._read_batch_fn is not None or self._read_single_fn is not None
        cur_lib = _load_default_aimdo_lib()
        if cur_lib is not self._lib:
            self._lib = cur_lib
            self._bind_symbols()
        return self._read_batch_fn is not None or self._read_single_fn is not None

    @property
    def has_read_batch(self) -> bool:
        self.refresh()
        return self._read_batch_fn is not None

    @property
    def has_read_single(self) -> bool:
        self.refresh()
        return self._read_single_fn is not None

    @property
    def has_reclaim(self) -> bool:
        self.refresh()
        return self._reclaim_fn is not None or self._cleanup_fn is not None

    @property
    def available(self) -> bool:
        self.refresh()
        return self._read_batch_fn is not None or self._read_single_fn is not None

    def reclaim_staging(self, device: int = -1) -> bool:
        """Reclaim idle pinned staging buffers (up to 192 MiB/device) when idle."""
        self.refresh()
        if self._reclaim_fn is not None:
            return bool(self._reclaim_fn(int(device)))
        if self._cleanup_fn is not None:
            self._cleanup_fn()
            return True
        return False

    def read_batch(
        self,
        file_obj: Any,
        items: Sequence[tuple[int, int, int]],
        *,
        device: int = 0,
        stream: int = 0,
        mark_cold: bool = True,
        allow_unavailable: bool = False,
        is_os_handle: bool = False,
    ) -> dict[str, Any]:
        """Read ``[(file_offset, size, device_ptr), ...]`` via ``comfy-aimdo``.

        Uses ``hostbuf_file_reader_read_batch`` when present, else falls back
        item-by-item to ``hostbuf_file_reader_read``. Zero-size items are filtered
        consistently across both paths.
        """
        if isinstance(device, bool):
            raise ValueError(f"device must be an int (not bool), got {device!r}")
        dev = int(device)
        if dev < 0:
            raise ValueError(f"device must be >= 0, got {device!r}")
        count = len(items)
        if count == 0:
            return {"ok": True, "mode": "noop", "count": 0, "total_bytes": 0}

        offsets: list[int] = []
        sizes: list[int] = []
        dptrs: list[int] = []
        total_bytes = 0
        u64_max = (1 << 64) - 1
        for idx, (off, sz, dptr) in enumerate(items):
            if isinstance(off, bool) or isinstance(sz, bool) or isinstance(dptr, bool):
                raise ValueError(f"Boolean not allowed in transfer item at index {idx}: ({off!r}, {sz!r}, {dptr!r})")
            off_i = int(off)
            sz_i = int(sz)
            dptr_i = int(dptr)
            if off_i < 0 or sz_i < 0 or dptr_i < 0:
                raise ValueError(f"Negative offset/size/device_ptr at index {idx}: ({off_i}, {sz_i}, {dptr_i})")
            if off_i > u64_max or sz_i > u64_max or dptr_i > u64_max:
                raise ValueError(
                    f"uint64 overflow in transfer item at index {idx}: offset={off_i}, size={sz_i}, device_ptr={dptr_i}"
                )
            if (off_i + sz_i) > u64_max:
                raise ValueError(
                    f"offset + size overflows uint64 at index {idx}: {off_i} + {sz_i}"
                )
            if sz_i > 0 and dptr_i == 0:
                raise ValueError(f"Null/invalid device_ptr at index {idx} for non-zero size {sz_i}")
            if sz_i > 0 and (dptr_i + sz_i) > u64_max:
                raise ValueError(
                    f"device_ptr + size overflows uint64 at index {idx}: {dptr_i} + {sz_i}"
                )
            if sz_i == 0:
                continue
            offsets.append(off_i)
            sizes.append(sz_i)
            dptrs.append(dptr_i)
            total_bytes += sz_i

        if not offsets:
            return {"ok": True, "mode": "noop", "count": count, "dispatched_nonzero": 0, "total_bytes": 0}

        if not self.available:
            if allow_unavailable:
                return {
                    "ok": False,
                    "mode": "unavailable",
                    "count": count,
                    "total_bytes": total_bytes,
                }
            raise RuntimeError("comfy-aimdo hostbuf_file_reader is unavailable")

        handle = _resolve_file_handle(file_obj, is_os_handle=is_os_handle)
        stream_arg = int(stream) or None
        nz_count = len(offsets)

        if self._read_batch_fn is not None:
            c_offs = (ctypes.c_uint64 * nz_count)(*offsets)
            c_sizes = (ctypes.c_uint64 * nz_count)(*sizes)
            c_dptrs = (ctypes.c_uint64 * nz_count)(*dptrs)
            ok = bool(
                self._read_batch_fn(
                    dev,
                    handle,
                    c_offs,
                    c_sizes,
                    c_dptrs,
                    nz_count,
                    stream_arg,
                    bool(mark_cold),
                )
            )
            if not ok:
                raise RuntimeError(f"hostbuf_file_reader_read_batch failed (count={nz_count})")
            return {
                "ok": True,
                "mode": "aimdo_read_batch",
                "count": count,
                "dispatched_nonzero": nz_count,
                "total_bytes": total_bytes,
            }

        # Graceful single-item fallback on older comfy-aimdo binaries
        dispatched = 0
        for off_i, sz_i, dptr_i in zip(offsets, sizes, dptrs):
            ok = bool(
                self._read_single_fn(
                    dev,
                    handle,
                    off_i,
                    sz_i,
                    stream_arg,
                    dptr_i,
                    bool(mark_cold),
                )
            )
            if not ok:
                raise RuntimeError(
                    f"hostbuf_file_reader_read fallback failed at offset={off_i}, size={sz_i}"
                )
            dispatched += 1
        return {
            "ok": True,
            "mode": "aimdo_single_fallback",
            "count": count,
            "dispatched_nonzero": dispatched,
            "total_bytes": total_bytes,
        }


def aimdo_read_file_batch(
    file_obj: Any,
    items: Sequence[tuple[int, int, int]],
    *,
    device: int = 0,
    stream: int = 0,
    mark_cold: bool = True,
    lib: Optional[Any] = None,
    allow_unavailable: bool = False,
    is_os_handle: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper around :class:`AimdoBatchFileReader`."""
    reader = AimdoBatchFileReader(lib=lib)
    return reader.read_batch(
        file_obj,
        items,
        device=device,
        stream=stream,
        mark_cold=mark_cold,
        allow_unavailable=allow_unavailable,
        is_os_handle=is_os_handle,
    )


# ---------------------------------------------------------------------------
# Zero-Commit MAP_NORESERVE UVA mmap PLE reader (Linux + Windows fallback)
# ---------------------------------------------------------------------------


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


def _get_readonly_buffer_address(obj: Any) -> int:
    """Obtain the raw memory address of a read-only buffer (e.g. ``mmap.ACCESS_READ``) via CPython buffer API."""
    get_buf = getattr(ctypes.pythonapi, "PyObject_GetBuffer", None)
    rel_buf = getattr(ctypes.pythonapi, "PyBuffer_Release", None)
    if get_buf is None or rel_buf is None:
        raise NotImplementedError("PyObject_GetBuffer is unavailable on this Python runtime")
    pybuf = _PyBuffer()
    rc = get_buf(ctypes.py_object(obj), ctypes.byref(pybuf), ctypes.c_int(0))  # PyBUF_SIMPLE = 0
    if rc != 0:
        raise RuntimeError("PyObject_GetBuffer(PyBUF_SIMPLE) failed")
    try:
        return int(pybuf.buf or 0)
    finally:
        rel_buf(ctypes.byref(pybuf))


class ZeroCommitPleMmapReader:
    """Zero-commit file-backed ``MAP_NORESERVE`` mmap reader for large PLE tables.

    On Linux, maps the backing file with ``PROT_READ | MAP_PRIVATE | MAP_NORESERVE``
    (zero swap/RSS pre-commit, zero ``mlock``, zero ``COMP_GENERIC``), issues
    ``madvise(MADV_RANDOM)`` on open, and supports clean page eviction via
    ``release_dontneed()`` (``madvise(MADV_DONTNEED)`` + ``posix_fadvise(POSIX_FADV_DONTNEED)``)
    plus ``resident_pages()`` via ``mincore()``.

    On Windows / non-Linux (or musl without ``libc.so.6``), falls back cleanly to
    standard read-only ``mmap.mmap`` aligned to ``mmap.ALLOCATIONGRANULARITY``.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        offset: int = 0,
        length: Optional[int] = None,
        advise_random: bool = True,
        force_fallback: bool = False,
    ) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._fd: int = -1
        self._addr: int = 0
        self._libc: Any = None
        self._mm: Optional[mmap.mmap] = None
        self._closed: bool = False
        self.uses_map_noreserve: bool = False
        self.backend: str = "uninitialized"
        self.dontneed_calls: int = 0

        self.page_size: int = (
            os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else PAGE_SIZE
        )
        self.alloc_granularity: int = int(getattr(mmap, "ALLOCATIONGRANULARITY", self.page_size))

        self._fd = os.open(str(self.path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            file_size = int(os.fstat(self._fd).st_size)
            if file_size <= 0:
                raise ValueError(f"Cannot mmap empty file: {self.path}")

            req_off = int(offset)
            if req_off < 0 or req_off >= file_size:
                raise ValueError(f"offset {req_off} out of range for file size {file_size}")
            req_len = (file_size - req_off) if length is None else int(length)
            if req_len <= 0 or req_off + req_len > file_size:
                raise ValueError(
                    f"length {req_len} out of range for offset {req_off}, file size {file_size}"
                )

            self.file_size: int = file_size
            self.requested_offset: int = req_off
            self.requested_length: int = req_len
            self.map_offset: int = 0
            self.map_length: int = 0
            self._open(advise_random=advise_random, force_fallback=force_fallback)
        except Exception:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1
            raise

    def _compute_window(self, align: int) -> tuple[int, int]:
        map_off = (self.requested_offset // align) * align
        end_byte = self.requested_offset + self.requested_length
        map_len = min(
            self.file_size - map_off,
            ((end_byte - map_off + self.page_size - 1) // self.page_size) * self.page_size,
        )
        if map_len <= 0:
            map_len = self.file_size - map_off
        return map_off, map_len

    def _open(self, *, advise_random: bool, force_fallback: bool) -> None:
        if not force_fallback and platform.system() == "Linux":
            libc: Optional[ctypes.CDLL] = None
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
            except OSError:
                libc = None
            if libc is not None:
                self.map_offset, self.map_length = self._compute_window(self.page_size)
                libc.mmap.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int64,
                ]
                libc.mmap.restype = ctypes.c_void_p
                libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                libc.munmap.restype = ctypes.c_int
                libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                libc.madvise.restype = ctypes.c_int
                libc.mincore.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_ubyte),
                ]
                libc.mincore.restype = ctypes.c_int
                libc.posix_fadvise.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_int,
                ]
                libc.posix_fadvise.restype = ctypes.c_int

                addr = libc.mmap(
                    None,
                    ctypes.c_size_t(self.map_length),
                    PROT_READ,
                    MAP_PRIVATE | MAP_NORESERVE,
                    self._fd,
                    ctypes.c_int64(self.map_offset),
                )
                if addr in (None, 0, ctypes.c_void_p(-1).value):
                    err = ctypes.get_errno()
                    raise OSError(err, f"mmap(MAP_NORESERVE) failed: errno={err}")

                self._libc = libc
                self._addr = int(addr)
                self.uses_map_noreserve = True
                self.backend = "linux_mmap_noreserve"
                if advise_random:
                    libc.madvise(
                        ctypes.c_void_p(self._addr),
                        ctypes.c_size_t(self.map_length),
                        MADV_RANDOM,
                    )
                return

        # Windows / non-Linux / musl fallback: align offset to mmap.ALLOCATIONGRANULARITY (64 KiB on Win32)
        self.map_offset, self.map_length = self._compute_window(self.alloc_granularity)
        self._mm = mmap.mmap(
            self._fd,
            self.map_length,
            access=mmap.ACCESS_READ,
            offset=self.map_offset,
        )
        if advise_random and hasattr(self._mm, "madvise"):
            try:
                self._mm.madvise(MADV_RANDOM)
            except (OSError, ValueError):
                pass
        self.uses_map_noreserve = False
        self.backend = (
            "windows_mmap_fallback"
            if platform.system() == "Windows"
            else "posix_mmap_fallback"
        )

    @property
    def base_addr(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            if self._addr:
                return self._addr
            if self._mm is not None:
                return _get_readonly_buffer_address(self._mm)
            return 0

    def read_slice(self, file_offset: int, size: int) -> bytes:
        """Read ``size`` bytes at absolute ``file_offset`` from the zero-commit mapping."""
        off = int(file_offset)
        sz = int(size)
        if sz < 0:
            raise ValueError(f"size must be >= 0, got {size!r}")
        if sz == 0:
            with self._lock:
                if self._closed:
                    raise ValueError("ZeroCommitPleMmapReader is closed")
            return b""
        rel = off - self.map_offset
        if rel < 0 or rel + sz > self.map_length:
            raise ValueError(
                f"Slice [{off}, {off + sz}) outside mapped window "
                f"[{self.map_offset}, {self.map_offset + self.map_length})"
            )
        with self._lock:
            if self._closed:
                raise ValueError("ZeroCommitPleMmapReader is closed")
            if self._addr:
                return ctypes.string_at(self._addr + rel, sz)
            assert self._mm is not None
            return self._mm[rel : rel + sz]

    def gather_rows(
        self,
        file_offsets: Sequence[int],
        row_bytes: int,
        dst: Optional[bytearray] = None,
    ) -> bytes:
        """Gather ``len(file_offsets)`` rows of ``row_bytes`` each (0 corrupt bytes)."""
        rb = int(row_bytes)
        if rb <= 0:
            raise ValueError(f"row_bytes must be > 0, got {row_bytes!r}")
        n = len(file_offsets)
        out = dst if dst is not None else bytearray(n * rb)
        if len(out) < n * rb:
            raise ValueError(f"Destination buffer too small: {len(out)} < {n * rb}")
        with self._lock:
            for i, off in enumerate(file_offsets):
                chunk = self.read_slice(off, rb)
                out[i * rb : (i + 1) * rb] = chunk
        return bytes(out[: n * rb])

    def release_dontneed(self) -> dict[str, bool]:
        """Release demand-paged PLE pages via ``MADV_DONTNEED`` + ``POSIX_FADV_DONTNEED``."""
        with self._lock:
            if self._closed:
                return {"madvise_ok": False, "fadvise_ok": False}
            if self._libc is not None and self._addr:
                rc_m = int(
                    self._libc.madvise(
                        ctypes.c_void_p(self._addr),
                        ctypes.c_size_t(self.map_length),
                        MADV_DONTNEED,
                    )
                )
                rc_f = int(
                    self._libc.posix_fadvise(
                        self._fd,
                        ctypes.c_int64(self.map_offset),
                        ctypes.c_int64(self.map_length),
                        POSIX_FADV_DONTNEED,
                    )
                )
                m_ok = rc_m == 0
                f_ok = rc_f == 0
                if m_ok or f_ok:
                    self.dontneed_calls += 1
                return {"madvise_ok": m_ok, "fadvise_ok": f_ok}
            m_ok = False
            f_ok = False
            if self._mm is not None and hasattr(self._mm, "madvise"):
                try:
                    self._mm.madvise(MADV_DONTNEED)
                    m_ok = True
                except (OSError, ValueError):
                    m_ok = False
            if self._fd >= 0 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(self._fd, self.map_offset, self.map_length, os.POSIX_FADV_DONTNEED)
                    f_ok = True
                except OSError:
                    f_ok = False
            if m_ok or f_ok:
                self.dontneed_calls += 1
            return {"madvise_ok": m_ok, "fadvise_ok": f_ok}

    def resident_pages(
        self,
        probe_offset: int = 0,
        probe_length: Optional[int] = None,
    ) -> int:
        """Count resident OS pages inside the mapping via ``mincore()`` (-1 on non-Linux).

        ``probe_offset`` is window-relative (``0`` = start of mapped window).
        Raises ``ValueError`` for out-of-range offsets/lengths and expands the
        page-aligned probe length by the alignment delta so tail pages are never
        undercounted.
        """
        with self._lock:
            if self._closed or self._libc is None or not self._addr:
                return -1
            if self._fd >= 0:
                try:
                    if not _is_mincore_measurable(self.path, os.fstat(self._fd)):
                        return -1
                except OSError:
                    return -1
            req_off = int(probe_offset)
            if req_off < 0 or req_off >= self.map_length:
                raise ValueError(
                    f"probe_offset {req_off} out of range for mapped length {self.map_length}"
                )
            req_len = (self.map_length - req_off) if probe_length is None else int(probe_length)
            if req_len <= 0 or req_off + req_len > self.map_length:
                raise ValueError(
                    f"probe_length {req_len} out of range for probe_offset {req_off}, mapped length {self.map_length}"
                )
            p_off = (req_off // self.page_size) * self.page_size
            align_delta = req_off - p_off
            p_len = align_delta + req_len
            num_pages = (p_len + self.page_size - 1) // self.page_size
            vec = (ctypes.c_ubyte * num_pages)()
            rc = int(
                self._libc.mincore(
                    ctypes.c_void_p(self._addr + p_off),
                    ctypes.c_size_t(p_len),
                    vec,
                )
            )
            if rc != 0:
                return -1
            return sum(1 for b in vec if (b & 1) != 0)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._libc is not None and self._addr:
                try:
                    self._libc.munmap(ctypes.c_void_p(self._addr), ctypes.c_size_t(self.map_length))
                except Exception:
                    pass
                self._addr = 0
            if self._mm is not None:
                try:
                    self._mm.close()
                except Exception:
                    pass
                self._mm = None
            if self._fd >= 0:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = -1

    def __enter__(self) -> ZeroCommitPleMmapReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
