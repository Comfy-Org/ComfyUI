"""Bounded host row storage and single-window lookahead for Qwen4 PLE."""

import ctypes
import mmap
import queue
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import Future

import torch

import comfy.model_management


DEFAULT_CACHE_BYTES = 16 << 20


def advise_random_rows(weight: torch.Tensor):
    """Limit read-ahead on mapped shards without changing the allocator's anonymous pages."""
    if not hasattr(mmap, "MADV_RANDOM") or not weight.is_contiguous():
        return
    storage = weight.untyped_storage()
    if storage.filename is None and not hasattr(storage, "_comfy_tensor_mmap_refs"):
        return
    page = mmap.PAGESIZE
    start = weight.data_ptr() // page * page
    end = weight.data_ptr() + weight.nbytes
    if end > start:
        ctypes.CDLL(None).madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), mmap.MADV_RANDOM)


def _worker(jobs):
    while True:
        job = jobs.get()
        if job is None:
            return
        future, prepare = job
        try:
            if future.set_running_or_notify_cancel():
                future.set_result(prepare())
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            # An idle thread must not retain a bound method, model or staging view.
            del job, future, prepare


def _shutdown(jobs, thread):
    jobs.put(None)
    if thread is not threading.current_thread():
        thread.join()


class HostPLEStagingCache:
    """One reusable transfer buffer and an aligned LRU indexed by physical n-gram row.

    The caller serializes submissions and consumption under the lock. Only one
    gather can own the storage, including while a cancelled request drains.
    """

    def __init__(self, row_dim: int, max_bytes: int = DEFAULT_CACHE_BYTES, capacity: int = 4096):
        self.row_dim = row_dim
        self.max_bytes = max_bytes
        self.capacity = capacity
        self.hits = self.misses = self.evictions = 0
        self._slots = OrderedDict()
        self._hot = self._staging = None
        self._staging_pin_requested = False
        self._copy_done = None
        self._lock = threading.Lock()
        self._pending = self._shutdown = None

    def __deepcopy__(self, memo):
        return type(self)(self.row_dim, self.max_bytes, self.capacity)

    @property
    def allocated_bytes(self):
        return sum(t.nbytes for t in (self._hot, self._staging) if t is not None)

    def _wait_copy(self):
        if self._copy_done is not None:
            if not self._copy_done.query():
                self._copy_done.synchronize()
            self._copy_done = None

    def _discard(self):
        if self._pending is not None:
            _, future = self._pending
            self._pending = None
            if not future.cancel():
                future.exception()  # Wait for a running writer, ignoring obsolete results.

    def cancel_prefetch(self):
        with self._lock:
            self._discard()

    def close(self):
        with self._lock:
            self._discard()
            if self._shutdown is not None:
                self._shutdown()
                self._shutdown = self._jobs = None
            self._wait_copy()
            self._slots.clear()
            self._hot = self._staging = None
            self._staging_pin_requested = False
            self.hits = self.misses = self.evictions = 0

    def prefetch_tokens(self, key, prepare, read_rows, dtype, pin=False):
        """Submit immutable token/history snapshots. No history is committed here."""
        with self._lock:
            if self._pending is not None and self._pending[0] == (key, dtype, pin):
                return
            self._discard()
            if self._shutdown is None:
                self._jobs = queue.Queue(maxsize=1)
                thread = threading.Thread(target=_worker, args=(self._jobs,), name="PLE gather", daemon=True)
                thread.start()
                self._shutdown = weakref.finalize(self, _shutdown, self._jobs, thread)
            future = Future()
            self._pending = (key, dtype, pin), future
            self._jobs.put((future, lambda: self._prepare(prepare, read_rows, dtype, pin)))

    def has_prefetch(self, key, dtype, pin):
        with self._lock:
            return self._pending is not None and self._pending[0] == (key, dtype, pin)

    def lookup(self, key, prepare, read_rows, dtype, device, *, out=None, pin=False):
        """Fence a matching gather and copy once, optionally into a graph input."""
        if out is not None:
            device = out.device
        pin = pin or device.type == "cuda"
        with self._lock:
            if self._pending is not None and self._pending[0] == (key, dtype, pin):
                _, future = self._pending
                self._pending = None
                rows, history = future.result()
            else:
                self._discard()
                rows, history = self._prepare(prepare, read_rows, dtype, pin)
            async_copy = device.type == "cuda" and rows.is_pinned()
            if out is not None:
                out.copy_(rows.view_as(out), non_blocking=async_copy)
            elif device.type == "cpu":
                # Never let a caller keep a view of the reusable buffer.
                out = rows.clone() if rows.nbytes <= self.max_bytes else rows
            else:
                out = rows.to(device=device, non_blocking=async_copy)
            if async_copy:
                self._copy_done = torch.cuda.Event()
                self._copy_done.record(torch.cuda.current_stream(device))
            return out, history

    def _prepare(self, prepare, read_rows, dtype, pin):
        ids, history = prepare()
        n = len(ids)
        self._wait_copy()
        if not n or not self.row_dim:
            return torch.empty((n, self.row_dim), dtype=dtype, device="cpu"), history
        limit = self.max_bytes // (self.row_dim * dtype.itemsize)
        if n > limit:
            # A long prompt is a one-shot result, never pinned or retained.
            return read_rows(ids, dtype), history

        # Reclaim space for hot rows after a large prompt fills the budget.
        size = min(limit, max(16, 1 << (n - 1).bit_length()))
        if (not self._can_write(self._staging, dtype) or len(self._staging) < n
                or (pin and not self._staging_pin_requested and not self._staging.is_pinned())
                or (len(self._staging) > size and len(self._hot) < self.capacity)):
            count = min(self.capacity, limit - size)
            self._staging = None
            self._staging_pin_requested = False
            if not self._can_write(self._hot, dtype) or len(self._hot) != count:
                self._slots.clear()
                self._hot = None
                self._hot = torch.empty((count, self.row_dim), dtype=dtype, device="cpu")
            self._staging = comfy.model_management.allocate_pinned_host((size, self.row_dim), dtype, pin=pin)
            self._staging_pin_requested = bool(pin)
        rows = self._staging[:n]
        if len(self._hot):
            self._gather(ids, rows, read_rows)
        else:
            rows.copy_(read_rows(ids, dtype))
        return rows, history

    @staticmethod
    def _can_write(buffer, dtype):
        # The worker can follow a prompt evaluated inside inference mode.
        return buffer is not None and buffer.dtype == dtype and (
            not buffer.is_inference() or torch.is_inference_mode_enabled()
        )

    def _gather(self, ids, rows, read_rows):
        slots = self._slots
        hits, cached, misses, missing, unique = [], [], [], [], {}
        for i, row in enumerate(ids):
            slot = slots.get(row)
            if slot is None:
                misses.append(i)
                missing.append(unique.setdefault(row, len(unique)))
            else:
                hits.append(i)
                cached.append(slot)
        self.hits += len(ids) - len(unique)
        self.misses += len(unique)

        # Read all hits before recycling slots, even when a window exceeds capacity.
        if cached:
            index = torch.tensor(cached, device="cpu")
            if not misses:
                torch.index_select(self._hot, 0, index, out=rows)
            else:
                rows[torch.tensor(hits, device="cpu")] = self._hot.index_select(0, index)
        if unique:
            cold = read_rows(list(unique), rows.dtype)
            if len(missing) != len(unique):
                cold = cold.index_select(0, torch.tensor(missing, device="cpu"))
            if cached:
                rows[torch.tensor(misses, device="cpu")] = cold
            else:
                rows.copy_(cold)

        writes = {}
        for i, row in enumerate(ids):
            if row in slots:
                slots.move_to_end(row)
                continue
            slot = len(slots)
            if slot == len(self._hot):
                _, slot = slots.popitem(last=False)
                self.evictions += 1
            slots[row] = slot
            writes[slot] = i
        if writes:
            first = next(iter(writes))
            if len(writes) == len(ids) and list(writes) == list(range(first, first + len(ids))):
                self._hot[first:first + len(ids)].copy_(rows)
            else:
                dst = torch.tensor(list(writes), device="cpu")
                src = torch.tensor(list(writes.values()), device="cpu")
                self._hot.index_copy_(0, dst, rows.index_select(0, src))


class GPUPLECache:
    """Request-local PLE rows. The same token can select different rows after different prefixes."""

    def __init__(self, capacity, vocab_size, heads, head_dim, device, dtype):
        self.gpu_ple_values = torch.empty((capacity, heads, head_dim), device=device, dtype=dtype)
        self.vocab_to_slot = torch.full((vocab_size,), -1, device=device, dtype=torch.int32)
        self.slots = OrderedDict()
        self.current = {}

    def lookup(self, keys, ids, prepare, table):
        values = self.gpu_ple_values
        missing = list(dict.fromkeys(key for key in keys if key not in self.slots))
        if missing:
            # Protect all hits in this window before reusing any slots.
            for key in keys:
                if key in self.slots:
                    self.slots.move_to_end(key)
            data, _ = table.staging.lookup(None, lambda: prepare(missing), table._read_rows, values.dtype, values.device)
            for key, row in zip(missing, data.view(-1, *values.shape[1:])):
                slot = len(self.slots)
                if slot == len(values):
                    (old, _), slot = self.slots.popitem(last=False)
                    if self.current.get(old) == slot:
                        del self.current[old]
                        self.vocab_to_slot[old] = -1
                token = key[0]
                values[slot].copy_(row)
                self.slots[key] = self.current[token] = slot
                self.vocab_to_slot[token] = slot
        for key in keys:
            self.slots.move_to_end(key)
        if ids is not None and ids.device == values.device and all(self.current.get(k[0]) == self.slots[k] for k in keys):
            return values.index_select(0, self.vocab_to_slot.index_select(0, ids.reshape(-1)))
        # Repeated tokens with distinct histories cannot share one vocabulary entry.
        return torch.stack([values[self.slots[k]] for k in keys])
