"""Checkpoint-backed weights for models that are moved as whole tensors.

Safetensors files are opened as private, copy-on-write mappings, so a CPU tensor read from one costs no
anonymous memory: the kernel can drop its pages at any time and read them again from the file. Copying the
weight back from the GPU on unload replaces that by RAM which can only be swapped out.

The file tensor of a weight is therefore kept next to the module while the weight lives on another device.
Unloading an unmodified weight then means pointing the module at the file tensor again.
"""

import ctypes
import dataclasses
import json
import mmap
import os
import queue
import struct
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import torch

import comfy.model_management
from comfy.quant_ops import QuantizedTensor

_REGISTRY = "_comfy_file_weights"


class FileMapping:
    """State of a mapped checkpoint.

    Pages of a private mapping are read again from the file, so writing to the file changes the weights and
    truncating it makes them inaccessible. A file that is replaced by another one stays intact as long as it is
    mapped, which is why the open file is checked and not its path.
    """

    def __init__(self, path):
        self.path = path
        self._file = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0))
        self._finalizer = weakref.finalize(self, os.close, self._file)
        self._finalizer.atexit = False
        self._state = self._stat()
        self.size = self._state[0]
        self.address = None  # of the first byte of the file in this process

    def fileno(self):
        return self._file

    def tensor_offsets(self):
        """File offset of every tensor by name."""
        header_size = struct.unpack("<Q", os.pread(self._file, 8, 0))[0]
        header = json.loads(os.pread(self._file, header_size, 8))
        return {name: 8 + header_size + info["data_offsets"][0] for name, info in header.items() if name != "__metadata__"}

    def _stat(self):
        stat = os.fstat(self._file)
        return (stat.st_size, stat.st_mtime_ns)

    def unchanged(self):
        try:
            return self._stat() == self._state
        except OSError:
            return False


class _FileWeight(NamedTuple):
    source: torch.Tensor
    storage: weakref.ref
    checksum: torch.Tensor
    layout: tuple


class _Registry(dict):
    def __deepcopy__(self, memo):
        # a copied module owns new storages, which no entry describes
        return _Registry()


def mark_state_dict(state_dict, path, original=None):
    """Mark CPU tensors that view the mapping of the checkpoint at path."""
    mapping = FileMapping(os.path.realpath(path))
    if original is not None and (not os.path.samestat(original, os.fstat(mapping._file))
                                 or mapping._state != (original.st_size, original.st_mtime_ns)):
        raise RuntimeError("Checkpoint changed during load: {}".format(path))
    for tensor in state_dict.values():
        tensor.untyped_storage()._comfy_file_mapping = mapping
    if sys.platform == "linux":
        offsets = mapping.tensor_offsets()
        addresses = {tensor.data_ptr() - offsets[name] for name, tensor in state_dict.items() if tensor.numel() > 0}
        if len(addresses) == 1:  # all tensors view one mapping of the whole file
            mapping.address = addresses.pop()


def stored(tensor):
    """The tensor that holds the bytes of a weight."""
    return tensor._qdata if isinstance(tensor, QuantizedTensor) else tensor


def _is_plain(tensor):
    return type(tensor) in (torch.Tensor, torch.nn.Parameter)


def is_file_backed(tensor):
    data = stored(tensor)
    return (_is_plain(data) and data.device.type == "cpu"
            and getattr(data.untyped_storage(), "_comfy_file_mapping", None) is not None)


def parameter(weight):
    """A Parameter that shares the mapping of a file-backed weight.

    Tensors created in inference mode cannot become Parameters outside of it, and cloning one would
    copy the weight. The mapping is viewed by a tensor of the current mode instead.
    """
    data = stored(weight)
    with torch.inference_mode(False):
        alias = torch.empty(0, dtype=data.dtype).set_(data.untyped_storage(), data.storage_offset(), data.size(), data.stride())
    if isinstance(weight, QuantizedTensor):
        alias = weight._copy_with(qdata=alias, params=weight._params, clone_params=False)
    return torch.nn.Parameter(alias, requires_grad=False)


def _layout(weight):
    data = stored(weight)
    version = None if data.is_inference() else data._version
    quant = None
    if isinstance(weight, QuantizedTensor):
        # The same bytes with different rotation or transpose flags represent different weights.
        fields = tuple((k, (v.dtype, v.shape) if isinstance(v, torch.Tensor) else v)
                       for k, v in vars(weight._params).items())
        quant = weight._layout_cls, type(weight._params), fields
    return type(weight), data.dtype, data.shape, data.stride(), data.storage_offset(), version, quant


def _checksum(tensor):
    """Checksum of a weight as a tensor on its device.

    Autograd versions cannot replace it: inference tensors have none and writes through .data do not count.
    """
    tensors = [stored(tensor)]
    if isinstance(tensor, QuantizedTensor):
        tensors += [v for v in vars(tensor._params).values() if isinstance(v, torch.Tensor)]
    parts = []
    for t in tensors:
        t = t.detach().contiguous().flatten().view(torch.uint8)
        # Aligned projection rows would all start in the same lane with a power-of-two
        # period. Use a prime period so swapping whole rows also changes the sums.
        # This is a mutation detector, not proof of byte equality.
        if t.storage_offset() % 8:
            t = t.clone()
        lanes = 4093 if t.numel() >= 1024 ** 2 else 127
        stride = lanes * 8
        end = t.numel() // stride * stride
        if end:
            parts.append(t[:end].view(torch.int64).reshape(-1, lanes).sum(dim=0))
        if end < t.numel() or not end:
            # Keep the tail separate, and own its bytes even if no padding is needed.
            parts.append(torch.nn.functional.pad(t[end:], (0, -(t.numel() - end) % 8)).view(torch.int64))
    return torch.cat(parts) if len(parts) > 1 else parts[0]


def remember(module, name, source):
    """Record the file tensor that the parameter `name` was copied from."""
    data, current = stored(source), stored(module._parameters[name])
    if (is_file_backed(source) and _is_plain(current) and current.device.type != "cpu"
            and isinstance(source, QuantizedTensor) == isinstance(module._parameters[name], QuantizedTensor)
            and current.dtype == data.dtype and current.shape == data.shape):
        try:
            checksum = _checksum(module._parameters[name])
        except (RuntimeError, NotImplementedError, TypeError):
            return  # not supported by the device, the weight is copied back instead
        module.__dict__.setdefault(_REGISTRY, _Registry())[name] = _FileWeight(
            source, weakref.ref(current.untyped_storage()), checksum, _layout(module._parameters[name]))


def remember_state_dict(model, state_dict):
    """Record sources for the parameters of model that were filled by load_state_dict()."""
    for prefix, module in model.named_modules():
        for name in module._parameters:
            source = state_dict.get(f"{prefix}.{name}" if prefix else name)
            if source is not None and module._parameters[name] is not None:
                remember(module, name, source)


def is_intact(weight):
    """Whether the file of a file-backed weight still has the content that was loaded."""
    return stored(weight).untyped_storage()._comfy_file_mapping.unchanged()


def source(module, name):
    """The file-backed equivalent of a parameter, None if the parameter is not an unmodified copy of it."""
    entry = module.__dict__.get(_REGISTRY, {}).get(name)
    if entry is None:
        return None
    current = module._parameters.get(name)
    if current is None:
        return None
    data = stored(current)
    if (not _is_plain(data) or entry.storage() is not data.untyped_storage() or not is_intact(entry.source)
            or _layout(current) != entry.layout or not torch.equal(_checksum(current), entry.checksum)):
        del module.__dict__[_REGISTRY][name]
        return None
    if isinstance(current, QuantizedTensor):
        params = dataclasses.replace(entry.source._params, orig_dtype=current._params.orig_dtype)
        return entry.source._copy_with(params=params, clone_params=False)
    return entry.source


def restore(module):
    """Point the parameters of one module (not its children) at their file tensors."""
    for name in list(module.__dict__.get(_REGISTRY, ())):
        weight = source(module, name)
        if weight is not None:
            module._parameters[name] = parameter(weight)
            del module.__dict__[_REGISTRY][name]


def file_parameters(module):
    return {name: param if isinstance(param, QuantizedTensor) else param.detach()
            for name, param in module._parameters.items() if param is not None and is_file_backed(param)}


def _is_on(module, device):
    return device is None or all(tensor.device == device for tensors in (module.parameters(), module.buffers()) for tensor in tensors)


def _to_device(weight, data, device):
    """A file-backed weight on another device, whose bytes are in data already."""
    if not isinstance(weight, QuantizedTensor):
        return data
    params = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in vars(weight._params).items()}
    return weight._copy_with(qdata=data, params=type(weight._params)(**params))


def move_module(module, device, loader=None):
    """module.to(device) that records where its file-backed parameters came from."""
    if _is_on(module, device):
        return
    sources = file_parameters(module) if device.type != "cpu" else {}
    if loader is not None:
        for name, tensor in sources.items():
            loaded = loader.take(tensor)
            if loaded is not None:
                module._parameters[name] = torch.nn.Parameter(loaded, requires_grad=False)
    module.to(device)
    for name, tensor in sources.items():
        remember(module, name, tensor)


def move_unbacked(module, device):
    """module.to(device) for everything except the parameters that are file-backed on the CPU."""
    if _is_on(module, device):
        return
    if not any(is_file_backed(param) for param in module.parameters()):
        module.to(device)
        return
    backed = file_parameters(module)
    for child in module.children():
        move_unbacked(child, device)
    for name, param in module._parameters.items():
        if param is not None and name not in backed and param.device != device:
            module._parameters[name] = torch.nn.Parameter(param.to(device), requires_grad=param.requires_grad)
    for name, buf in module._buffers.items():
        if buf is not None and buf.device != device:
            module._buffers[name] = buf.to(device)


MIN_READ_SIZE = 1024 ** 2


def _is_streamable(tensor):
    data = stored(tensor)
    return is_file_backed(tensor) and data.is_contiguous() and data.numel() * data.element_size() >= MIN_READ_SIZE


_MADV_WILLNEED = 3
_MADV_POPULATE_READ = 22  # Linux 5.14


class Readahead:
    """Fault in file-backed tensors with several threads, a bounded distance ahead of the copy that consumes them.

    A copy out of a cold mapping is otherwise limited by one page fault at a time.
    """

    WORKERS = 6
    CHUNK = 16 * 1024 ** 2
    WINDOW = 1024 ** 3

    def __init__(self, tensors):
        self._pool = None
        self._items = []    # (address, size) in the order of consumption
        self._index = {}    # address -> position in _items
        self._next = 0
        self._pending = {}  # position -> futures
        self._ahead = 0
        if sys.platform != "linux":
            return
        for tensor in tensors:
            data = stored(tensor)
            if _is_streamable(tensor) and data.data_ptr() not in self._index:
                self._index[data.data_ptr()] = len(self._items)
                self._items.append((data.data_ptr(), data.numel() * data.element_size()))
        if len(self._items) > 0:
            self._start()

    def _start(self):
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        self._pool = ThreadPoolExecutor(self.WORKERS, thread_name_prefix="weight-readahead")

    def _populate(self, start, size):
        # advisory: on any failure the copy itself faults the pages in
        if self._libc.madvise(start, size, _MADV_POPULATE_READ) != 0:
            self._libc.madvise(start, size, _MADV_WILLNEED)

    def _reads(self, position):
        address, size = self._items[position]
        stop = address + size
        return [(self._populate, start, min(self.CHUNK, stop - start))
                for start in range(address - address % mmap.PAGESIZE, stop, self.CHUNK)]

    def _submit(self, position):
        self._pending[position] = [self._pool.submit(*read) for read in self._reads(position)]
        self._ahead += self._items[position][1]

    def wait(self, tensor):
        """Return once the tensor was read, and queue the tensors that are consumed after it."""
        if self._pool is None or not is_file_backed(tensor):
            return None
        position = self._index.get(stored(tensor).data_ptr())
        if position is None:
            return None
        while self._next < len(self._items) and (self._next <= position or self._ahead < self.WINDOW):
            self._submit(self._next)
            self._next += 1
        futures = self._pending.pop(position, None)
        if futures is not None:
            self._ahead -= self._items[position][1]
            for future in futures:
                future.result()
        return position

    def take(self, tensor):
        """The tensor on the target device if this reader puts it there, None if the caller has to copy it."""
        self.wait(tensor)
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)


class DirectReader(Readahead):
    """Read file-backed tensors into device memory with several threads and one small staging buffer per thread.

    The mapping is not touched, so the weights take neither anonymous memory nor page table entries. Only ranges
    that were written to in this process, which the file knows nothing about, are copied from the mapping. Ranges
    that the page cache holds are read from it. For the others a file that would fill a large part of the memory is read
    with O_DIRECT, which leaves the page cache as it is, smaller files are read through it.
    """

    WORKERS = 8
    CHUNK = 4 * 1024 ** 2
    WINDOW = 512 * 1024 ** 2
    CACHED_FILE_FRACTION = 0.25

    def __init__(self, tensors, device):
        self._device = device
        self._loaded = {}  # position -> tensor on the device
        self._mappings = {}  # address of a tensor -> (tensor, mapping)
        self._pagemap = None
        self._direct_files = {}  # mapping -> file opened with O_DIRECT, None to read through the page cache
        tensors = list(tensors)
        for tensor in tensors:
            data = stored(tensor)
            if _is_streamable(tensor):
                self._mappings.setdefault(data.data_ptr(), (data, data.untyped_storage()._comfy_file_mapping))
        try:
            super().__init__(tensors)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    @classmethod
    def supports(cls, tensors, device):
        return (sys.platform == "linux" and os.access("/proc/self/pagemap", os.R_OK)
                and device is not None and comfy.model_management.is_device_cuda(device)
                and all(stored(t).untyped_storage()._comfy_file_mapping.address is not None for t in tensors if _is_streamable(t)))

    def _start(self):
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p)
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        for _, mapping in self._mappings.values():
            if mapping not in self._direct_files:
                self._direct_files[mapping] = self._open_direct(mapping) if mapping.size > memory * self.CACHED_FILE_FRACTION else None
        self._pagemap = os.open("/proc/self/pagemap", os.O_RDONLY | os.O_CLOEXEC)
        self._staging = queue.SimpleQueue()
        pin = self._device.type == "cuda" and not comfy.model_management.args.disable_pinned_memory
        for _ in range(self.WORKERS):
            buffer = self._allocate_staging(pin)
            stream = torch.cuda.Stream(self._device) if self._device.type == "cuda" else None
            self._staging.put((buffer[-buffer.data_ptr() % mmap.PAGESIZE:], stream))
        self._pool = ThreadPoolExecutor(self.WORKERS, thread_name_prefix="weight-reader")

    def _allocate_staging(self, pin):
        size = self.CHUNK + 3 * mmap.PAGESIZE
        try:
            return torch.empty(size, dtype=torch.uint8, pin_memory=pin)
        except RuntimeError:
            return torch.empty(size, dtype=torch.uint8)

    @staticmethod
    def _open_direct(mapping):
        try:
            return os.open(f"/proc/self/fd/{mapping.fileno()}", os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
        except OSError:
            return None  # not supported by the file system

    @staticmethod
    def _pages(address, size):
        start = address - address % mmap.PAGESIZE
        return start, (address + size - start + mmap.PAGESIZE - 1) // mmap.PAGESIZE

    def _is_modified(self, address, size):
        """Whether a page of the range is a private copy instead of a page of the file."""
        start, pages = self._pages(address, size)
        entries = os.pread(self._pagemap, pages * 8, start // mmap.PAGESIZE * 8)
        # bit 63: present, bit 62: swapped, bit 61: page of a file
        if len(entries) != pages * 8:
            return True
        state = (torch.frombuffer(bytearray(entries), dtype=torch.int64) >> 61) & 7
        return bool(((state != 0) & (state & 1 == 0)).any())

    def _is_cached(self, address, size):
        start, pages = self._pages(address, size)
        state = ctypes.create_string_buffer(pages)
        return self._libc.mincore(start, pages * mmap.PAGESIZE, state) == 0 and all(b & 1 for b in state.raw)

    @staticmethod
    def _read(file, buffer, offset):
        done = 0
        while done < len(buffer):
            n = os.preadv(file, [buffer[done:]], offset + done)
            if n == 0:
                break
            done += n
        return done

    def _transfer(self, mapping, offset, output, ready):
        if not mapping.unchanged():
            raise RuntimeError("Checkpoint changed or truncated during load: {}".format(mapping.path))
        buffer, stream = staging = self._staging.get()
        try:
            size = output.numel()
            view = memoryview(buffer.numpy())
            skip = 0
            direct = self._direct_files[mapping]
            address = mapping.address + offset
            if self._is_modified(address, size):
                ctypes.memmove(buffer.data_ptr(), address, size)
                done = size
            elif direct is not None and not self._is_cached(address, size):
                skip = offset % mmap.PAGESIZE
                aligned = -(-(skip + size) // mmap.PAGESIZE) * mmap.PAGESIZE
                try:
                    done = self._read(direct, view[:aligned], offset - skip)
                except OSError:
                    skip = 0
                    done = self._read(mapping.fileno(), view[:size], offset)
            else:
                done = self._read(mapping.fileno(), view[:size], offset)
            if done < skip + size:
                raise RuntimeError("The checkpoint {} was truncated while the model was in use, load the model again.".format(mapping.path))
            self._copy(buffer[skip:skip + size], output, stream, ready)
        finally:
            self._staging.put(staging)

    @staticmethod
    def _copy(source, output, stream, ready):
        with torch.inference_mode():
            if stream is None:
                output.copy_(source)
                return
            with torch.cuda.stream(stream):
                stream.wait_event(ready)  # the memory can still be in use by the stream it was allocated on
                output.copy_(source, non_blocking=True)
                stream.synchronize()

    def _reads(self, position):
        address, size = self._items[position]
        data, mapping = self._mappings[address]
        with torch.inference_mode(False):
            loaded = torch.empty(data.shape, dtype=data.dtype, device=self._device)
        self._loaded[position] = loaded
        output = loaded.flatten().view(torch.uint8)
        ready = torch.cuda.current_stream(self._device).record_event() if self._device.type == "cuda" else None
        offset = address - mapping.address
        reads = []
        start = 0
        while start < size:
            stop = min(size, start + self.CHUNK - (offset + start) % mmap.PAGESIZE)
            reads.append((self._transfer, mapping, offset + start, output[start:stop], ready))
            start = stop
        return reads

    def take(self, tensor):
        position = self.wait(tensor)
        if position is None or position not in self._loaded:
            return None
        loaded = self._loaded.pop(position)
        data = stored(tensor)
        if data.dtype != loaded.dtype or data.shape != loaded.shape or not data.is_contiguous():
            return None
        return _to_device(tensor, loaded, self._device)

    def __exit__(self, *exc):
        super().__exit__(*exc)
        self._loaded.clear()
        self._mappings.clear()
        self._staging = None
        for file in self._direct_files.values():
            if file is not None:
                os.close(file)
        self._direct_files.clear()
        if self._pagemap is not None:
            os.close(self._pagemap)
            self._pagemap = None


def weight_reader(tensors, device):
    """Context manager that reads file-backed tensors ahead of their use, given in the order of use."""
    tensors = list(tensors)
    if DirectReader.supports(tensors, device):
        try:
            return DirectReader(tensors, device)
        except OSError:
            # Opening pagemap may fail even when the file is readable.
            pass
    return Readahead(tensors)
