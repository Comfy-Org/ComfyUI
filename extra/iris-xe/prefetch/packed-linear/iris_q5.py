"""Opt-in Q5_K projections for an isolated Iris Xe benchmark."""
import ctypes
from functools import lru_cache
import logging
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def library():
    lib = ctypes.CDLL(str(HERE / 'build/libiris_linear.so'))
    ptr = ctypes.c_void_p
    integer = ctypes.c_int
    for name, types in {
        'iris_init': [ptr, ctypes.c_char_p, ctypes.c_size_t],
        'iris_decode': [ptr, ptr, ptr, integer],
        'iris_linear': [ptr, ptr, ptr, ptr, ptr, integer, integer, integer, integer],
    }.items():
        func = getattr(lib, name)
        func.argtypes = types
        func.restype = ctypes.c_char_p
    return lib, (HERE / 'q5.spv').read_bytes()


def check(error):
    if error:
        raise RuntimeError(error.decode(errors="replace"))


def native(device):
    stream = torch.xpu.current_stream(device)
    lib, image = library()
    check(lib.iris_init(stream.sycl_queue, image, len(image)))
    return lib, stream


def decode(packed, shape):
    lib, stream = native(packed.device)
    out = torch.empty(shape, device=packed.device, dtype=torch.float32)
    check(lib.iris_decode(stream.sycl_queue, packed.data_ptr(), out.data_ptr(), out.numel()))
    packed.record_stream(stream)
    return out


def project(x, packed, shape, bias, mode):
    n, k = shape
    rows = x.numel() // k
    out = x.new_empty((*x.shape[:-1], n))
    if mode == 'direct':
        lib, stream = native(x.device)
        check(lib.iris_linear(stream.sycl_queue, x.data_ptr(), packed.data_ptr(),
                              (x if bias is None else bias).data_ptr(), out.data_ptr(),
                              rows, n, k, int(bias is not None)))
        for tensor in (x, packed, bias):
            if tensor is not None:
                tensor.record_stream(stream)
        return out
    if mode != 'tiled':
        raise ValueError(mode)
    # Bound temporary dense weights to 16 MiB, even for rectangular FFN layers.
    block_rows = max(1, 16 * 1024**2 // (k * 4))
    blocks = packed.view(n, k // 256 * 176)
    for start in range(0, n, block_rows):
        end = min(n, start + block_rows)
        dense = decode(blocks[start:end], (end - start, k))
        out[..., start:end].copy_(torch.nn.functional.linear(
            x, dense, None if bias is None else bias[start:end]))
        del dense
    return out


_reported = set()


def try_projection(layer, x, mode):
    w, b = layer.weight, layer.bias
    if (mode not in ('tiled', 'direct') or torch.is_grad_enabled() or x.device.type != 'xpu'
            or x.dtype != torch.float32 or not x.is_contiguous() or x.ndim < 1 or not x.numel()
            or getattr(getattr(w, 'tensor_type', None), 'name', None) != 'Q5_K'
            or getattr(w, 'patches', ()) or layer.dequant_dtype not in (None, torch.float16)
            or 'Iris(R) Xe Graphics' not in torch.xpu.get_device_name(x.device)):
        return None
    shape = tuple(w.tensor_shape)
    if len(shape) != 2:
        return None
    n, k = shape
    if (k != x.shape[-1] or k % 256 or n*k >= 2**31 or n <= 0
            or x.numel() >= 2**31 or (x.numel() // k) * n >= 2**31):
        return None
    if b is not None and (b.dtype != torch.float32 or tuple(b.shape) != (n,)
                           or getattr(b, 'patches', ())
                           or getattr(getattr(b, 'tensor_type', None), 'name', None) not in (None, 'F32')):
        return None
    raw = w.as_subclass(torch.Tensor)
    if raw.dtype != torch.uint8 or not raw.is_contiguous() or raw.numel() != n * (k // 256) * 176:
        return None
    bias = None if b is None else b.as_subclass(torch.Tensor).to(x.device).contiguous()
    result = project(x, raw.to(x.device), shape, bias, mode)
    if mode not in _reported:
        logging.info("Iris Q5_K %s projection active, weight=%s input=%s", mode, shape, tuple(x.shape))
        _reported.add(mode)
    return result
