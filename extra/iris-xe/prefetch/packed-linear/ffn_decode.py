"""Private first-preview experiment, restricted to tested GGUF FFN matrices."""
import ctypes
import functools
from pathlib import Path

import torch

FORMATS = {'Q5_K': (5, 256, 176), 'Q6_K': (6, 256, 210), 'Q8_0': (8, 32, 34)}


@functools.lru_cache(maxsize=1)
def kernel():
    folder = Path(__file__).resolve().parent
    func = ctypes.CDLL(str(folder/'build/libffn.so')).decode_ffn
    p = ctypes.c_void_p
    func.argtypes = [p, ctypes.c_char_p, ctypes.c_size_t, p, p, ctypes.c_size_t, ctypes.c_int]
    func.restype = ctypes.c_char_p
    return func, (folder/'ffn.spv').read_bytes()


def decode(raw, shape, name):
    count = shape[0]*shape[1]
    bits, block, size = FORMATS[name]
    if raw.dtype != torch.uint8 or not raw.is_contiguous() or raw.numel() != count//block*size:
        raise ValueError('Unexpected packed GGUF layout')
    dense = torch.empty(shape, device=raw.device, dtype=torch.float32)
    stream = torch.xpu.current_stream(raw.device)
    op, image = kernel()
    err = op(stream.sycl_queue, image, len(image), raw.data_ptr(), dense.data_ptr(), count, bits)
    if err:
        raise RuntimeError(err.decode(errors='replace'))
    raw.record_stream(stream)
    return dense


