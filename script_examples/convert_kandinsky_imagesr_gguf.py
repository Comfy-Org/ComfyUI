"""Repack the official Kandinsky ImageSR Q8_0 GGUF as ComfyUI Safetensors.

Install the optional `gguf` package to run this script. The output preserves
all quantized codes and block scales and needs no additional runtime packages.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np
from safetensors.torch import save_file
import torch


ARCHITECTURE = "kandinsky-imagesr"
CONFIG_KEY = ARCHITECTURE + ".transformer_config"
BLOCK_SIZE = 32


def repack(source, destination):
    reader = gguf.GGUFReader(source)
    architecture = reader.get_field("general.architecture")
    config_field = reader.get_field(CONFIG_KEY)
    if architecture is None or architecture.contents() != ARCHITECTURE or config_field is None:
        raise ValueError("Expected the official Kandinsky ImageSR GGUF")
    config = json.loads(config_field.contents())
    if not config.get("baked_visual_modulation") or len(config["baked_timesteps"]) != 26:
        raise ValueError("Expected the current Kandinsky ImageSR baked modulation bundle")

    scale_dtype = ">f2" if reader.endianess == gguf.GGUFEndian.BIG else "<f2"
    quant = torch.tensor(list(json.dumps({"format": "int8_blockwise"}).encode()), dtype=torch.uint8)
    dst = {}
    for tensor in reader.tensors:
        name = tensor.name
        shape = tuple(reversed(tensor.shape))
        if tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            if len(shape) != 2 or shape[1] % BLOCK_SIZE or not name.endswith(".weight"):
                raise ValueError(f"Invalid Q8_0 matrix: {name}")
            blocks = tensor.data.reshape(-1, BLOCK_SIZE + 2)
            scales = blocks[:, :2].copy().view(scale_dtype).astype(np.float16, copy=False).reshape(shape[0], -1)
            codes = blocks[:, 2:].copy().view(np.int8).reshape(shape)
            layer = name.removesuffix(".weight")
            dst[name] = torch.from_numpy(codes)
            dst[layer + ".weight_scale"] = torch.from_numpy(scales)
            dst[layer + ".comfy_quant"] = quant.clone()
        elif tensor.tensor_type in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
            values = np.array(tensor.data, dtype=tensor.data.dtype.newbyteorder("="), copy=True)
            dst[name] = torch.from_numpy(values).reshape(shape)
        else:
            raise ValueError(f"Unsupported GGUF tensor type for {name}: {tensor.tensor_type.name}")

    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        save_file(dst, staged, metadata={"format": "pt", CONFIG_KEY: config_field.contents()})
        staged.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.suffix != ".safetensors" or args.destination.exists():
        parser.error("Choose a new .safetensors destination")
    repack(args.source, args.destination)
