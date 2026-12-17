"""Convert Qwen4 BF16 or W8A8-G32 projections on CPU.

Run with INPUT.safetensors OUTPUT.safetensors and a matching comfy-kitchen installation.
The output selects MXFP6 attention and E4M3 or W8A8-G32 HC. Programmatic dependent launch is a
separate runtime option, enabled by setting qwen4_model_config["allow_pdl"] to True.
"""

import argparse
import json
import logging
import math
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from comfy_kitchen.backends.nvrtc.mxfp6_dense_kernels import (
    dequantize_fp8_hc,
    dequantize_mxfp6,
    quantize_fp8_hc,
    quantize_mxfp6,
)
from comfy_kitchen.backends.nvrtc.w8a8_g32_dense_kernels import quantize_weights_g32_i8
from comfy_kitchen.tensor.int8_utils import _build_hadamard


_ATTN = re.compile(r"(?:^|\.)layers\.\d+\.(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj)\.weight$")
_HC = re.compile(r"(?:^|\.)(?:attn_hyper_connection|mlp_hyper_connection|hyper_connection_mixer)\.(?:input_mix_weight_(?:down|up)|block_inject_weight)\.weight$")


def _source_weight(sd, prefix):
    weight = sd[prefix + "weight"]
    meta = sd.get(prefix + "comfy_quant")
    config = json.loads(bytes(meta.tolist())) if meta is not None else {}
    scale = sd.get(prefix + "weight_scale")
    if weight.dtype in (torch.float32, torch.bfloat16, torch.float16) and not config and scale is None:
        return weight.float()
    if (weight.dtype != torch.int8 or config.get("format") not in (None, "w8a8_g32", "int8_g32")
            or scale is None or scale.shape != (weight.shape[0], weight.shape[1] // 32)):
        raise ValueError(f"Expected a plain or W8A8-G32 projection at {prefix}weight")
    params = {**config.get("params", {}), **config}
    mult = scale.float() / 127 if params.get("scale_is_amax", True) else scale.float()
    w = (weight.float().unflatten(1, (-1, 32)) * mult.unsqueeze(-1)).flatten(1)
    if params.get("convrot"):
        size = params.get("convrot_groupsize", 256)
        w = (w.unflatten(1, (-1, size)) @ _build_hadamard(size).t()).flatten(1)
    return w


def pack_mxfp6_dense_and_fp8_hc(state_dict, mode="e2m3", *, hc_quant="fp8_hc", hc_per_row=False, fp32_scales=False):
    """Return a shallow copy with converted projections and per-weight error measurements."""
    result, report = state_dict.copy(), {}
    for key in state_dict:
        hc = _HC.search(key)
        if not hc and (not _ATTN.search(key) or "visual." in key or "vision_model." in key):
            continue
        prefix = key.removesuffix("weight")
        weight = _source_weight(state_dict, prefix)
        if hc and hc_quant == "w8a8_g32":
            q, scale, _ = quantize_weights_g32_i8(weight)
            restored = (q.float().unflatten(1, (-1, 32)) * (scale.float() / 127).unsqueeze(-1)).flatten(1)
            config = {"format": "w8a8_g32", "scale_is_amax": True}
        elif hc:
            q, scale = quantize_fp8_hc(weight, group_size=weight.shape[1] if hc_per_row else 32)
            restored = dequantize_fp8_hc(q, scale)
            config = {"format": "fp8_hc"}
        else:
            q, scale = quantize_mxfp6(weight, mode, scale_dtype=torch.float32 if fp32_scales else torch.uint8)
            restored = dequantize_mxfp6(q, scale, mode)
            config = {"format": "mxfp6", "mode": mode}
        result[key] = q
        result[prefix + "weight_scale"] = scale
        result[prefix + "comfy_quant"] = torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)
        a, b = weight.flatten().double(), restored.flatten().double()
        signal, noise, restored_norm = a.norm().item(), (a - b).norm().item(), b.norm().item()
        report[key] = {
            "snr_db": 20 * math.log10(signal / noise) if noise else math.inf,
            "cosine": (a @ b).item() / (signal * restored_norm) if signal and restored_norm else float(noise == 0),
            "packed_bytes": q.nbytes + scale.nbytes,
        }
    return result, report


def pack_file(source, destination, **options):
    if destination.exists():
        raise FileExistsError(destination)
    with safe_open(source, framework="pt", device="cpu") as f:
        sd = {key: f.get_tensor(key) for key in f.keys()}
        metadata = f.metadata() or {}
        # ComfyUI expands file-level entries over inline descriptors when loading.
        header = json.loads(metadata.get("_quantization_metadata", "{}"))
        for name, config in header.get("layers", {}).items():
            key = name + ".comfy_quant"
            sd[key] = torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)
        packed, metrics = pack_mxfp6_dense_and_fp8_hc(sd, **options)
        if not metrics:
            raise ValueError("No Qwen4 projections found")
        if "layers" in header:
            for key in metrics:
                name = key.removesuffix(".weight")
                header["layers"][name] = json.loads(bytes(packed[name + ".comfy_quant"].tolist()))
            metadata["_quantization_metadata"] = json.dumps(header)
        save_file(packed, destination, metadata=metadata)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--mode", choices=("e2m3", "e3m2"), default="e2m3")
    parser.add_argument("--hc-quant", choices=("fp8_hc", "w8a8_g32"), default="fp8_hc")
    parser.add_argument("--hc-per-row", action="store_true")
    parser.add_argument("--fp32-scales", action="store_true")
    args = parser.parse_args()
    metrics = pack_file(args.source, args.destination, mode=args.mode,
                        hc_quant=args.hc_quant, hc_per_row=args.hc_per_row, fp32_scales=args.fp32_scales)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for key, row in metrics.items():
        logging.info("%s  %.2f dB  cosine=%.7f  %d B", key, row["snr_db"], row["cosine"], row["packed_bytes"])
