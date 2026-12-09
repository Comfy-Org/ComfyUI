"""Repack the diffusers Ideogram 4.6 transformer shards into one ComfyUI diffusion model file.

    python tools/convert_ideogram4_6.py <release>/transformer <out>.safetensors
    python tools/convert_ideogram4_6.py <release>/transformer ideogram4_6_int8_convrot.safetensors --int8 --attention comfy_kitchen_int8

Fuses to_q/to_k/to_v into qkv and renames to_out.0 to o (the original Ideogram layout the native model uses),
dtypes are kept. The text encoder is the stock Qwen3-VL-8B (qwen3vl_8b_*.safetensors) and the VAE is the stock
flux2-vae.safetensors: the release VAE only differs in its bn stats, the Ideogram46 latent format converts.

--int8 quantizes the block linears (attention, feed forward and adaln modulation) to rotated per-row INT8
(int8_tensorwise with convrot); the embedders, projections and final layer stay as they are.
--attention stores an attention preference for every block (see QUANTIZATION.md), e.g. comfy_kitchen_int8.
"""

import argparse
import json
import logging
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import comfy.quant_ops  # noqa: E402

BLOCK_LINEARS = ("attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaln_modulation")
CONVROT_GROUP = 256


def json_bytes(value):
    return torch.tensor(list(json.dumps(value).encode("utf-8")), dtype=torch.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("transformer_dir")
    parser.add_argument("output")
    parser.add_argument("--int8", action="store_true", help="quantize the block linears to int8_tensorwise with convrot")
    parser.add_argument("--attention", help="comma separated attention preferences stored per block, e.g. comfy_kitchen_int8 or comfy_kitchen_sol,comfy_kitchen_int8")
    args = parser.parse_args()

    with open(os.path.join(args.transformer_dir, "diffusion_pytorch_model.safetensors.index.json")) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))

    sd = {}
    for shard in shards:
        with safe_open(os.path.join(args.transformer_dir, shard), "pt") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)

    out = {}
    for k in list(sd.keys()):
        if ".attention.to_q." in k:
            out[k.replace("to_q", "qkv")] = torch.cat([sd.pop(k), sd.pop(k.replace("to_q", "to_k")), sd.pop(k.replace("to_q", "to_v"))], dim=0)
        elif ".attention.to_out.0." in k:
            out[k.replace("to_out.0", "o")] = sd.pop(k)
        elif ".attention.to_k." not in k and ".attention.to_v." not in k:  # those go with to_q
            out[k] = sd.pop(k)

    if args.int8:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for k in [k for k in out if k.startswith("layers.") and k.endswith(".weight") and k.split(".", 2)[2][:-len(".weight")] in BLOCK_LINEARS]:
            qdata, params = comfy.quant_ops.TensorWiseINT8Layout.quantize(out[k].to(device), is_weight=True, per_channel=True, convrot=True, convrot_groupsize=CONVROT_GROUP)
            out[k] = qdata.cpu()
            out[k + "_scale"] = params.scale.cpu()
            out[k[:-len(".weight")] + ".comfy_quant"] = json_bytes({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP})
    if args.attention:
        preference = json_bytes([{"attention": name} for name in args.attention.split(",")])
        for n in sorted({int(k.split(".")[1]) for k in out if k.startswith("layers.")}):
            out["layers.{}.attention.comfy_attention.config".format(n)] = preference.clone()

    logging.info("%d tensors, dtypes %s, %.2f GiB", len(out), sorted({str(v.dtype) for v in out.values()}), sum(v.nbytes for v in out.values()) / 1024**3)
    save_file(out, args.output, metadata={"format": "pt"})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    main()
