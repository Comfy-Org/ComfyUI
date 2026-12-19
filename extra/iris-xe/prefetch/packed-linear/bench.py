"""Packed XPU weight to FP32 result on the two observed cup attention shapes."""
import argparse
import re
import runpy
from pathlib import Path
from statistics import median
from time import perf_counter

import gguf
import torch
from torch.nn.functional import linear
from iris_q5 import decode, project

APP = Path(__file__).resolve().parents[4]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--qtype", choices=("Q5_K", "Q6_K"), default="Q5_K")
    parser.add_argument("--model", type=Path, default=APP / "models/diffusion_models/ltx-2.5-22b-distilled-UD-Q5_K_XL.gguf")
    args = parser.parse_args()
    if args.pairs < 2 or not torch.xpu.is_available():
        parser.error("requires XPU and at least two repeats")
    model = args.model
    print(f"model={model} qtype={args.qtype}")
    dequant = runpy.run_path(str(APP / "custom_nodes/ComfyUI-GGUF/dequant.py"))["dequantize_tensor"]
    tensors = {t.name: t for t in gguf.GGUFReader(str(model)).tensors}
    shape = (4096, 4096)
    print(f"device={torch.xpu.get_device_name(0)} torch={torch.__version__} threads={torch.get_num_threads()}")
    for tokens, attention in [(480, "attn1"), (1024, "attn2")]:
        pattern = rf"transformer_blocks\.\d+\.{attention}\.to_[kv]\.weight"
        weights = [t for t in tensors.values() if re.fullmatch(pattern, t.name)
                   and t.tensor_type.name == args.qtype and tuple(t.shape) == shape]
        if not weights:
            raise ValueError(f"No square {args.qtype} K/V weight for {attention} in {model}")
        w = weights[0]
        stem = layer = w.name.removesuffix(".weight")
        b = tensors[stem + ".bias"]
        if b.tensor_type.name != "F32" or tuple(b.shape) != (4096,):
            raise ValueError(f"Expected FP32 bias for {stem}")
        packed = torch.from_numpy(w.data.copy()).to("xpu:0")
        packed.tensor_type, packed.tensor_shape = w.tensor_type, shape
        bias = torch.from_numpy(tensors[stem + ".bias"].data.copy()).to(packed.device)
        x = torch.randn((2, tokens, 4096), generator=torch.Generator().manual_seed(42)).to(packed.device)
        routes = {
            "cpu_unpack_upload_linear": lambda: linear(x, dequant(packed, torch.float32), bias),
            "xpu_unpack_linear": lambda: linear(x, decode(packed, shape), bias),
            "direct_packed": lambda: project(x, packed, shape, bias, "direct"),
        }
        if args.qtype == "Q6_K":
            from ffn_decode import decode as decode_ffn
            del routes["direct_packed"]
            routes["xpu_unpack_linear"] = lambda: linear(x, decode_ffn(packed, shape, "Q6_K"), bias)
        ref = routes["cpu_unpack_upload_linear"]().cpu()
        samples = {}
        for name, run in routes.items():
            y = run().cpu()
            diff = y - ref
            rel = float(diff.norm() / ref.norm())
            valid = bool(y.isfinite().all()) and rel <= 1e-4
            print(f"tokens={tokens} layer={layer} mode={name} exact={torch.equal(y,ref)} "
                  f"max_abs={diff.abs().max().item():.6g} relative_L2={rel:.6g} valid={valid}")
            if valid:
                samples[name] = []
        if "cpu_unpack_upload_linear" not in samples:
            raise RuntimeError("invalid reference")
        names = list(samples)
        for i in range(args.pairs):
            offset = i % len(names)
            for name in names[offset:] + names[:offset]:
                torch.xpu.synchronize()
                start = perf_counter()
                out = routes[name]()
                torch.xpu.synchronize()
                samples[name].append((perf_counter()-start)*1000)
                del out
        base = median(samples["cpu_unpack_upload_linear"])
        for name, values in samples.items():
            ms = median(values)
            print(f"tokens={tokens} mode={name} ms={[round(v,2) for v in values]} "
                  f"median_ms={ms:.2f} speedup={base/ms:.3f}x")


if __name__ == "__main__":
    main()
