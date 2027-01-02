"""Time FP16 as a drop-in replacement for FP32 linear after GGUF weight upload."""
import argparse
import importlib.util
from pathlib import Path
from statistics import median
from time import perf_counter

import gguf
import torch
from torch.nn.functional import linear


APP = Path(__file__).resolve().parents[3]
MODEL = APP / "models/diffusion_models/ltx-2.5-22b-distilled-UD-Q5_K_XL.gguf"
LAYER = "transformer_blocks.0.attn1.to_q"


def load_layer(path, layer=LAYER):
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    weight = tensors[layer + ".weight"]
    bias = tensors.get(layer + ".bias")
    expected = {
        LAYER: ((4096, 4096), "Q6_K"),
        "transformer_blocks.0.ff.net.0.proj": ((4096, 16384), "Q6_K"),
        "transformer_blocks.0.ff.net.2": ((16384, 4096), "Q5_K"),
    }
    dims, qtype = expected[layer]
    if (tuple(weight.shape) != dims or weight.tensor_type.name != qtype
            or (bias is not None) != (layer == LAYER)
            or (bias is not None and bias.tensor_type.name != "F32")):
        raise ValueError(f"Unexpected weight or bias for {layer}")
    spec = importlib.util.spec_from_file_location(
        "cup_dequant", APP / "custom_nodes/ComfyUI-GGUF/dequant.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    packed = weight.data.copy(order="C")
    out = torch.empty(dims[::-1], dtype=torch.float32)
    block_size, block_bytes = gguf.GGML_QUANT_SIZES[weight.tensor_type]
    blocks = out.numel() // block_size
    if packed.nbytes != blocks * block_bytes:
        raise ValueError("Packed GGUF size mismatch")
    threads = torch.get_num_threads()
    if qtype == "Q6_K":
        module.iris_native_decoder()(packed.ctypes.data, out.data_ptr(), blocks, False, threads)
    else:
        rc = module.iris_mixed_decoder(weight.tensor_type)(
            weight.tensor_type.value, packed.ctypes.data, out.data_ptr(), blocks, threads)
        if rc:
            raise RuntimeError(f"Native decode failed for {layer}: {rc}")
    return out, torch.from_numpy(bias.data.copy()) if bias is not None else None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--resident", action="store_true",
                        help="Time linear with FP16 and FP32 operands already on the XPU")
    parser.add_argument("--ffn", action="store_true", help="Benchmark both resident FFN projections")
    args = parser.parse_args()
    if args.pairs < 2 or not torch.xpu.is_available():
        parser.error("Requires an available XPU and at least two timing pairs")
    print(f"device={torch.xpu.get_device_name(0)} torch={torch.__version__}")
    if args.ffn:
        args.resident = True
        layers = ["transformer_blocks.0.ff.net.0.proj", "transformer_blocks.0.ff.net.2"]
    else:
        layers = [LAYER]
    total = sum(bench_layer(args, layer) for layer in layers)
    print(f"Projected savings per prediction: {total:.2f} s (10% sampler target: about 5.6 s)")


def bench_layer(args, layer):
    print(f"layer={layer}")
    host_weight, host_bias = load_layer(args.model, layer)
    weight = host_weight.to("xpu:0")
    bias = host_bias.to(weight.device) if host_bias is not None else None
    if args.resident:
        weight16 = host_weight.half().to(weight.device)
        bias16 = host_bias.half().to(weight.device) if host_bias is not None else None
        print(f"mode=resident weight={tuple(weight.shape)} bias={bias is not None}")
    del host_weight, host_bias
    rng = torch.Generator().manual_seed(42)
    savings = 0.0
    cases = [(480, 48)] if args.ffn else [(480, 288), (1024, 96)]
    for tokens, calls in cases:
        host_input = torch.randn((2, tokens, weight.shape[1]), generator=rng)
        x = host_input.to(weight.device)
        if args.resident:
            x16 = host_input.half().to(weight.device)
        del host_input

        cpu_casts = set()

        def cast(t, dtype, name, probe):
            if name not in cpu_casts:
                try:
                    result = t.to(dtype)
                    if probe:
                        torch.xpu.synchronize()
                    return result
                except RuntimeError as exc:
                    if not probe or "UR_RESULT_ERROR_INVALID_ARGUMENT" not in str(exc):
                        raise
                    print(f"tokens={tokens} stage={name} XPU cast failed: {exc}; trying CPU")
                    cpu_casts.add(name)
            result = t.cpu().to(dtype).to(t.device)
            if probe:
                torch.xpu.synchronize()
            return result

        def run(fp16, probe=False):
            if fp16 and args.resident:
                return linear(x16, weight16, bias16)
            if fp16:
                inputs = [cast(t, torch.float16, name, probe) for name, t in
                          (("input_fp16", x), ("weight_fp16", weight), ("bias_fp16", bias))]
                try:
                    out = linear(*inputs)
                    if probe:
                        torch.xpu.synchronize()
                except RuntimeError as exc:
                    raise RuntimeError(f"tokens={tokens} stage=XPU_FP16_linear: {exc}") from exc
                return cast(out, torch.float32, "output_fp32", probe)
            return linear(x, weight, bias)

        # Warm both routes and check their outputs outside the timing window.
        ref = run(False).cpu()
        candidate = run(True, probe=True).cpu().float()
        if not args.resident:
            print(f"tokens={tokens} cpu_casts={sorted(cpu_casts)}")
        if not (ref.isfinite().all() and candidate.isfinite().all()):
            raise ValueError(f"Nonfinite output for {tokens} tokens")
        diff = candidate - ref
        print(f"tokens={tokens} relative_L2={float(diff.norm()/ref.norm()):.6g} "
              f"max_abs={float(diff.abs().max()):.6g}")
        times = {False: [], True: []}
        for pair in range(args.pairs):
            for fp16 in ((False, True) if pair % 2 == 0 else (True, False)):
                torch.xpu.synchronize()
                start = perf_counter()
                y = run(fp16)
                torch.xpu.synchronize()
                times[fp16].append((perf_counter() - start) * 1000)
                del y
        a, b = (median(times[k]) for k in (False, True))
        savings += calls * (a - b) / 1000
        metric = "FP16_resident_ms" if args.resident else "FP16_with_casts_ms"
        print(f"tokens={tokens} calls={calls} pairs={args.pairs} FP32_ms={a:.2f} "
              f"{metric}={b:.2f} ratio={a/b:.3f}")
    return savings


if __name__ == "__main__":
    main()
