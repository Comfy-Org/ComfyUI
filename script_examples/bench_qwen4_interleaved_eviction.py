"""Measure Qwen4 greedy decoding before and after video inference under DynamicVRAM."""

import argparse
import json
import logging
import math
from pathlib import Path
import sys
import time

GIB = 1 << 30
MODES = ("m1", "mtp3", "dflash6", "dflash8")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen4-model", default="qwen4_35b_a3b_nvfp4_w8a8g32.safetensors")
    parser.add_argument("--mtp-path")
    parser.add_argument("--dflash2-path")
    parser.add_argument("--dflash2-quant", choices=("auto", "w8a8_g32", "bf16"), default="auto")
    parser.add_argument("--hc-quant", choices=("bf16", "w8a8_g32"), default="bf16")
    parser.add_argument("--group-size", type=int, choices=(1, 4, 8), default=4)
    parser.add_argument("--modes", default="m1,mtp3,dflash8", help="Comma-separated modes from " + ", ".join(MODES))
    parser.add_argument("--video-model")
    parser.add_argument("--video-loader", choices=("auto", "diffusion_model", "checkpoint"), default="auto")
    parser.add_argument("--synthetic-video-gb", type=float, default=0.0, help="Approximate GiB of synthetic Wan weights")
    parser.add_argument("--video-steps", type=int, default=2)
    parser.add_argument("--cycles", type=int, default=2, help="Video runs following the baseline")
    parser.add_argument("--expert-slab-gb", type=float, help="Total GiB for per-expert caching across target layers")
    parser.add_argument("--max-vram-gb", type=float, default=0.0,
                        help="Simulate a smaller GPU by reserving (total_vram - max_vram_gb) GiB via DynamicVRAM")
    parser.add_argument("--allow-spilling", action="store_true",
                        help="Allow expected block-level eager fallbacks on spilled blocks under tight VRAM caps")
    parser.add_argument("--steady-tokens", type=int, default=128)
    parser.add_argument("--warmup-tokens", type=int, default=24)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--require-eviction", action="store_true", help="Fail if video does not evict Qwen4 pages")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    args.modes = [mode.strip() for mode in args.modes.split(",")]
    if not set(args.modes).issubset(MODES) or len(set(args.modes)) != len(args.modes):
        parser.error("Choose distinct modes from " + ", ".join(MODES))
    if not args.video_model and not 0 < args.synthetic_video_gb < math.inf:
        parser.error("Supply --video-model or a positive --synthetic-video-gb")
    if args.expert_slab_gb is not None and args.expert_slab_gb < 0:
        parser.error("Expert slab budget must be non-negative")
    if min(args.cycles, args.video_steps, args.steady_tokens, args.warmup_tokens) < 1:
        parser.error("Cycles, steps and token counts must be positive")
    if any(mode.startswith("dflash") for mode in args.modes) and not args.dflash2_path:
        parser.error("DFlash2 modes require --dflash2-path")
    return args


# Delay backend imports until after argument parsing and native library initialization.
def _load_qwen(args, device):
    import torch
    import folder_paths
    import comfy.sd as sd
    import comfy.utils as utils
    from comfy.text_encoders.qwen4 import convert_qwen4_hc_to_w8a8_g32

    path = args.qwen4_model
    if not Path(path).is_file():
        path = folder_paths.get_full_path_or_raise("text_encoders", path)
    draft = args.dflash2_path
    if draft and Path(draft).is_dir():
        files = [file for file in Path(draft).iterdir() if file.suffix.lower() in (".safetensors", ".sft")]
        if len(files) != 1:
            raise ValueError("Specify a single DFlash2 checkpoint with --dflash2-path")
        draft = str(files[0])
    options = dict(initial_device=torch.device("cpu"), load_device=device, graph_block_group_size=args.group_size,
                   dflash2_path=draft, dflash2_quant=args.dflash2_quant)
    if args.expert_slab_gb is not None:
        options["expert_slab_budget_bytes"] = int(args.expert_slab_gb * GIB)
    if args.mtp_path:
        weights, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        weights, metadata = utils.convert_old_quants(weights, model_prefix="", metadata=metadata)
        head, head_metadata = utils.load_torch_file(args.mtp_path, safe_load=True, return_metadata=True)
        head, _ = utils.convert_old_quants(head, metadata=head_metadata)
        for key, value in head.items():
            weights["mtp." + key.removeprefix("model.mtp.").removeprefix("mtp.")] = value
        clip = sd.load_text_encoder_state_dicts([weights], clip_type=sd.CLIPType.QWEN4, model_options=options,
                                               tokenizer_data=metadata or {})
    else:
        clip = sd.load_clip([path], clip_type=sd.CLIPType.QWEN4, model_options=options)
    model = clip.cond_stage_model.qwen4.transformer
    if "mtp3" in args.modes and model.mtp is None:
        raise ValueError("mtp3 requires embedded MTP weights or --mtp-path")
    if args.hc_quant == "w8a8_g32":
        convert_qwen4_hc_to_w8a8_g32(model)
    model.persist_cuda_graphs = True
    model.model.enable_block_cuda_graphs = True
    return clip, model


def _synthetic_video(gib, device):
    import torch
    from comfy import model_patcher, ops, supported_models

    # Each Wan block has eight attention projections and two feed-forward projections.
    size = gib * GIB
    dim = 256 if gib < 0.1 else 1024 if gib < 2 else 2048
    layers = max(2, round((size / (2 * dim * dim) - 10) / 16))
    config = supported_models.WAN21_T2V(dict(dim=dim, num_heads=dim // 128, num_layers=layers,
                                             ffn_dim=4 * dim, text_dim=dim, dtype=torch.bfloat16))
    config.custom_operations = ops.manual_cast
    cpu = torch.device("cpu")
    model = config.get_model({}, device=cpu)
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.weight is None:
            module.weight = torch.nn.Parameter(torch.empty(module.out_features, module.in_features, dtype=torch.bfloat16))
            if module.comfy_need_lazy_init_bias:
                module.bias = torch.nn.Parameter(torch.empty(module.out_features, dtype=torch.bfloat16))
    for param in model.parameters():
        param.detach().uniform_(-0.01, 0.01)
    return model_patcher.ModelPatcherDynamic(model, load_device=device, offload_device=cpu)


def _load_video(args, device):
    import torch
    import comfy.sd as sd

    if not args.video_model:
        return _synthetic_video(args.synthetic_video_gb, device)
    loaders = ["diffusion_model", "checkpoint"]
    if args.video_loader == "checkpoint":
        loaders.reverse()
    for loader in loaders:
        try:
            if loader == "checkpoint":
                patcher = sd.load_checkpoint_guess_config(args.video_model, output_clip=False, output_vae=False)[0]
            else:
                patcher = sd.load_diffusion_model(args.video_model)
            if patcher is None:
                raise ValueError("No diffusion model found")
            return patcher
        except torch.OutOfMemoryError:
            raise
        except (ValueError, TypeError, RuntimeError, KeyError, AttributeError, IndexError, AssertionError) as exc:
            if loader == loaders[-1]:
                raise
            logging.warning("%s failed (%s), trying %s", loader, exc, loaders[-1])


def _video_inputs(model, device):
    import torch
    from comfy.utils import pack_latents

    net = model.diffusion_model
    cfg = model.model_config.unet_config
    channels = model.latent_format.latent_channels
    x = torch.randn(1, channels, 4, 16, 16, device=device)
    width = cfg.get("context_in_dim", cfg.get("context_dim", getattr(net, "text_dim", 4096)))
    extra = {}
    if hasattr(net, "audio_inner_dim"):
        width = net.inner_dim + net.audio_inner_dim if net.caption_proj_before_connector else 2 * net.caption_channels
        audio = x.new_zeros(1, net.num_audio_channels, 8, net.audio_frequency_bins)
        x, extra["latent_shapes"] = pack_latents([x, audio])
    elif hasattr(net, "caption_channels"):
        width = net.inner_dim if net.caption_proj_before_connector else net.caption_channels
    else:
        inputs = getattr(net, "in_dim", cfg.get("in_channels", channels))
        if inputs > channels:
            extra["c_concat"] = x.new_zeros(1, inputs - channels, *x.shape[2:])
        if cfg.get("vec_in_dim"):
            extra["y"] = x.new_zeros(1, cfg["vec_in_dim"])
        if cfg.get("guidance_embed"):
            extra["guidance"] = x.new_ones(1)
    return x, x.new_ones(1), dict(c_crossattn=x.new_zeros(1, 16, width), **extra)


def _block_forward(model, device):
    import torch

    # Exercise the loaded projections without requiring architecture-specific conditioning.
    net = model.diffusion_model
    dtype = model.get_dtype_inference()
    ran = False
    for layer in net.modules():
        if hasattr(layer, "in_features") and hasattr(layer, "out_features"):
            layer(torch.randn(1, 512, layer.in_features, device=device, dtype=dtype))
            ran = True
    if not ran:
        raise ValueError("No video transformer projections found")


def _run_video_model_step(video_patcher, steps=2):
    import torch
    import comfy.model_management as mm

    mm.load_models_gpu([video_patcher])
    device = video_patcher.load_device
    model = video_patcher.model
    path = "full_apply_model"
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for i in range(steps):
        if path == "full_apply_model":
            try:
                if i == 0:
                    x, sigma, cond = _video_inputs(model, device)
                model.apply_model(x, sigma, **cond)
                continue
            except torch.OutOfMemoryError:
                raise
            except (KeyError, TypeError, AttributeError, ValueError, IndexError, RuntimeError, AssertionError) as exc:
                logging.warning("Video conditioning failed (%s), using block_forward", exc)
                path = "block_forward"
        _block_forward(model, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(video_path=path, video_step_ms=1000 * (time.perf_counter() - start) / steps)


def _vbar_bytes(patcher):
    vbar = patcher.model.dynamic_vbars.get(patcher.load_device)
    return vbar.loaded_size() if vbar is not None else 0


def _generate(model, prompt, mode, count, dtype):
    return model.generate(
        embeds=model.model.embed_tokens(prompt, out_dtype=dtype), initial_input_ids=prompt,
        execution_dtype=dtype, do_sample=False, stop_tokens=[], max_length=count,
        mtp=3 if mode == "mtp3" else False,
        spec_mode="dflash2" if mode.startswith("dflash") else None,
        dflash2_block_size=int(mode[-1]) if mode.startswith("dflash") else None,
    )


def _decode(model, prompt, counters, mode, count):
    import torch

    counters.reset()
    start = time.perf_counter()
    tokens = _generate(model, prompt, mode, count, torch.bfloat16)
    torch.cuda.synchronize(prompt.device)
    elapsed = time.perf_counter() - start
    return tokens, dict(seconds=elapsed, tok_s=len(tokens) / elapsed, tokens=len(tokens),
                        whole_graph_captures=counters.whole_graph_captures, whole_graph_replays=counters.whole_graph_replays,
                        block_captures=counters.graph_block_captures, block_replays=counters.graph_block_replays,
                        tail_captures=counters.tail_graph_captures, tail_replays=counters.tail_graph_replays,
                        eager_fb=counters.graph_block_eager_fallbacks, mtp_steps=counters.mtp_steps,
                        dflash2_steps=counters.dflash2_steps, expert_slab_hits=counters.expert_slab_hits,
                        expert_slab_misses=counters.expert_slab_misses, expert_slab_evictions=counters.expert_slab_evictions,
                        expert_slab_bytes_transferred=counters.expert_slab_bytes_transferred)


def _benchmark(args, device):
    import torch
    from comfy import model_management as mm, ops
    from comfy.text_encoders.qwen4 import Qwen4Experts, attach_qwen4_execution_counters

    clip, model = _load_qwen(args, device)
    patcher = clip.patcher
    video = _load_video(args, device)
    if any(not p.is_dynamic() or p.load_device != device for p in (patcher, video)):
        raise RuntimeError("Qwen4 and video must both use DynamicVRAM on the same device")
    counters = attach_qwen4_execution_counters(model)
    batches = clip.tokenize("Write a detailed guide to photographing a moving subject.")["qwen4"]
    prompt = torch.tensor([[token for token, *_ in batch] for batch in batches], device=device)
    ples = [layer.ple for layer in model.model.layers if layer.ple is not None]
    baseline = {}
    cycles = []
    failures = []

    target = model.model
    banks = [module for module in model.modules() if isinstance(module, Qwen4Experts)]
    cap = torch.cuda.get_device_properties(device).total_memory
    if args.max_vram_gb > 0:
        cap = min(cap, int(args.max_vram_gb * GIB))

    def snapshot():
        graphs = dict(blocks=len(target._block_graphs), post=sum(e.get("post_graph") is not None for e in target._block_graphs.values()),
                      tails=int(target._tail_graph is not None) + sum(e is not None for e, _ in target._other_tails.values()),
                      whole=int(target._whole_graph is not None) + len(target._whole_verify_graphs),
                      commits=sum(len(b.get("commit_graphs") or ()) for b in target._decode_graph_buffers.values()),
                      slots=int("graph" in (target._slot_buffers or {})),
                      mtp=int(model._mtp_draft_graph is not None) + int(model._mtp_sync_graph is not None))
        return dict(pinned_host_bytes=sum(bank.pinned_host_bytes() for bank in banks),
                    slabs_alive=sum(bank.slab is not None for bank in banks),
                    routing_tables_alive=sum(bank._tier_slot_cache is not None for bank in banks),
                    graph_counts=graphs, allocated_bytes=torch.cuda.memory_allocated(device),
                    reserved_bytes=torch.cuda.memory_reserved(device))

    def cache_empty():
        return all(ple.gpu_cache is None for ple in ples)

    def check(condition, reason):
        if not condition:
            failures.append(f"Cycle {cycle} {reason}")

    def check_video_cache(module, inputs):
        check(cache_empty(), "PLE cache retained during video forward")

    try:
        for cycle in range(args.cycles + 1):
            record = {"cycle": cycle, "modes": {}}
            cycles.append(record)
            if cycle:
                before = _vbar_bytes(patcher)
                record["free_before_video_gib"] = torch.cuda.mem_get_info(device)[0] / GIB
                with video.model.diffusion_model.register_forward_pre_hook(check_video_cache):
                    record.update(_run_video_model_step(video, args.video_steps))
                after = _vbar_bytes(patcher)
                loaded = _vbar_bytes(video)
                record.update(qwen4_vbar_before_gib=before / GIB, qwen4_vbar_after_video_gib=after / GIB,
                              evicted_gib=(before - after) / GIB, evicted_pct=100 * (before - after) / before if before else 0,
                              video_vbar_loaded_gib=loaded / GIB, free_during_video_gib=torch.cuda.mem_get_info(device)[0] / GIB,
                              video_ple_cache_empty=cache_empty())
                required = args.require_eviction or before + video.model_size() > cap
                record.update(eviction_required=required, coexistence=before == after and loaded > 0)
                check(loaded > 0, "no resident video pages")
                if required:
                    check(before > after, "video did not evict Qwen4 pages")
                check(record["video_ple_cache_empty"], "PLE cache retained during video")
                video.unpatch_model(torch.device("cpu"), unpatch_weights=True)
                mm.reset_cast_buffers()
                mm.soft_empty_cache()
                check(video.loaded_size() == 0, "video weights retained")
            torch.cuda.synchronize(device)
            mm.soft_empty_cache()
            start = time.perf_counter()
            mm.load_models_gpu([patcher])
            with ops.use_quantized_matmul(clip.cond_stage_model, device):
                for mode in args.modes:
                    warm_tokens, warm = _decode(model, prompt, counters, mode, args.warmup_tokens)
                    warm["ple_cache_empty"] = cache_empty()
                    if mode == args.modes[0]:
                        record["cold_recovery_s"] = time.perf_counter() - start
                    tokens, steady = _decode(model, prompt, counters, mode, args.steady_tokens)
                    steady["ple_cache_empty"] = cache_empty()
                    for phase, stats in (("warmup", warm), ("steady", steady)):
                        check(not stats["whole_graph_captures"] and not stats["whole_graph_replays"],
                              f"{mode} {phase} used whole-model graphs")
                        check(stats["ple_cache_empty"], f"{mode} {phase} retained PLE cache")
                    check(len(warm_tokens) == args.warmup_tokens, f"{mode} short warmup")
                    if not args.allow_spilling:
                        check(steady["eager_fb"] == 0, f"{mode} steady eager fallback")
                    check(steady["block_replays"] > 0, f"{mode} no block replay")
                    if mode == args.modes[0] and (not cycle or record["evicted_gib"] > 0):
                        check(warm["block_captures"] + steady["block_captures"] > 0, f"{mode} no block capture")
                    if mode != "m1":
                        key = "mtp_steps" if mode == "mtp3" else "dflash2_steps"
                        check(steady[key] > 0, f"{mode} speculative decoding inactive")
                    if not cycle:
                        baseline[mode] = tokens, steady["tok_s"]
                    reference, rate = baseline[mode]
                    matches = sum(a == b for a, b in zip(tokens, reference))
                    check(len(tokens) == matches == args.steady_tokens, f"{mode} token parity {matches}/{args.steady_tokens}")
                    record["modes"][mode] = dict(warmup=warm, steady=steady, matching_tokens=matches,
                                                 recovery_ratio=steady["tok_s"] / rate if rate else None)
            record.update(free_gib=torch.cuda.mem_get_info(device)[0] / GIB, qwen4_vbar_bytes=_vbar_bytes(patcher), **snapshot())
            check(record["qwen4_vbar_bytes"] > 0, "no resident Qwen4 pages")
            if args.allow_spilling:
                if cycle >= 2:
                    growth = record["qwen4_vbar_bytes"] - cycles[1]["qwen4_vbar_bytes"]
                    check(growth <= 0, f"qwen4_vbar_bytes grew by {growth} bytes since Cycle 1")
            else:
                growth = record["qwen4_vbar_bytes"] - cycles[0]["qwen4_vbar_bytes"]
                check(growth <= 0, f"qwen4_vbar_bytes grew by {growth} bytes")
            # The first video run allocates its cuBLAS workspace.
            if args.strict and cycle >= 2:
                growth = record["allocated_bytes"] - cycles[1]["allocated_bytes"]
                check(growth == 0, f"allocated_bytes changed by {growth} bytes since Cycle 1")
    finally:
        mm.unload_all_models()
        torch.cuda.synchronize(device)
        final = snapshot()
    remaining = patcher.loaded_size()
    for key in ("slabs_alive", "routing_tables_alive", "pinned_host_bytes"):
        check(final[key] == 0, f"{key}={final[key]} after unload")
    check(not any(final["graph_counts"].values()), "CUDA graphs retained after unload")
    check(remaining == 0, f"{remaining} bytes after unload")
    return dict(cycles=cycles, failures=failures, after_unload=final, final_loaded_bytes=remaining, final_loaded_gib=remaining / GIB,
                final_free_gib=torch.cuda.mem_get_info(device)[0] / GIB)


def main():
    args = _parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")
    import comfy_aimdo.control as aimdo

    device = torch.device("cuda", torch.cuda.current_device())
    headroom = None
    if args.max_vram_gb > 0:
        from comfy import cli_args
        total_gib = torch.cuda.get_device_properties(device).total_memory / GIB
        if args.max_vram_gb < total_gib:
            cli_args.args.reserve_vram = max(0.0, total_gib - args.max_vram_gb)
            headroom = int(cli_args.args.reserve_vram * GIB)
    if not aimdo.init(simple_vram_headroom=headroom) or not aimdo.init_device(device.index):
        raise SystemExit("Could not initialize DynamicVRAM")
    from comfy import memory_management, model_patcher

    memory_management.aimdo_enabled = True
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    with torch.set_grad_enabled(False):
        result = _benchmark(args, device)
    total_gib = torch.cuda.get_device_properties(device).total_memory / GIB
    result["gpu_total_gib"] = total_gib
    result["max_vram_gb"] = args.max_vram_gb if args.max_vram_gb > 0 else total_gib
    result["options"] = vars(args)
    report = json.dumps(result, indent=2, default=str)
    sys.stdout.write(report + "\n")
    if args.json_out:
        args.json_out.write_text(report + "\n", encoding="utf-8")
    return int((args.strict and bool(result["failures"])) or (args.require_eviction and any(
        cycle["evicted_gib"] <= 0 for cycle in result["cycles"][1:])))


if __name__ == "__main__":
    sys.exit(main())
