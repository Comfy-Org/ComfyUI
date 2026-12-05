"""Private single-sampler experiment: one future CPU-decoded weight, no LoRA."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import logging
import sys
from time import perf_counter
from unittest.mock import patch

import gguf
import torch
from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced

_execute = SamplerCustomAdvanced.execute


class PrefetchSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"noise": ("NOISE",), "guider": ("GUIDER",),
                             "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
                             "latent_image": ("LATENT",)}}

    RETURN_TYPES = ("LATENT", "LATENT")
    FUNCTION = "run"
    CATEGORY = "benchmark"

    def run(self, noise, guider, sampler, sigmas, latent_image):
        ops, = [m for m in sys.modules.copy().values()
                if getattr(m, "__file__", None)
                and Path(m.__file__).name == "ops.py"
                and hasattr(m, "GGMLLayer")]
        dq = sys.modules[ops.dequantize_tensor.__module__]
        original = ops.dequantize_tensor
        predict = guider.predict_noise
        default_decode_threads = torch.get_num_threads()
        raw_decode_threads = os.environ.get("LTX25_IRIS_PREFETCH_THREADS")
        try:
            decode_threads = (default_decode_threads if raw_decode_threads is None
                              else int(raw_decode_threads))
        except ValueError as exc:
            raise ValueError("LTX25_IRIS_PREFETCH_THREADS must be a positive integer") from exc
        if decode_threads < 1:
            raise ValueError("LTX25_IRIS_PREFETCH_THREADS must be a positive integer")
        logging.info("Iris prefetch decode threads: %d (PyTorch default: %d)",
                     decode_threads, default_decode_threads)
        async_d2h = os.environ.get("LTX25_IRIS_PREFETCH_ASYNC_D2H") == "1"
        async_d2h_active = async_d2h
        logging.info("Iris prefetch async XPU-to-host staging: %s",
                     "enabled" if async_d2h else "disabled")
        supported = {gguf.GGMLQuantizationType[n] for n in
                     ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")}
        # Resolve ctypes signatures in the main thread before the worker starts.
        dq.iris_native_decoder()
        for qtype in supported - {gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K}:
            dq.iris_mixed_decoder(qtype)
        plan = []
        current = []
        pending = None
        index = 0
        hits = 0
        wait_seconds = 0.0
        host_wait_seconds = 0.0
        decode_seconds = 0.0
        copy_submit_seconds = 0.0
        host_to_xpu_enqueue_seconds = 0.0
        host_to_xpu_wait_seconds = 0.0
        async_copy_fallbacks = 0
        pinned_output_fallbacks = 0
        copy_stream = None
        copy_stream_device = None
        inflight_host_weights = []

        def eligible(t, dtype, dequant_dtype):
            return (t.device.type == "xpu" and dtype == torch.float32
                    and not guider.model_patcher.model.model_lowvram
                    and dequant_dtype in (None, torch.float16)
                    and getattr(t, "tensor_type", None) in supported
                    and not getattr(t, "patches", [])
                    and t.data.dtype == torch.uint8 and t.data.is_contiguous()
                    and t.numel() // gguf.GGML_QUANT_SIZES[t.tensor_type][1]
                    * gguf.GGML_QUANT_SIZES[t.tensor_type][0] * 4 <= 512 * 2**20)

        def signature(t):
            return (t.data_ptr(), tuple(t.tensor_shape), t.tensor_type)

        def decode_host(t, packed=None, ready_event=None):
            # In async D2H mode, the copy was queued on its own XPU stream before
            # the current layer's matmul is enqueued. Wait for that copy here,
            # off the inference thread, then unpack on the CPU worker.
            nonlocal host_wait_seconds, decode_seconds
            if packed is None:
                copy_start = perf_counter()
                packed = t.data.as_subclass(torch.Tensor).cpu()
                host_wait_seconds += perf_counter() - copy_start
            elif ready_event is not None:
                copy_start = perf_counter()
                ready_event.synchronize()
                host_wait_seconds += perf_counter() - copy_start
            qtype = t.tensor_type
            block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
            blocks = packed.numel() // type_size
            try:
                weight = torch.empty(blocks * block_size, dtype=torch.float32,
                                     pin_memory=async_d2h_active).view(t.tensor_shape)
                weight_is_pinned = weight.is_pinned()
            except RuntimeError:
                weight = torch.empty(blocks * block_size, dtype=torch.float32).view(t.tensor_shape)
                weight_is_pinned = False
            decode_start = perf_counter()
            if qtype in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K):
                dq.iris_native_decoder()(packed.data_ptr(), weight.data_ptr(), blocks,
                                        qtype == gguf.GGMLQuantizationType.Q4_K,
                                        decode_threads)
            else:
                rc = dq.iris_mixed_decoder(qtype)(qtype.value, packed.data_ptr(),
                                                weight.data_ptr(), blocks, decode_threads)
                if rc != 0:
                    raise RuntimeError(f"Native decode failed: {qtype}")
            decode_seconds += perf_counter() - decode_start
            return weight, weight_is_pinned

        def release_completed_host_weights():
            # Pinned CPU tensors used for nonblocking H2D must remain alive
            # until their transfer event completes. Bound the retained list.
            while inflight_host_weights and inflight_host_weights[0][0].query():
                inflight_host_weights.pop(0)
            if len(inflight_host_weights) >= 4:
                event, _ = inflight_host_weights.pop(0)
                wait_start = perf_counter()
                event.synchronize()
                nonlocal host_to_xpu_wait_seconds
                host_to_xpu_wait_seconds += perf_counter() - wait_start

        def submit_decode(t):
            nonlocal copy_stream, copy_stream_device, copy_submit_seconds
            nonlocal async_copy_fallbacks, async_d2h_active
            if not async_d2h_active:
                return pool.submit(decode_host, t)

            submit_start = perf_counter()
            raw = t.data.as_subclass(torch.Tensor)
            host = None
            try:
                if copy_stream is None:
                    copy_stream = torch.xpu.Stream(device=t.device)
                    copy_stream_device = t.device
                elif copy_stream_device != t.device:
                    raise RuntimeError("one prefetch sampler cannot stage weights from multiple XPU devices")
                host = torch.empty(raw.shape, dtype=raw.dtype, device="cpu", pin_memory=True)
                ready_event = torch.xpu.Event()
                with torch.xpu.stream(copy_stream):
                    host.copy_(raw, non_blocking=True)
                    ready_event.record(copy_stream)
            except Exception as exc:
                # Keep the experiment usable on runtimes that cannot allocate
                # pinned host buffers. Make fallback visible in the benchmark.
                async_copy_fallbacks += 1
                async_d2h_active = False
                if copy_stream is not None:
                    try:
                        copy_stream.synchronize()
                    except Exception:
                        pass
                logging.warning("Iris async D2H staging unavailable; using synchronous worker copy: %s",
                                exc)
                copy_submit_seconds += perf_counter() - submit_start
                return pool.submit(decode_host, t)
            copy_submit_seconds += perf_counter() - submit_start
            return pool.submit(decode_host, t, host, ready_event)

        with ThreadPoolExecutor(max_workers=1) as pool:
            def decode(t, dtype=None, dequant_dtype=None):
                nonlocal pending, index, hits, wait_seconds
                nonlocal host_to_xpu_enqueue_seconds, pinned_output_fallbacks
                if not eligible(t, dtype, dequant_dtype):
                    return original(t, dtype, dequant_dtype)
                release_completed_host_weights()
                current.append(t)
                matched = (index < len(plan) and signature(t) == signature(plan[index]))
                if pending is not None and matched:
                    start = perf_counter()
                    host, host_is_pinned = pending.result()
                    wait_seconds += perf_counter() - start
                    pending = None
                    copy_start = perf_counter()
                    if host_is_pinned:
                        result = host.to(t.device, non_blocking=True)
                        copied = torch.xpu.Event()
                        copied.record(torch.xpu.current_stream(t.device))
                        inflight_host_weights.append((copied, host))
                    else:
                        result = host.to(t.device)
                        if async_d2h_active:
                            pinned_output_fallbacks += 1
                    host_to_xpu_enqueue_seconds += perf_counter() - copy_start
                    hits += 1
                else:
                    if pending is not None:
                        pending.result()
                        pending = None
                    result = original(t, dtype, dequant_dtype)
                index += 1
                if matched and index < len(plan):
                    pending = submit_decode(plan[index])
                return result

            def prediction(*args, **kwargs):
                nonlocal plan, current, pending, index
                index = 0
                current = []
                if plan:
                    pending = submit_decode(plan[0])
                try:
                    return predict(*args, **kwargs)
                finally:
                    if pending is not None:
                        pending.result()
                        pending = None
                    plan = current

            try:
                with patch.object(ops, "dequantize_tensor", decode), patch.object(guider, "predict_noise", prediction):
                    result = _execute(noise, guider, sampler, sigmas, latent_image).result
            finally:
                for event, _ in inflight_host_weights:
                    wait_start = perf_counter()
                    event.synchronize()
                    host_to_xpu_wait_seconds += perf_counter() - wait_start
        logging.info("Single-weight prefetch: hits=%d, CPU future wait=%.3fs", hits, wait_seconds)
        logging.info("Iris prefetch stages: D2H worker wait=%.3fs, CPU-decode=%.3fs, "
                     "D2H submit=%.3fs, H2D enqueue=%.3fs, H2D wait=%.3fs, async-D2H fallbacks=%d, "
                     "pinned-output fallbacks=%d",
                     host_wait_seconds, decode_seconds, copy_submit_seconds,
                     host_to_xpu_enqueue_seconds, host_to_xpu_wait_seconds,
                     async_copy_fallbacks, pinned_output_fallbacks)
        return result
