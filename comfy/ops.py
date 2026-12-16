"""
    This file is part of ComfyUI.
    Copyright (C) 2024 Stability AI

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import os
import torch
import logging
import contextlib
import dataclasses
import inspect
import comfy.model_management
from comfy.cli_args import args, PerformanceFeature
import comfy.float
import json
import comfy.memory_management
import comfy.pinned_memory
import comfy.rmsnorm
import comfy.utils

import comfy_aimdo.model_vbar
import comfy_aimdo.torch

def run_every_op():
    if torch.compiler.is_compiling():
        return

    comfy.model_management.throw_exception_if_processing_interrupted()

def gqa_repeat_factor(query_heads, key_heads, value_heads):
    if key_heads != value_heads:
        raise ValueError(f"Key/value head count mismatch for GQA: {key_heads} != {value_heads}")
    if query_heads == key_heads:
        return 1
    if query_heads % key_heads != 0:
        raise ValueError(f"Query heads must be divisible by key/value heads for GQA: {query_heads} vs {key_heads}")
    return query_heads // key_heads

def repeat_kv_for_gqa(k, v, query_heads, head_dim):
    n_rep = gqa_repeat_factor(query_heads, k.shape[head_dim], v.shape[head_dim])
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=head_dim)
        v = v.repeat_interleave(n_rep, dim=head_dim)
    return k, v

def scaled_dot_product_attention(q, k, v, *args, **kwargs):
    attn_mask = args[0] if len(args) > 0 else kwargs.get("attn_mask")
    if kwargs.get("enable_gqa", False) and attn_mask is not None:
        k, v = repeat_kv_for_gqa(k, v, q.shape[-3], -3)
        kwargs["enable_gqa"] = False
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)


try:
    if torch.cuda.is_available():
        from torch.nn.attention import SDPBackend, sdpa_kernel
        if "set_priority" in inspect.signature(sdpa_kernel).parameters:
            SDPA_BACKEND_PRIORITY = [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]

            SDPA_CONTIGUOUS_KV_L2_SIZE = 0
            if comfy.model_management.is_amd():
                props = torch.cuda.get_device_properties(comfy.model_management.get_torch_device())
                if props.gcnArchName.split(':')[0] == "gfx1151":  # aotriton gets a lot slower once one head of the strided k/v doesn't fit in L2
                    SDPA_CONTIGUOUS_KV_L2_SIZE = props.L2_cache_size

            def scaled_dot_product_attention(q, k, v, *args, **kwargs):
                if q.nelement() < 1024 * 128:  # arbitrary number, for small inputs cudnn attention seems slower
                    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)
                attn_mask = args[0] if len(args) > 0 else kwargs.get("attn_mask")
                if kwargs.get("enable_gqa", False) and attn_mask is not None and not comfy.model_management.is_nvidia():
                    k, v = repeat_kv_for_gqa(k, v, q.shape[-3], -3)
                    kwargs["enable_gqa"] = False
                if SDPA_CONTIGUOUS_KV_L2_SIZE and sum(t.shape[-2] * t.shape[-1] for t in (k, v) if not t.is_contiguous()) * k.element_size() > SDPA_CONTIGUOUS_KV_L2_SIZE:
                    k, v = k.contiguous(), v.contiguous()
                with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True):
                    if kwargs.get("enable_gqa", False) and attn_mask is not None and q.shape[-3] != k.shape[-3]:
                        dropout_p = args[1] if len(args) > 1 else kwargs.get("dropout_p", 0.0)
                        is_causal = args[2] if len(args) > 2 else kwargs.get("is_causal", False)
                        params = torch.backends.cuda.SDPAParams(q, k, v, attn_mask, dropout_p, is_causal, True)
                        supports_native_gqa = (
                            torch.backends.cuda.can_use_flash_attention(params)
                            or torch.backends.cuda.can_use_cudnn_attention(params)
                            or torch.backends.cuda.can_use_efficient_attention(params)
                        )
                        if not supports_native_gqa:
                            k, v = repeat_kv_for_gqa(k, v, q.shape[-3], -3)
                            kwargs["enable_gqa"] = False
                    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)
        else:
            logging.warning("Torch version too old to set sdpa backend priority.")
except (ModuleNotFoundError, TypeError):
    logging.warning("Could not set sdpa backend priority.")

NVIDIA_MEMORY_CONV_BUG_WORKAROUND = False
try:
    if comfy.model_management.is_nvidia():
        cudnn_version = torch.backends.cudnn.version()
        if (cudnn_version >= 91002 and cudnn_version < 91500) and comfy.model_management.torch_version_numeric >= (2, 9) and comfy.model_management.torch_version_numeric <= (2, 10):
            #TODO: change upper bound version once it's fixed'
            NVIDIA_MEMORY_CONV_BUG_WORKAROUND = True
            logging.info("working around nvidia conv3d memory bug.")
except:
    pass

cast_to = comfy.model_management.cast_to #TODO: remove once no more references

def cast_to_input(weight, input, non_blocking=False, copy=True):
    return comfy.model_management.cast_to(weight, input.dtype, input.device, non_blocking=non_blocking, copy=copy)


def materialize_meta_param(s, param_keys):
    for param_key in param_keys:
        param = getattr(s, param_key, None)
        if param is not None and getattr(param, "is_meta", False) and not hasattr(param.untyped_storage(), "_comfy_tensor_file_slice"):
            setattr(s, param_key, torch.nn.Parameter(torch.zeros(param.shape, dtype=param.dtype), requires_grad=param.requires_grad))


def vbar_above_watermark(s):
    # prefetch ring manages residency itself, hands off
    if getattr(s, "_prefetch", None) is not None:
        return False
    vbar, alloc, size = s._v
    return alloc - vbar.base_addr + size > vbar.get_watermark() * (32 << 20)  # watermark is in VBAR pages


# FIXME: add n=1 cache hit fast path
def cast_modules_with_vbar(comfy_modules, dtype, device, bias_dtype, non_blocking, return_faulted=False):
    offload_stream = None
    cast_buffer = None
    cast_buffer_offset = 0
    if return_faulted:
        fully_faulted = all(not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias"))

    def ensure_offload_stream(module, required_size, check_largest):
        nonlocal offload_stream
        nonlocal cast_buffer

        if offload_stream is None:
            offload_stream = comfy.model_management.get_offload_stream(device)
        if offload_stream is None or not check_largest or len(comfy_modules) != 1:
            return

        current_size = 0 if cast_buffer is None else cast_buffer.size()
        if current_size < required_size and module is comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT[0]:
            offload_stream = comfy.model_management.get_offload_stream(device)
            cast_buffer = None
        if required_size > comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT[1]:
            comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT = (module, required_size)

    def get_cast_buffer(buffer_size):
        nonlocal offload_stream
        nonlocal cast_buffer
        nonlocal cast_buffer_offset

        if buffer_size == 0:
            return None

        if offload_stream is None:
            return torch.empty((buffer_size,), dtype=torch.uint8, device=device)

        cast_buffer = comfy.model_management.get_aimdo_cast_buffer(offload_stream, device)
        buffer = comfy_aimdo.torch.aimdo_to_tensor(cast_buffer.get(buffer_size, cast_buffer_offset), device)
        cast_buffer_offset += buffer_size
        return buffer

    group_faults = set()
    dropped_groups = []
    for s in comfy_modules:
        group = s._combined_linear
        if group is not None and group._v_weight is not None and len(comfy_modules) == 1:
            group._v_weight = None
            for m in group.linears:
                m._v_signature = None
        if group is None or group._v_weight is None:
            signature = comfy_aimdo.model_vbar.vbar_fault(s._v)
            s._prefetch = {
                "signature": signature,
                "resident": comfy_aimdo.model_vbar.vbar_signature_compare(signature, s._v_signature),
            }
        else:
            # A combined group's members hold each other's bytes, so one member's miss
            # is a miss for all of them. Fault the peers now; each keeps that fault's
            # pin as its own, so every member must be in comfy_modules. An uncombined
            # group's members fault individually above, which also keeps the
            # single-module cast path from pinning peers it never releases.
            if s not in group_faults:
                for m in group.linears:
                    signature = comfy_aimdo.model_vbar.vbar_fault(m._v)
                    m._prefetch = {
                        "signature": signature,
                        "resident": comfy_aimdo.model_vbar.vbar_signature_compare(signature, m._v_signature),
                    }
                    group_faults.add(m)
                if not all(m._prefetch["resident"] for m in group.linears):
                    # Dropped after the loop: a member that already holds its group fault
                    # must not fall into the uncombined branch and take a second pin.
                    dropped_groups.append(group)
                    for m in group.linears:
                        m._prefetch["resident"] = False
            group_faults.remove(s)
        prefetch = s._prefetch
        signature = prefetch["signature"]
        resident = prefetch["resident"]
        if return_faulted and (signature is None or not resident):
            fully_faulted = False

        if resident:
            continue

        materialize_meta_param(s, ["weight", "bias"])
        xfer_dest = comfy_aimdo.torch.aimdo_to_tensor(s._v, device) if signature is not None else None
        cast_geometry = comfy.memory_management.tensors_to_geometries([ s.weight, s.bias ])
        cast_dest = None
        needs_cast = False

        xfer_source = [ s.weight, s.bias ]
        fast_disk = s._pin_state["fast_disk"]
        subset = "weights-fast" if fast_disk else "weights"
        pin = comfy.pinned_memory.get_pin(s, subset=subset)
        if pin is None and not fast_disk:
            loaded_pin = comfy.pinned_memory.get_pin(s, subset="weights-loaded")
            if loaded_pin is not None or signature is not None:
                subset = "weights-loaded"
                pin = loaded_pin
        if pin is not None:
            xfer_source = [ pin ]

        for data, geometry in zip([ s.weight, s.bias ], cast_geometry):
            if data is None:
                continue
            if data.dtype != geometry.dtype:
                needs_cast = True
                cast_dest = xfer_dest
                xfer_dest = None
                break

        dest_size = comfy.memory_management.vram_aligned_size(xfer_source)
        ensure_offload_stream(s, dest_size if xfer_dest is None else 0, True)
        if xfer_dest is None:
            xfer_dest = get_cast_buffer(dest_size)

        def cast_maybe_lowvram_patch(xfer_source, xfer_dest, stream, xfer_dest2=None):
            if xfer_source is not None:
                if getattr(xfer_source, "is_lowvram_patch", False):
                    if xfer_dest is not None:
                        xfer_source.prepare(xfer_dest, stream, copy=True, commit=False)
                        xfer_source = [ xfer_dest ]
                        xfer_dest = xfer_dest2
                        xfer_dest2 = None
                    elif xfer_dest2 is not None:
                        xfer_source.prepare(xfer_dest2, stream, copy=True, commit=False)
                        return
                    else:
                        return
                comfy.model_management.cast_to_gathered(xfer_source, xfer_dest, non_blocking=non_blocking, stream=stream, r2=xfer_dest2)

        def handle_pin(m, pin, source, dest, subset="weights", size=None):
            if pin is not None:
                cast_maybe_lowvram_patch([pin], dest, offload_stream)
                return
            if signature is None or not fast_disk or args.high_ram:
                comfy.pinned_memory.pin_memory(m, subset=subset, size=size)
                pin = comfy.pinned_memory.get_pin(m, subset=subset)
            cast_maybe_lowvram_patch(source, pin, offload_stream, xfer_dest2=dest)

        if not isinstance(s, WritableWeight) or s.read_before_write:
            handle_pin(s, pin, xfer_source, xfer_dest, subset=subset, size=dest_size)

        for param_key in ("weight", "bias"):
            lowvram_source = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_source is not None:
                ensure_offload_stream(s, cast_buffer_offset, False)
                lowvram_size = lowvram_source.memory_required()
                lowvram_dest = get_cast_buffer(lowvram_size)
                lowvram_source.prepare(lowvram_dest, None, copy=False, commit=True)

                subset = "patches-fast" if fast_disk else "patches"
                pin = comfy.pinned_memory.get_pin(lowvram_source, subset=subset)
                if pin is None and not fast_disk:
                    loaded_pin = comfy.pinned_memory.get_pin(lowvram_source, subset="patches-loaded")
                    if loaded_pin is not None:
                        subset = "patches-loaded"
                        pin = loaded_pin
                    elif signature is not None:
                        subset = "patches-loaded"
                handle_pin(lowvram_source, pin, lowvram_source, lowvram_dest, subset=subset, size=lowvram_size)


        prefetch["xfer_dest"] = xfer_dest
        prefetch["cast_dest"] = cast_dest
        prefetch["cast_geometry"] = cast_geometry
        prefetch["needs_cast"] = needs_cast

    for group in dropped_groups:
        group._v_weight = None
    if return_faulted:
        return offload_stream, fully_faulted
    return offload_stream


def resolve_cast_module_with_vbar(s, dtype, device, bias_dtype, compute_dtype, want_requant, return_weights=True):

    prefetch = getattr(s, "_prefetch", None)
    resident = prefetch["resident"]

    if resident:
        weight = s._v_weight
        bias = s._v_bias
    else:
        xfer_dest = prefetch["xfer_dest"]
        if prefetch["needs_cast"]:
            cast_dest = prefetch["cast_dest"] if prefetch["cast_dest"] is not None else torch.empty((comfy.memory_management.vram_aligned_size(prefetch["cast_geometry"]),), dtype=torch.uint8, device=device)
            for pre_cast, post_cast in zip(comfy.memory_management.interpret_gathered_like([s.weight, s.bias ], xfer_dest),
                                           comfy.memory_management.interpret_gathered_like(prefetch["cast_geometry"], cast_dest)):
                if post_cast is not None:
                    post_cast.copy_(pre_cast)
            xfer_dest = cast_dest

        params = comfy.memory_management.interpret_gathered_like(prefetch["cast_geometry"], xfer_dest)
        weight = params[0]
        bias = params[1]
        if prefetch["signature"] is not None:
            s._v_weight = weight
            s._v_bias = bias
            s._v_relayout = False
        s._v_signature = None

    def post_cast(s, param_key, x, dtype, resident, update_weight):
        lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
        fns = getattr(s, param_key + "_function", [])

        if x is None:
            return None

        orig = x

        def to_dequant(tensor, dtype):
            tensor = tensor.to(dtype=dtype)
            if isinstance(tensor, QuantizedTensor):
                tensor = tensor.dequantize()
            return tensor

        if (return_weights and orig.dtype != dtype) or len(fns) > 0:
            x = to_dequant(x, dtype)
        if not resident and lowvram_fn is not None:
            x = to_dequant(x, dtype if compute_dtype is None else compute_dtype)
            x = lowvram_fn(x)
            if (want_requant and len(fns) == 0 or update_weight):
                seed = comfy.utils.string_to_seed(s.seed_key)
                if isinstance(orig, QuantizedTensor):
                    y = orig.requantize_from_float(x, scale="recalculate", stochastic_rounding=seed)
                else:
                    y = comfy.float.stochastic_rounding(x, orig.dtype, seed=seed)
            if want_requant and len(fns) == 0:
                x = y
            if update_weight:
                orig.copy_(y)
        for f in fns:
            x = f(x)
        return x

    update_weight = prefetch["signature"] is not None
    weight = post_cast(s, "weight", weight, dtype, prefetch["resident"], update_weight)
    if bias is not None:
        bias = post_cast(s, "bias", bias, bias_dtype, prefetch["resident"], update_weight)

    if not resident:
        s._v_signature = prefetch["signature"]
    if prefetch["signature"] is not None:
        prefetch["resident"] = True

    return (weight, bias) if return_weights else None


def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None, offloadable=False, compute_dtype=None, want_requant=False):
    # NOTE: offloadable=False is a legacy mode and if you are a custom node author reading this please pass
    # offloadable=True and call uncast_bias_weight() after your last usage of the weight/bias. This
    # will add async-offload support to your cast and improve performance.
    if input is not None:
        if dtype is None:
            dtype = input.dtype
        if bias_dtype is None:
            bias_dtype = dtype
        if device is None:
            device = input.device

    def format_return(result, offloadable):
        weight, bias, offload_stream = result
        return (weight, bias, offload_stream) if offloadable else (weight, bias)

    non_blocking = comfy.model_management.device_supports_non_blocking(device)

    if hasattr(s, "_v") and comfy.model_management.is_device_cpu(device):

        #vbar doesn't support CPU weights, but some custom nodes have weird paths
        #that might switch the layer to the CPU and expect it to work. We have to take
        #a clone conservatively as we are mmapped and some SFT files are packed misaligned
        #If you are a custom node author reading this, please move your layer to the GPU
        #or declare your ModelPatcher as CPU in the first place.
        materialize_meta_param(s, ["weight", "bias"])
        weight = s.weight.to(dtype=dtype, copy=True)
        if isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        bias = s.bias.to(dtype=bias_dtype, copy=True) if s.bias is not None else None
        return format_return((weight, bias, (None, None, None)), offloadable)

    elif hasattr(s, "_v") and s.weight.device != device:
        prefetched = hasattr(s, "_prefetch")
        offload_stream = None
        try:
            if not prefetched:
                offload_stream = cast_modules_with_vbar([s], dtype, device, bias_dtype, non_blocking)
                comfy.model_management.sync_stream(device, offload_stream)
            weight, bias = resolve_cast_module_with_vbar(s, dtype, device, bias_dtype, compute_dtype, want_requant)
        except BaseException:
            if not prefetched:
                comfy.model_management.cleanup_cast_module(s)
            raise

        offload_state = (offload_stream, None, None)
        if not prefetched:
            prefetch = s._prefetch
            for param_key in ("weight", "bias"):
                lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
                if lowvram_fn is not None:
                    lowvram_fn.clear_prepared()
            delattr(s, "_prefetch")
            if prefetch["signature"] is not None:
                offload_state = (offload_stream, device, object())
                comfy.model_management.PENDING_VBAR_CASTS[offload_state[2]] = (s._v, offload_state)
        return format_return((weight, bias, offload_state), offloadable)


    if offloadable and (device != s.weight.device or
                        (s.bias is not None and device != s.bias.device)):
        offload_stream = comfy.model_management.get_offload_stream(device)
    else:
        offload_stream = None

    bias = None
    weight = None

    if offload_stream is not None and not args.cuda_malloc:
        cast_buffer_size = comfy.memory_management.vram_aligned_size([ s.weight, s.bias ])
        cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, s)
        #The streams can be uneven in buffer capability and reject us. Retry to get the other stream
        if cast_buffer is None:
            offload_stream = comfy.model_management.get_offload_stream(device)
            cast_buffer = comfy.model_management.get_cast_buffer(offload_stream, device, cast_buffer_size, s)
        params = comfy.memory_management.interpret_gathered_like([ s.weight, s.bias ], cast_buffer)
        weight = params[0]
        bias = params[1]

    weight_has_function = len(s.weight_function) > 0
    bias_has_function = len(s.bias_function) > 0

    weight = comfy.model_management.cast_to(s.weight, None, device, non_blocking=non_blocking, copy=weight_has_function, stream=offload_stream, r=weight)

    if s.bias is not None:
        bias = comfy.model_management.cast_to(s.bias, None, device, non_blocking=non_blocking, copy=bias_has_function, stream=offload_stream, r=bias)

    comfy.model_management.sync_stream(device, offload_stream)

    bias_a = bias
    weight_a = weight

    if s.bias is not None:
        bias = bias.to(dtype=bias_dtype)
        for f in s.bias_function:
            bias = f(bias)

    if weight_has_function or weight.dtype != dtype:
        weight = weight.to(dtype=dtype)
        if isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        for f in s.weight_function:
            weight = f(weight)

    return format_return((weight, bias, (offload_stream, weight_a, bias_a)), offloadable)


def uncast_bias_weight(s, weight, bias, offload_stream):
    comfy.model_management.uncast_weights(offload_stream)

class CastBiasWeightContext:
    # When initialized with no arguments or the first is None, the context
    # will return the tuple (None, None).
    def __init__(self, *args, **kwargs):
        self.slf = args[0] if len(args) else None
        self.state = (None, None) if self.slf is None else cast_bias_weight(*args, **kwargs)

    def __enter__(self):
        result = self.state
        if len(result) < 3 or result[2] is None:
            # Not offloaded, immediately drop references.
            self.state = self.slf = None
        return result[:2]

    def __exit__(self, *_args) -> None:
        if self.slf is None:
            return
        slf, state = self.slf, self.state
        self.state = self.slf = None
        uncast_bias_weight(slf, *state)

class CastWeightBiasOp:
    comfy_cast_weights = False
    comfy_force_forward = False
    weight_function = []
    bias_function = []
    _combined_linear = None

class WritableWeight(torch.nn.Module, CastWeightBiasOp):
    """One runtime tensor, either realized or cast from writable file backing."""
    # False only when the next use overwrites the complete tensor before reading it.
    read_before_write = True

    def __init__(self, shape, dtype, device="meta"):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)
        self.bias = None
        self._pins = {}
        self._pin_subset = None

    @contextlib.contextmanager
    def access(self, device, write=True):
        if not self.comfy_cast_weights:
            yield self.weight, None
            return
        assert hasattr(self, "_prefetch"), "Writable weights require prefetch"
        with CastBiasWeightContext(self, dtype=self.weight.dtype, device=device, offloadable=True) as values:
            try:
                yield values
            finally:
                if write and self._v_signature is None:
                    self.writeback(values[0])

    def writeback(self, value):
        subset = self._pin_subset
        pin = comfy.pinned_memory.get_pin(self, subset) if subset is not None else None
        if pin is None:
            subset = "weights-fast" if self._pin_state["fast_disk"] else "weights-loaded" if self._v_signature is not None else "weights"
            comfy.pinned_memory.pin_memory(self, subset=subset)
            pin = comfy.pinned_memory.get_pin(self, subset)
        if pin is not None:
            dest = comfy.memory_management.interpret_gathered_like([self.weight], pin)[0]
            dest.copy_(value, non_blocking=True)
            #FIXME use offload streams
            torch.cuda.current_stream(value.device).synchronize()
            self._pins[subset]["dirty"] = True
        else:
            comfy.memory_management.write_tensor_file_slice(self.weight, value)

class disable_weight_init:
    @staticmethod
    def _zero_init_parameter(module, name):
        param = getattr(module, name)
        device = None if getattr(param, "is_meta", False) else param.device
        setattr(module, name, torch.nn.Parameter(torch.zeros(param.shape, device=device, dtype=param.dtype), requires_grad=False))

    @staticmethod
    def _lazy_load_from_state_dict(module, state_dict, prefix, local_metadata,
                                   missing_keys, unexpected_keys, weight_shape,
                                   bias_shape=None):
        assign_to_params_buffers = local_metadata.get("assign_to_params_buffers", False)
        prefix_len = len(prefix)
        for k, v in state_dict.items():
            key = k[prefix_len:]
            if key == "weight":
                if not assign_to_params_buffers:
                    v = v.clone()
                module.weight = torch.nn.Parameter(v, requires_grad=False)
            elif bias_shape is not None and key == "bias" and v is not None:
                if not assign_to_params_buffers:
                    v = v.clone()
                module.bias = torch.nn.Parameter(v, requires_grad=False)
            else:
                unexpected_keys.append(k)

        if module.weight is None:
            module.weight = torch.nn.Parameter(torch.zeros(weight_shape), requires_grad=False)
            missing_keys.append(prefix + "weight")

        if bias_shape is not None and module.bias is None and getattr(module, "comfy_need_lazy_init_bias", False):
            module.bias = torch.nn.Parameter(torch.zeros(bias_shape), requires_grad=False)
            missing_keys.append(prefix + "bias")

    class Linear(torch.nn.Linear, CastWeightBiasOp):

        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            # don't trust subclasses that BYO state dict loader to call us.
            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Linear._load_from_state_dict):
                super().__init__(in_features, out_features, bias, device, dtype)
                return

            # Issue is with `torch.empty` still reserving the full memory for the layer.
            # Windows doesn't over-commit memory so without this, We are momentarily commit
            # charged for the weight even though we might zero-copy it when we load the
            # state dict. If the commit charge exceeds the ceiling we can destabilize the
            # system.
            torch.nn.Module.__init__(self)
            self.in_features = in_features
            self.out_features = out_features
            self.weight = None
            self.bias = None
            self.comfy_need_lazy_init_bias=bias
            self.weight_comfy_model_dtype = dtype
            self.bias_comfy_model_dtype = dtype

        def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                                strict, missing_keys, unexpected_keys, error_msgs):

            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Linear._load_from_state_dict):
                return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                                     missing_keys, unexpected_keys, error_msgs)
            disable_weight_init._lazy_load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                missing_keys,
                unexpected_keys,
                weight_shape=(self.in_features, self.out_features),
                bias_shape=(self.out_features,),
            )


        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.linear(input, weight, bias)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Conv1d(torch.nn.Conv1d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return self._conv_forward(input, weight, bias)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Conv2d(torch.nn.Conv2d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return self._conv_forward(input, weight, bias)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Conv3d(torch.nn.Conv3d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def _conv_forward(self, input, weight, bias, autopad=None, *args, **kwargs):
            if autopad == "causal_zero":
                weight = weight[:, :, -input.shape[2]:, :, :]
            if NVIDIA_MEMORY_CONV_BUG_WORKAROUND and weight.dtype in (torch.float16, torch.bfloat16):
                out = torch.cudnn_convolution(input, weight, self.padding, self.stride, self.dilation, self.groups, benchmark=False, deterministic=False, allow_tf32=True)
                if bias is not None:
                    out += bias.reshape((1, -1) + (1,) * (out.ndim - 2))
                return out
            else:
                return super()._conv_forward(input, weight, bias, *args, **kwargs)

        def forward_comfy_cast_weights(self, input, autopad=None):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return self._conv_forward(input, weight, bias, autopad=autopad)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0 or "autopad" in kwargs:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class GroupNorm(torch.nn.GroupNorm, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.group_norm(input, self.num_groups, weight, bias, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class BatchNorm2d(torch.nn.BatchNorm2d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                running_mean = self.running_mean.to(device=input.device, dtype=weight.dtype) if self.running_mean is not None else None
                running_var = self.running_var.to(device=input.device, dtype=weight.dtype) if self.running_var is not None else None
                return torch.nn.functional.batch_norm(input, running_mean, running_var, weight, bias, self.training, self.momentum, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class LayerNorm(torch.nn.LayerNorm, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input):
            with CastBiasWeightContext(self if self.weight is not None else None, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.layer_norm(input, self.normalized_shape, weight, bias, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class RMSNorm(torch.nn.RMSNorm, CastWeightBiasOp):
        def reset_parameters(self):
            self.bias = None
            return None

        def cast_weight(self, input):
            return CastBiasWeightContext(self if self.weight is not None else None, input, offloadable=True)

        def forward_comfy_cast_weights(self, input):
            with self.cast_weight(input) as (weight, bias):
                return torch.nn.functional.rms_norm(input, self.normalized_shape, weight, self.eps)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class ConvTranspose2d(torch.nn.ConvTranspose2d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input, output_size=None):
            num_spatial_dims = 2
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size,
                num_spatial_dims, self.dilation)

            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.conv_transpose2d(
                       input, weight, bias, self.stride, self.padding,
                       output_padding, self.groups, self.dilation)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class ConvTranspose1d(torch.nn.ConvTranspose1d, CastWeightBiasOp):
        def reset_parameters(self):
            return None

        def forward_comfy_cast_weights(self, input, output_size=None):
            num_spatial_dims = 1
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size,
                num_spatial_dims, self.dilation)

            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.conv_transpose1d(
                       input, weight, bias, self.stride, self.padding,
                       output_padding, self.groups, self.dilation)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                return super().forward(*args, **kwargs)

    class Embedding(torch.nn.Embedding, CastWeightBiasOp):
        def __init__(self, num_embeddings, embedding_dim, padding_idx=None, max_norm=None,
                     norm_type=2.0, scale_grad_by_freq=False, sparse=False, _weight=None,
                     _freeze=False, device=None, dtype=None):
            # don't trust subclasses that BYO state dict loader to call us.
            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Embedding._load_from_state_dict):
                super().__init__(num_embeddings, embedding_dim, padding_idx, max_norm,
                                 norm_type, scale_grad_by_freq, sparse, _weight,
                                 _freeze, device, dtype)
                return

            torch.nn.Module.__init__(self)
            self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self.padding_idx = padding_idx
            self.max_norm = max_norm
            self.norm_type = norm_type
            self.scale_grad_by_freq = scale_grad_by_freq
            self.sparse = sparse
            # Keep shape/dtype visible for module introspection without reserving storage.
            embedding_dtype = dtype if dtype is not None else torch.get_default_dtype()
            self.weight = torch.nn.Parameter(
                torch.empty((num_embeddings, embedding_dim), device="meta", dtype=embedding_dtype),
                requires_grad=False,
            )
            self.bias = None
            self.weight_comfy_model_dtype = dtype

        def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                                strict, missing_keys, unexpected_keys, error_msgs):

            if (not comfy.memory_management.aimdo_enabled
                or type(self)._load_from_state_dict is not disable_weight_init.Embedding._load_from_state_dict):
                return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                                     missing_keys, unexpected_keys, error_msgs)
            disable_weight_init._lazy_load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                missing_keys,
                unexpected_keys,
                weight_shape=(self.num_embeddings, self.embedding_dim),
            )

        def reset_parameters(self):
            self.bias = None
            return None

        def forward_comfy_cast_weights(self, input, out_dtype=None):
            output_dtype = out_dtype
            if self.weight.dtype == torch.float16 or self.weight.dtype == torch.bfloat16:
                out_dtype = None
            with CastBiasWeightContext(self, device=input.device, dtype=out_dtype, offloadable=True) as (weight, bias):
                return torch.nn.functional.embedding(input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse).to(dtype=output_dtype)

        def host_rows(self, input, out_dtype=None):
            # table not resident: gather the rows from the host copy instead of streaming the table
            x = self.weight[input.reshape(-1).cpu()].to(input.device)
            x = x.view(*input.shape, x.shape[-1])
            return x if out_dtype is None else x.to(dtype=out_dtype)

        def forward(self, *args, **kwargs):
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            else:
                if "out_dtype" in kwargs:
                    kwargs.pop("out_dtype")
                return super().forward(*args, **kwargs)

    @classmethod
    def conv_nd(s, dims, *args, **kwargs):
        if dims == 2:
            return s.Conv2d(*args, **kwargs)
        elif dims == 3:
            return s.Conv3d(*args, **kwargs)
        else:
            raise ValueError(f"unsupported dimensions: {dims}")


class manual_cast(disable_weight_init):
    class Linear(disable_weight_init.Linear):
        comfy_cast_weights = True

    class Conv1d(disable_weight_init.Conv1d):
        comfy_cast_weights = True

    class Conv2d(disable_weight_init.Conv2d):
        comfy_cast_weights = True

    class Conv3d(disable_weight_init.Conv3d):
        comfy_cast_weights = True

    class BatchNorm2d(disable_weight_init.BatchNorm2d):
        comfy_cast_weights = True

    class GroupNorm(disable_weight_init.GroupNorm):
        comfy_cast_weights = True

    class LayerNorm(disable_weight_init.LayerNorm):
        comfy_cast_weights = True

    class ConvTranspose2d(disable_weight_init.ConvTranspose2d):
        comfy_cast_weights = True

    class ConvTranspose1d(disable_weight_init.ConvTranspose1d):
        comfy_cast_weights = True

    class RMSNorm(disable_weight_init.RMSNorm):
        comfy_cast_weights = True

    class Embedding(disable_weight_init.Embedding):
        comfy_cast_weights = True


def fp8_linear(self, input):
    """
    Legacy FP8 linear function for backward compatibility.
    Uses QuantizedTensor subclass for dispatch.
    """
    # With dynamic VRAM the weight is still in its file dtype here, use the dtype it gets cast to.
    dtype = comfy.memory_management.tensors_to_geometries([self.weight])[0].dtype
    if dtype not in [torch.float8_e4m3fn]:
        return None

    input_dtype = input.dtype
    input_shape = input.shape
    tensor_3d = input.ndim == 3

    if tensor_3d:
        input = input.reshape(-1, input_shape[2])

    if input.ndim != 2:
        return None
    lora_compute_dtype=comfy.model_management.lora_compute_dtype(input.device)
    scale_weight = torch.ones((), device=input.device, dtype=torch.float32)

    scale_input = torch.ones((), device=input.device, dtype=torch.float32)
    input = torch.clamp(input, min=-448, max=448, out=input)
    input_fp8 = input.to(dtype).contiguous()
    layout_params_input = TensorCoreFP8Layout.Params(scale=scale_input, orig_dtype=input_dtype, orig_shape=tuple(input_fp8.shape))
    quantized_input = QuantizedTensor(input_fp8, "TensorCoreFP8Layout", layout_params_input)

    with CastBiasWeightContext(self, input, dtype=dtype, bias_dtype=input_dtype, offloadable=True, compute_dtype=lora_compute_dtype, want_requant=True) as (w, bias):
        # Wrap weight in QuantizedTensor - this enables unified dispatch
        # Call F.linear - __torch_dispatch__ routes to fp8_linear handler in quant_ops.py!
        w_shape = tuple(w.shape)
        layout_params_weight = TensorCoreFP8Layout.Params(scale=scale_weight, orig_dtype=input_dtype, orig_shape=w_shape)
        quantized_weight = QuantizedTensor(w, "TensorCoreFP8Layout", layout_params_weight)
        o = torch.nn.functional.linear(quantized_input, quantized_weight, bias)

    if tensor_3d:
        o = o.reshape((input_shape[0], input_shape[1], w_shape[0]))

    return o

class fp8_ops(manual_cast):
    class Linear(manual_cast.Linear):
        def reset_parameters(self):
            self.scale_weight = None
            self.scale_input = None
            return None

        def forward_comfy_cast_weights(self, input):
            if len(self.weight_function) == 0 and len(self.bias_function) == 0:
                try:
                    out = fp8_linear(self, input)
                    if out is not None:
                        return out
                except Exception as e:
                    logging.info("Exception during fp8 op: {}".format(e))

            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                return torch.nn.functional.linear(input, weight, bias)

CUBLAS_IS_AVAILABLE = False
try:
    from cublas_ops import CublasLinear, cublas_half_matmul
    CUBLAS_IS_AVAILABLE = True
except ImportError:
    pass

if CUBLAS_IS_AVAILABLE:
    class cublas_ops(manual_cast):
        class Linear(CublasLinear, manual_cast.Linear):
            def reset_parameters(self):
                return None

            def forward_comfy_cast_weights(self, input):
                with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                    return cublas_half_matmul(input, weight, bias, self._epilogue_str, self.has_bias)

            def forward(self, *args, **kwargs):
                run_every_op()
                if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                    return self.forward_comfy_cast_weights(*args, **kwargs)
                else:
                    return super().forward(*args, **kwargs)

# ==============================================================================
# Mixed Precision Operations
# ==============================================================================
from . import quant_ops
from .quant_ops import (
    QuantizedTensor,
    QUANT_ALGOS,
    TensorCoreFP8Layout,
    get_layout_class,
)

def _swiglu_eager(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate).mul_(up)


def _situ_eager(x):
    # out of place: the training path runs through here
    hidden, gate = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


INPUT_ACT_EAGER = {
    "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
    "swiglu": _swiglu_eager,
    "situ": _situ_eager,
}


@contextlib.contextmanager
def _input_act_weight(x, input_act, act_weight, act_eps):
    if input_act == "rms_norm" and isinstance(act_weight, torch.nn.Module):
        with act_weight.cast_weight(x) as (weight, _):
            eps = act_weight.eps
            if eps is None:
                eps = torch.finfo(torch.float64 if x.dtype == torch.float64 else torch.float32).eps
            yield weight, eps
    else:
        yield act_weight, act_eps


def _eager_input_act(x, input_act, act_weight=None, act_eps=0.0):
    if input_act is None:
        return x
    if input_act == "rms_norm":
        with _input_act_weight(x, input_act, act_weight, act_eps) as (weight, eps):
            return comfy.rmsnorm.rms_norm(x, weight, eps)
    return INPUT_ACT_EAGER[input_act](x)


def _linear_residual(out, residual, residual_scale):
    return out if residual is None else torch.addcmul(residual, out, residual_scale)


def _fp16_linear_wanted(x):
    """kitchen's fp16-accumulate GEMM replaces a plain linear when the user opted into
        fp16 accumulation and the activation is fp16 on CUDA; weights come through cast_bias_weight."""
    return (getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            and x.dtype == torch.float16 and x.is_cuda)


def _try_quantized_linear_input_act(x, weight, bias, input_act, act_weight, act_eps,
                                   residual, residual_scale):
    if comfy.model_management.in_training or not isinstance(weight, QuantizedTensor):
        return NotImplemented
    with _input_act_weight(x, input_act, act_weight, act_eps) as (act_weight, act_eps):
        return weight.linear_input_act(
            x, bias, input_act=input_act, input_act_weight=act_weight, input_act_eps=act_eps,
            residual=residual, residual_scale=residual_scale,
        )


class CombinedLinear:
    """A residency-scoped combination of consecutive VBAR linears, not a parameter-owning module.

    All members must belong to one prefetch unit, so they fault, resolve and miss together.
    Once combined, the members' weights are gone and the model is committed to the
    combined weight until a miss reloads them. The model owns the split path.
    """
    # The model opts the combined weight into small-M layout, as it does per MixedPrecisionOp.
    comfy_gemv_optimized = False

    @property
    def _full_precision_mm(self):
        # The members' flag is live: a text encoder lifts it for generate (use_quantized_matmul)
        # and restores it for encode, and the combined weight must follow the same contract.
        return self.linears[0]._full_precision_mm

    def __init__(self, linears):
        self.linears = linears
        self._v = None
        self._v_weight = None
        for linear in self.linears:
            linear._combined_linear = self

    def prepare(self, device):
        """Concatenate the members' resident weights in place; they are gone afterwards."""
        weights = []
        for s in self.linears:
            # FIXME: add bias support if ever needed
            if (not isinstance(s, MixedPrecisionOp) or not isinstance(s._v_weight, QuantizedTensor)
                    or s._full_precision_mm or s.comfy_force_forward or s.bias is not None
                    or getattr(s, "_dp4a_adapter", None) is not None):
                return
            # Other formats may concatenate but cannot run the combined linear_input_act path.
            if s.quant_format not in ("int8_tensorwise", "asym_w4a8_int8", "w6a8_int8"):
                return
            weights.append(s._v_weight)
        # Members are loaded back to back, so their VBAR allocations are consecutive in member order.
        v = (self.linears[0]._v[0], min(s._v[1] for s in self.linears), sum(s._v[2] for s in self.linears))
        weight = comfy.memory_management.cat_gathered(weights, comfy_aimdo.torch.aimdo_to_tensor(v, device))
        if weight is None:
            return
        self._v = v
        self._v_weight = weight
        for s in self.linears:
            s._v_weight = None

    def forward(self, x):
        return self.linear_input_act(x, None)

    def linear_input_act(self, x, input_act, act_weight=None, act_eps=0.0,
                         residual=None, residual_scale=None):
        run_every_op()
        if self._v_weight is None or (self._v is not None and not hasattr(self.linears[0], "_prefetch")):
            return NotImplemented
        if self._full_precision_mm:
            x = _eager_input_act(x, input_act, act_weight, act_eps)
            out = torch.nn.functional.linear(x, self._v_weight.to(dtype=x.dtype).dequantize())
            return _linear_residual(out, residual, residual_scale)
        return _try_quantized_linear_input_act(x, self._v_weight, None, input_act, act_weight, act_eps,
                                               residual, residual_scale)


def _has_linear_cast_hooks(linear):
    if linear.weight_function or linear.bias_function:
        return True
    # Low-VRAM patches have already been applied to resident weights.
    if hasattr(linear, "_prefetch") and linear._prefetch["resident"]:
        return False
    return (getattr(linear, "weight_lowvram_function", None) is not None
            or getattr(linear, "bias_lowvram_function", None) is not None)


def linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                     residual=None, residual_scale=None):
    if isinstance(linear, CombinedLinear):
        return linear.linear_input_act(x, input_act, act_weight, act_eps, residual, residual_scale)
    run_every_op()
    weight = linear.weight
    quantized = isinstance(weight, QuantizedTensor)
    # A plain dtype change would dequantize the weight, fail the fused op's
    # layout check and repeat the cast in the module's forward.
    if (comfy.model_management.in_training or getattr(linear, "comfy_force_forward", False) or getattr(linear, "_full_precision_mm", False)
            or (quantized and weight.dtype != x.dtype and not _has_linear_cast_hooks(linear))
            or not (quantized or _fp16_linear_wanted(x))):
        out = linear(_eager_input_act(x, input_act, act_weight, act_eps))
        return _linear_residual(out, residual, residual_scale)

    with CastBiasWeightContext(linear, x, offloadable=True,
                               compute_dtype=x.dtype if quantized else None,
                               want_requant=quantized) as (weight, bias):
        if not quantized:
            return linear_input_act_(x, weight, bias, input_act, act_weight, act_eps,
                                     residual, residual_scale)
        out = _try_quantized_linear_input_act(x, weight, bias, input_act, act_weight, act_eps,
                                              residual, residual_scale)
        if out is not NotImplemented:
            return out

    # A tensor-level fallback cannot replace module-owned input processing.
    out = linear(_eager_input_act(x, input_act, act_weight, act_eps))
    return _linear_residual(out, residual, residual_scale)


def linear_input_act_(x, weight, bias, input_act=None, act_weight=None, act_eps=0.0,
                      residual=None, residual_scale=None, *, fp16_accumulation=True):
    """``linear(act(x))`` with optional residual addcmul, fused where the weight supports it.

    Linear weights are already prepared. An RMSNorm module in act_weight owns
    its norm-weight cast context; a tensor uses the supplied act_eps directly.
    """
    if input_act is None and residual is None:
        return torch.nn.functional.linear(x, weight, bias)

    out = _try_quantized_linear_input_act(x, weight, bias, input_act, act_weight, act_eps,
                                          residual, residual_scale)
    if out is not NotImplemented:
        return out
    x = _eager_input_act(x, input_act, act_weight, act_eps)

    if (not comfy.model_management.in_training
            and not isinstance(weight, QuantizedTensor)
            and fp16_accumulation and _fp16_linear_wanted(x)):
        return quant_ops.ck.fp16_linear(x, weight, bias, residual=residual, residual_scale=residual_scale)

    return _linear_residual(torch.nn.functional.linear(x, weight, bias), residual, residual_scale)


# Grouped-scale integer weights that run through the shared INT8 GEMM (comfy_kitchen
# AsymW4A8Int8Layout): format -> code width, which also fixes the packed weight width K*bits/8.
_GROUPED_INT8_FORMATS = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}
_INT8_COMPUTE_FORMATS = ("int8_tensorwise", "convrot_w4a4", *_GROUPED_INT8_FORMATS)


class QuantLinearFunc(torch.autograd.Function):
    """Custom autograd function for quantized linear: quantized forward, optionally FP8 backward.

    When training_fp8_bwd is enabled:
      - Forward: quantize input per layout (FP8/NVFP4), use quantized matmul
      - Backward: all matmuls use FP8 tensor cores via torch.mm dispatch
      - Cached input is FP8 (half the memory of bf16)

    When training_fp8_bwd is disabled:
      - Forward: quantize input per layout, use quantized matmul
      - Backward: dequantize weight to compute_dtype, use standard matmul
    """

    @staticmethod
    def forward(ctx, input_float, weight, bias, layout_type, input_scale, compute_dtype):
        input_shape = input_float.shape
        inp = input_float.detach().flatten(0, -2)  # zero-cost view to 2D

        # Quantize input for forward (same layout as weight)
        if layout_type is not None:
            q_input = QuantizedTensor.from_float(inp, layout_type, scale=input_scale)
        else:
            q_input = inp

        w = weight.detach() if weight.requires_grad else weight
        b = bias.detach() if bias is not None and bias.requires_grad else bias

        output = torch.nn.functional.linear(q_input, w, b)

        # Unflatten output to match original input shape
        if len(input_shape) > 2:
            output = output.unflatten(0, input_shape[:-1])

        # Save for backward
        ctx.input_shape = input_shape
        ctx.has_bias = bias is not None
        ctx.compute_dtype = compute_dtype
        ctx.weight_requires_grad = weight.requires_grad
        ctx.fp8_bwd = comfy.model_management.training_fp8_bwd

        if ctx.fp8_bwd:
            # Cache FP8 quantized input — half the memory of bf16
            if isinstance(q_input, QuantizedTensor) and layout_type.startswith('TensorCoreFP8'):
                ctx.q_input = q_input  # already FP8, reuse
            else:
                # NVFP4 or other layout — quantize input to FP8 for backward
                ctx.q_input = QuantizedTensor.from_float(inp, "TensorCoreFP8E4M3Layout")
            ctx.save_for_backward(weight)
        else:
            ctx.q_input = None
            ctx.save_for_backward(input_float, weight)

        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        compute_dtype = ctx.compute_dtype
        grad_2d = grad_output.flatten(0, -2).to(compute_dtype)

        # Value casting — only difference between fp8 and non-fp8 paths
        if ctx.fp8_bwd:
            weight, = ctx.saved_tensors
            # Wrap as FP8 QuantizedTensors → torch.mm dispatches to _scaled_mm
            grad_mm = QuantizedTensor.from_float(grad_2d, "TensorCoreFP8E5M2Layout")
            if isinstance(weight, QuantizedTensor) and weight._layout_cls.startswith("TensorCoreFP8"):
                weight_mm = weight
            elif isinstance(weight, QuantizedTensor):
                weight_mm = QuantizedTensor.from_float(weight.dequantize().to(compute_dtype), "TensorCoreFP8E4M3Layout")
            else:
                weight_mm = QuantizedTensor.from_float(weight.to(compute_dtype), "TensorCoreFP8E4M3Layout")
            input_mm = ctx.q_input
        else:
            input_float, weight = ctx.saved_tensors
            # Standard tensors → torch.mm does regular matmul
            grad_mm = grad_2d
            if isinstance(weight, QuantizedTensor):
                weight_mm = weight.dequantize().to(compute_dtype)
            else:
                weight_mm = weight.to(compute_dtype)
            input_mm = input_float.flatten(0, -2).to(compute_dtype) if ctx.weight_requires_grad else None

        # Computation — same for both paths, dispatch handles the rest
        grad_input = torch.mm(grad_mm, weight_mm)
        if len(ctx.input_shape) > 2:
            grad_input = grad_input.unflatten(0, ctx.input_shape[:-1])

        grad_weight = None
        if ctx.weight_requires_grad:
            grad_weight = torch.mm(grad_mm.t(), input_mm)

        grad_bias = None
        if ctx.has_bias:
            grad_bias = grad_2d.sum(dim=0)

        return grad_input, grad_weight, grad_bias, None, None, None

# Quantized-weight module helpers

def _quantized_apply(module, fn, recurse=True):
    """Re-wrap Parameters after fn so .to()/.cuda() propagate through QuantizedTensor weights."""
    if recurse:
        for child in module.children():
            child._apply(fn)
    for key, param in module._parameters.items():
        if param is None:
            continue
        p = fn(param)
        if (not torch.is_inference_mode_enabled()) and p.is_inference():
            p = p.clone()
        module.register_parameter(key, torch.nn.Parameter(p, requires_grad=False))
    for key, buf in module._buffers.items():
        if buf is not None:
            module._buffers[key] = fn(buf)
    return module


def _load_quantized_module(module, super_load, state_dict, prefix, local_metadata, strict,
                            missing_keys, unexpected_keys, error_msgs, load_extra_params=False):
    """Shared _load_from_state_dict body for quantized-weight modules.

    Pops weight (+ scales, +/- extras), populates module.weight as a Parameter
    or Parameter-wrapped QuantizedTensor, then calls super_load and strips
    consumed keys from missing_keys. Reads compute_dtype from factory_kwargs
    and disabled formats from module._disabled_formats.
    """
    device = module.factory_kwargs["device"]
    compute_dtype = module.factory_kwargs["dtype"]
    disabled_formats = module._disabled_formats
    layer_name = prefix.rstrip('.')

    weight = state_dict.pop(f"{prefix}weight", None)
    if weight is None:
        logging.warning(f"Missing weight for layer {layer_name}")
        module.weight = None
        return
    manually_loaded_keys = [f"{prefix}weight"]

    def pop_scale(name, dtype=None):
        key = f"{prefix}{name}"
        v = state_dict.pop(key, None)
        if v is not None:
            v = v.to(device=device)
            if dtype is not None:
                v = v.view(dtype=dtype)
            manually_loaded_keys.append(key)
        return v

    layer_conf = state_dict.pop(f"{prefix}comfy_quant", None)
    if layer_conf is not None:
        layer_conf = json.loads(layer_conf.numpy().tobytes())

    if layer_conf is None:
        module.weight = torch.nn.Parameter(weight.to(device=device, dtype=compute_dtype), requires_grad=False)
    else:
        module.quant_format = layer_conf.get("format", None)
        module._full_precision_mm_config = layer_conf.get("full_precision_matrix_mult", False)
        if not module._full_precision_mm:
            module._full_precision_mm = module._full_precision_mm_config
        if module.quant_format in disabled_formats:
            module._full_precision_mm = True
        if module.quant_format is None:
            raise ValueError(f"Unknown quantization format for layer {layer_name}")

        qconfig = QUANT_ALGOS[module.quant_format]
        module.layout_type = qconfig["comfy_tensor_layout"]
        layout_cls = get_layout_class(module.layout_type)

        # Per-format scales; fp8 dtype views handle both legacy uint8-on-disk and native fp8.
        if module.quant_format in ("float8_e4m3fn", "float8_e5m2"):
            scales = {"scale": pop_scale("weight_scale")}
        elif module.quant_format == "mxfp8":
            bs = pop_scale("weight_scale", torch.float8_e8m0fnu)
            if bs is None:
                raise ValueError(f"Missing MXFP8 block scales for layer {layer_name}")
            scales = {"scale": bs}
        elif module.quant_format == "nvfp4":
            ts = pop_scale("weight_scale_2")
            bs = pop_scale("weight_scale", torch.float8_e4m3fn)
            if ts is None or bs is None:
                raise ValueError(f"Missing NVFP4 scales for layer {layer_name}")
            scales = {"scale": ts, "block_scale": bs}
        elif module.quant_format == "int8_tensorwise":
            scale = pop_scale("weight_scale")
            if scale is None:
                raise ValueError(f"Missing INT8 weight scale for layer {layer_name}")
            scales = {"scale": scale}
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            if layer_conf.get("convrot", params_conf.get("convrot", False)):
                scales["convrot"] = True
                scales["convrot_groupsize"] = int(
                    layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                )
        elif module.quant_format == "convrot_w4a4":
            scale = pop_scale("weight_scale")
            if scale is None:
                raise ValueError(f"Missing ConvRot W4A4 weight scale for layer {layer_name}")
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            scales = {
                "scale": scale,
                "convrot_groupsize": int(
                    layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                ),
                "quant_group_size": 64,
                "linear_dtype": layer_conf.get("linear_dtype", params_conf.get("linear_dtype", "int4")),
            }
        elif module.quant_format in _GROUPED_INT8_FORMATS:
            # asym_w4a8_int8: int4 weight (packed int8 [N,K/2]) + optional Lloyd-Max codebook;
            # w6a8_int8: uniform int6 weight (packed int8 [N,3K/4]). Both carry an fp8 per-group
            # scale (weight_s_rel) and an fp32 per-channel scale (weight_s_channel).
            bits = _GROUPED_INT8_FORMATS[module.quant_format]
            if weight.shape[1] * 8 != module._orig_shape[1] * bits:
                raise ValueError(
                    f"{module.quant_format} layer {layer_name}: packed weight width {weight.shape[1]} "
                    f"does not match K={module._orig_shape[1]} at {bits} bits"
                )
            scale = pop_scale("weight_s_rel")
            if scale is None:
                raise ValueError(f"Missing {module.quant_format} group scale (weight_s_rel) for layer {layer_name}")
            if scale.dtype == torch.uint8:
                scale = scale.view(torch.float8_e4m3fn)
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            scales = {
                "scale": scale,
                "s_channel": pop_scale("weight_s_channel"),
                "codebook": pop_scale("weight_codebook"),
                "group_size": int(layer_conf.get("group_size", params_conf.get("group_size", 16))),
                "convrot_groupsize": int(
                    layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                ),
            }
        else:
            raise ValueError(f"Unsupported quantization format: {module.quant_format}")

        params = layout_cls.Params(**scales, orig_dtype=compute_dtype, orig_shape=module._orig_shape)
        module.weight = torch.nn.Parameter(
            QuantizedTensor(weight.to(device=device, dtype=qconfig["storage_t"]), module.layout_type, params),
            requires_grad=False,
        )

        if load_extra_params:
            for param_name in qconfig["parameters"]:
                if param_name in {"weight_scale", "weight_scale_2"}:
                    continue
                param_key = f"{prefix}{param_name}"
                _v = state_dict.pop(param_key, None)
                if _v is None:
                    continue
                module.register_parameter(param_name, torch.nn.Parameter(_v.to(device=device), requires_grad=False))
                manually_loaded_keys.append(param_key)

    super_load(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
    for key in manually_loaded_keys:
        if key in missing_keys:
            missing_keys.remove(key)


def _quantized_weight_state_dict(module, sd, prefix, extra_quant_conf=None, extra_quant_params=()):
    """Shared state_dict body. extra_quant_conf merges into the comfy_quant JSON;
    extra_quant_params names attributes written as additional top-level keys."""
    if not hasattr(module, 'weight'):
        logging.warning(f"Warning: state dict on uninitialized op {prefix}")
        return sd
    bias = getattr(module, 'bias', None)
    if bias is not None:
        sd[f"{prefix}bias"] = bias
    dyn_bank = getattr(module, "dyn_bank", None)
    if dyn_bank is not None:
        sd[f"{prefix}tier_mask"] = dyn_bank.tier_mask
        sd[f"{prefix}w4_expert_ids"] = dyn_bank.w4_expert_ids
        sd[f"{prefix}st16_expert_ids"] = dyn_bank.st16_expert_ids
        if dyn_bank.w4_qdata is not None:
            sd[f"{prefix}w4_qdata"] = dyn_bank.w4_qdata
        if dyn_bank.w4_block_scale is not None:
            sd[f"{prefix}w4_block_scale"] = dyn_bank.w4_block_scale
        if dyn_bank.w4_global_scale is not None:
            sd[f"{prefix}w4_global_scale"] = dyn_bank.w4_global_scale
        if dyn_bank.st16_tiles is not None:
            sd[f"{prefix}st16_tiles"] = dyn_bank.st16_tiles
        quant_conf = {
            "format": dyn_bank.format_version,
            "num_experts": dyn_bank.num_experts,
            "w4_layout_id": dyn_bank.w4_layout_id,
        }
        if extra_quant_conf:
            quant_conf.update(extra_quant_conf)
        sd[f"{prefix}comfy_quant"] = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)
        return sd
    nvfp4_bank = getattr(module, "nvfp4_bank", None)
    if nvfp4_bank is not None:
        sd[f"{prefix}w4_qdata"] = nvfp4_bank.w4_qdata
        sd[f"{prefix}w4_block_scale"] = nvfp4_bank.w4_block_scale
        sd[f"{prefix}w4_global_scale"] = nvfp4_bank.w4_global_scale
        quant_conf = {
            "format": nvfp4_bank.format_version,
            "num_experts": nvfp4_bank.num_experts,
            "w4_layout_id": nvfp4_bank.w4_layout_id,
        }
        if extra_quant_conf:
            quant_conf.update(extra_quant_conf)
        sd[f"{prefix}comfy_quant"] = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)
        return sd
    if module.weight is None:
        return sd
    adapter = getattr(module, "_dp4a_adapter", None)
    if adapter is not None and adapter.is_group32 and not isinstance(module.weight, QuantizedTensor):
        sd[f"{prefix}weight"] = module.weight
        w_amax = getattr(module, "_dp4a_w_amax", None)
        if w_amax is None:
            w_amax = adapter.w_amax_f16
        if w_amax is not None:
            sd[f"{prefix}weight_scale"] = w_amax
        quant_conf = {
            "format": "w8a8_g32",
            "group_size": 32,
            "scale_is_amax": True,
        }
        if adapter.convrot:
            quant_conf["convrot"] = True
            quant_conf["convrot_groupsize"] = int(adapter.convrot_groupsize)
        if getattr(module, "_full_precision_mm_config", False):
            quant_conf["full_precision_matrix_mult"] = True
        if extra_quant_conf:
            quant_conf.update(extra_quant_conf)
        sd[f"{prefix}comfy_quant"] = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)
        for name in extra_quant_params:
            value = getattr(module, name, None)
            if value is not None:
                sd[f"{prefix}{name}"] = value
        return sd
    if isinstance(module.weight, QuantizedTensor):
        sd.update(module.weight.state_dict(f"{prefix}weight"))
        quant_conf = {"format": module.quant_format}
        if getattr(module, '_full_precision_mm_config', False):
            quant_conf["full_precision_matrix_mult"] = True
        params = getattr(module.weight, "_params", None)
        if module.quant_format == "int8_tensorwise" and getattr(params, "convrot", False):
            quant_conf["convrot"] = True
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
        elif module.quant_format == "convrot_w4a4":
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
            linear_dtype = getattr(params, "linear_dtype", "int4")
            if linear_dtype != "int4":
                quant_conf["linear_dtype"] = linear_dtype
        elif module.quant_format in _GROUPED_INT8_FORMATS:
            quant_conf["group_size"] = getattr(params, "group_size", 16)
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
        if extra_quant_conf:
            quant_conf.update(extra_quant_conf)
        sd[f"{prefix}comfy_quant"] = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)
        for name in extra_quant_params:
            value = getattr(module, name, None)
            if value is not None:
                sd[f"{prefix}{name}"] = value
    else:
        sd[f"{prefix}weight"] = module.weight
    return sd


class MixedPrecisionOp(CastWeightBiasOp):
    quant_format = None
    # Prefer small-M execution; Kitchen owns the layout and preserves GEMM support.
    # Keep opt-in until extensive testing allows unconditional relayout and a single
    # resident layout/kernel path instead of parallel canonical and packed paths.
    comfy_gemv_optimized = False

    def can_use_quantized_matmul(self, disabled_formats):
        return (self.quant_format in QUANT_ALGOS
                and not self._full_precision_mm_config
                and self.quant_format not in self._disabled_formats
                and self.quant_format not in disabled_formats)


def mixed_precision_ops(quant_config={}, compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[]):
    class MixedPrecisionOps(manual_cast):
        _quant_config = quant_config
        _compute_dtype = compute_dtype
        _full_precision_mm = full_precision_mm
        _disabled = disabled

        class Linear(torch.nn.Module, MixedPrecisionOp):
            _disabled_formats = disabled

            def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
                super().__init__()

                self.factory_kwargs = {"device": device, "dtype": MixedPrecisionOps._compute_dtype}

                self.in_features = in_features
                self.out_features = out_features
                self._orig_shape = (out_features, in_features)
                if bias:
                    self.bias = torch.nn.Parameter(torch.empty(out_features, **self.factory_kwargs))
                else:
                    self.register_parameter("bias", None)

                self.tensor_class = None
                self._full_precision_mm = MixedPrecisionOps._full_precision_mm
                self._full_precision_mm_config = False
                self._dp4a_adapter = None

            def reset_parameters(self):
                return None

            def _clear_quant_state(self):
                self._dp4a_adapter = None
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm_config = False
                self._buffers.pop("_dp4a_w_amax", None)
                self._buffers.pop("_dp4a_scale_1d", None)

            def _load_from_state_dict(self, state_dict, prefix, *args):
                # Always clear any prior quantization / adapter state before loading replacement weights.
                self._clear_quant_state()
                # Detect Group-32 INT8 checkpoints (explicit metadata takes precedence over shape heuristics).
                w_key = f"{prefix}weight"
                sc_key = f"{prefix}weight_scale"
                cq_key = f"{prefix}comfy_quant"
                w_cand = state_dict.get(w_key, None)
                sc_cand = state_dict.get(sc_key, None)
                if (
                    w_cand is not None
                    and sc_cand is not None
                    and w_cand.ndim == 2
                    and w_cand.dtype == torch.int8
                    and w_cand.shape[1] > 0
                    and (w_cand.shape[1] % 32) == 0
                    and sc_cand.ndim == 2
                    and tuple(sc_cand.shape) == (int(w_cand.shape[0]), int(w_cand.shape[1]) // 32)
                ):
                    layer_conf = None
                    if cq_key in state_dict:
                        try:
                            layer_conf = json.loads(state_dict[cq_key].numpy().tobytes())
                        except Exception:
                            layer_conf = None
                    fmt = layer_conf.get("format") if isinstance(layer_conf, dict) else None
                    is_explicit_g32 = fmt in ("w8a8_g32", "int8_g32") or (
                        isinstance(layer_conf, dict) and int(layer_conf.get("group_size", 0)) == 32
                    )
                    has_other_explicit_fmt = fmt is not None and not is_explicit_g32
                    if is_explicit_g32 or (not has_other_explicit_fmt and (int(w_cand.shape[1]) // 32) > 1):
                        device = self.factory_kwargs["device"]
                        qw = state_dict.pop(w_key).to(device=device)
                        w_sc = state_dict.pop(sc_key).to(device=device)
                        state_dict.pop(cq_key, None)
                        params_conf = layer_conf.get("params", {}) if isinstance(layer_conf, dict) else {}
                        if not isinstance(params_conf, dict):
                            params_conf = {}
                        convrot = bool(
                            layer_conf.get("convrot", params_conf.get("convrot", False))
                            if isinstance(layer_conf, dict)
                            else False
                        )
                        convrot_gs = int(
                            layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                            if isinstance(layer_conf, dict)
                            else 256
                        )
                        scale_is_amax = bool(
                            layer_conf.get("scale_is_amax", params_conf.get("scale_is_amax", True))
                            if isinstance(layer_conf, dict)
                            else True
                        )
                        self._full_precision_mm_config = bool(
                            layer_conf.get("full_precision_matrix_mult", False)
                            if isinstance(layer_conf, dict)
                            else False
                        )
                        adapter = Dp4aInt8LinearAdapter(
                            qw,
                            w_sc,
                            convrot=convrot,
                            convrot_groupsize=convrot_gs,
                            bias=None,
                            group_size=32,
                            g32_scale_is_amax=scale_is_amax,
                        )
                        # Register the adapter's normalized contiguous FP16 amax as the sole canonical scale buffer.
                        self.weight = torch.nn.Parameter(adapter.qweight, requires_grad=False)
                        self.register_buffer("_dp4a_w_amax", adapter.w_amax_f16, persistent=False)
                        adapter.qweight = self.weight.data
                        adapter.w_amax_f16 = self._dp4a_w_amax
                        self.quant_format = "w8a8_g32"
                        self.layout_type = None
                        super()._load_from_state_dict(state_dict, prefix, *args)
                        adapter.bias = self.bias
                        if len(args) >= 3 and isinstance(args[2], list):
                            for mk in (w_key, sc_key, cq_key):
                                if mk in args[2]:
                                    args[2].remove(mk)
                        self._dp4a_adapter = adapter
                        return

                _load_quantized_module(self, super()._load_from_state_dict, state_dict, prefix, *args, load_extra_params=True)

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix, extra_quant_params=("input_scale", "pre_quant_scale"))

            def _forward(self, input, weight, bias):
                return torch.nn.functional.linear(input, weight, bias)

            def forward_comfy_cast_weights(
                self,
                input,
                compute_dtype=None,
                want_requant=False,
                weight_only_quant=False,
            ):
                if not weight_only_quant:
                    with CastBiasWeightContext(
                        self,
                        input,
                        offloadable=True,
                        compute_dtype=compute_dtype,
                        want_requant=want_requant,
                    ) as (weight, bias):
                        if self._full_precision_mm and isinstance(weight, QuantizedTensor):
                            weight = weight.dequantize()
                        return self._forward(input, weight, bias)

                with CastBiasWeightContext(
                    self,
                    input=None,
                    dtype=self.weight.dtype,
                    device=input.device,
                    bias_dtype=input.dtype,
                    offloadable=True,
                    compute_dtype=compute_dtype,
                    want_requant=True,
                ) as (weight, bias):
                    weight = weight.to(dtype=input.dtype)
                    return self._forward(input, weight, bias)

            def forward(self, input, *args, **kwargs):
                run_every_op()

                # ModelOpt AWQ-style smoothing
                pre_quant_scale = getattr(self, 'pre_quant_scale', None)
                if pre_quant_scale is not None:
                    input = input * comfy.model_management.cast_to_device(pre_quant_scale, input.device, input.dtype)

                adapter = getattr(self, "_dp4a_adapter", None)
                if adapter is not None and not isinstance(input, QuantizedTensor):
                    w_amax = getattr(self, "_dp4a_w_amax", None) if adapter.is_group32 else None
                    can_fast_adapter = (
                        not input.requires_grad
                        and len(self.weight_function) == 0
                        and len(self.bias_function) == 0
                    )
                    if can_fast_adapter:
                        if self.comfy_cast_weights and self.weight is not None:
                            with CastBiasWeightContext(
                                self,
                                input=None,
                                dtype=self.weight.dtype,
                                device=input.device,
                                bias_dtype=input.dtype,
                                offloadable=True,
                            ) as (qw, bias):
                                if isinstance(qw, QuantizedTensor):
                                    qw = qw._qdata
                                return adapter.forward(input, qweight=qw, w_amax_f16=w_amax, bias=bias)
                        qw = self.weight._qdata if isinstance(self.weight, QuantizedTensor) else self.weight
                        return adapter.forward(input, qweight=qw, w_amax_f16=w_amax, bias=self.bias)
                    # Differentiable / patched path: explicitly dequantize (un-rotating ConvRot if present)
                    # before applying weight_function/bias_function or autograd linear.
                    if adapter.is_group32 or not isinstance(self.weight, QuantizedTensor):
                        if self.comfy_cast_weights and self.weight is not None:
                            with CastBiasWeightContext(
                                self,
                                input=None,
                                dtype=self.weight.dtype,
                                device=input.device,
                                bias_dtype=input.dtype,
                                offloadable=True,
                            ) as (qw, bias):
                                if isinstance(qw, QuantizedTensor):
                                    qw = qw._qdata
                                w_deq = adapter.dequantize_weight(
                                    dtype=input.dtype,
                                    device=input.device,
                                    qweight=qw,
                                    w_amax_f16=w_amax,
                                )
                                for wf in self.weight_function:
                                    w_deq = wf(w_deq)
                                if bias is not None:
                                    for bf in self.bias_function:
                                        bias = bf(bias)
                                return self._forward(input, w_deq, bias)
                        qw = self.weight._qdata if isinstance(self.weight, QuantizedTensor) else self.weight
                        w_deq = adapter.dequantize_weight(
                            dtype=input.dtype,
                            device=input.device,
                            qweight=qw,
                            w_amax_f16=w_amax,
                        )
                        for wf in self.weight_function:
                            w_deq = wf(w_deq)
                        bias = (
                            comfy.model_management.cast_to_device(self.bias, input.device, input.dtype)
                            if self.bias is not None
                            else None
                        )
                        if bias is not None:
                            for bf in self.bias_function:
                                bias = bf(bias)
                        return self._forward(input, w_deq, bias)

                input_shape = input.shape
                reshaped_nd = False
                #If cast needs to apply lora, it should be done in the compute dtype
                compute_dtype = input.dtype

                _use_quantized = (
                    getattr(self, 'layout_type', None) is not None and
                    not isinstance(input, QuantizedTensor) and not self._full_precision_mm and
                    not getattr(self, 'comfy_force_cast_weights', False) and
                    len(self.weight_function) == 0 and len(self.bias_function) == 0
                )
                quantize_input = QUANT_ALGOS.get(getattr(self, 'quant_format', None), {}).get("quantize_input", True)

                # Training path: quantized forward with compute_dtype backward via autograd function
                if (input.requires_grad and _use_quantized and quantize_input):
                    with CastBiasWeightContext(
                        self,
                        input,
                        offloadable=True,
                        compute_dtype=compute_dtype,
                        want_requant=True
                    ) as (weight, bias):
                        scale = getattr(self, 'input_scale', None)
                        if scale is not None:
                            scale = comfy.model_management.cast_to_device(scale, input.device, None)

                        return QuantLinearFunc.apply(
                            input, weight, bias, self.layout_type, scale, compute_dtype
                        )

                # Inference path (unchanged)
                if _use_quantized and quantize_input:

                    # Reshape >=3D tensors to 2D for quantization (needed for NVFP4 and others)
                    input_reshaped = input.reshape(-1, input_shape[-1]) if input.ndim >= 3 else input

                    # Fall back to non-quantized for non-2D tensors
                    if input_reshaped.ndim == 2:
                        reshaped_nd = input.ndim >= 3
                        # dtype is now implicit in the layout class
                        scale = getattr(self, 'input_scale', None)
                        if scale is not None:
                            scale = comfy.model_management.cast_to_device(scale, input.device, None)
                        input = QuantizedTensor.from_float(input_reshaped, self.layout_type, scale=scale)

                weight_only_quant = _use_quantized and not quantize_input and isinstance(self.weight, QuantizedTensor)
                output = self.forward_comfy_cast_weights(
                    input,
                    compute_dtype,
                    want_requant=isinstance(input, QuantizedTensor),
                    weight_only_quant=weight_only_quant,
                )

                # Reshape output back to original rank if input was >2D
                if reshaped_nd:
                    output = output.reshape((*input_shape[:-1], self.weight.shape[0]))

                return output

            def convert_weight(self, weight, inplace=False, **kwargs):
                if isinstance(weight, QuantizedTensor):
                    return weight.dequantize()
                adapter = getattr(self, "_dp4a_adapter", None)
                if adapter is not None:
                    w_amax = getattr(self, "_dp4a_w_amax", None) if adapter.is_group32 else None
                    return adapter.dequantize_weight(
                        dtype=self.factory_kwargs["dtype"],
                        device=weight.device,
                        qweight=weight,
                        w_amax_f16=w_amax,
                    )
                return weight

            def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
                if getattr(self, 'layout_type', None) is not None:
                    weight = self.weight.requantize_from_float(weight, scale="recalculate", stochastic_rounding=seed, inplace_ops=True).to(self.weight.dtype)
                else:
                    weight = weight.to(self.weight.dtype)
                if return_weight:
                    return weight

                assert inplace_update is False  # TODO: eventually remove the inplace_update stuff
                self.weight = torch.nn.Parameter(weight, requires_grad=False)

            def _apply(self, fn, recurse=True):  # This is to get torch.compile + moving weights to another device working
                res = _quantized_apply(self, fn, recurse)
                adapter = getattr(self, "_dp4a_adapter", None)
                if adapter is not None:
                    adapter.sync_from_module(self, fn)
                return res

        class MoEExperts(torch.nn.Module, MixedPrecisionOp):
            """Container for E quantized expert weights, indexed via expert_weight(i).

            The bank lives on self.weight as a single 3D tensor — either a
            compute_dtype Parameter or a Parameter wrapping a QuantizedTensor
            with leading expert dim.

            State-dict layout matches mixed_precision_ops.Linear with a leading
            expert dim:
                {prefix}.weight          quant data (storage_t), leading dim = E
                {prefix}.weight_scale    block / per-tensor scale
                {prefix}.weight_scale_2  [E] or scalar           NVFP4 only
                {prefix}.bias            [E, out_features]       optional, compute_dtype
                {prefix}.comfy_quant     json -> {{"format": "...", "num_experts": E}}

            Without comfy_quant the weight loads as a plain compute_dtype 3D Parameter [E, out, in].
            """

            _disabled_formats = disabled

            def __init__(self, num_experts: int, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
                super().__init__()
                self.num_experts = num_experts
                self.in_features = in_features
                self.out_features = out_features
                self._orig_shape = (num_experts, out_features, in_features)
                self.factory_kwargs = {"device": device, "dtype": MixedPrecisionOps._compute_dtype}
                if bias:
                    self.bias = torch.nn.Parameter(torch.empty(num_experts, out_features, **self.factory_kwargs))
                else:
                    self.register_parameter("bias", None)

                # Populated by _load_from_state_dict:
                self.weight = None
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm = MixedPrecisionOps._full_precision_mm
                self._full_precision_mm_config = False
                self._resident_bank = None
                self.nvfp4_bank = None
                self.dyn_bank = None
                self.nvfp4_layout_id = None
                self._dyn_st16_host_only = False
                self._st16_host_store = None

            def reset_parameters(self):
                return None

            def _apply(self, fn, recurse=True):
                res = _quantized_apply(self, fn, recurse)
                if self.nvfp4_bank is not None:
                    self.nvfp4_bank.sync_from_module(self)
                if self.dyn_bank is not None:
                    self.dyn_bank.sync_from_module(self)
                return res

            def _register_nvfp4_bank_buffers(self, bank: "Nvfp4ExpertBank") -> None:
                self.register_buffer("_nvfp4_block_scale", bank.w4_block_scale, persistent=False)
                self.register_buffer("_nvfp4_global_scale", bank.w4_global_scale, persistent=False)

            def _register_dyn_bank_buffers(self, bank: "Dyn2TierExpertBank") -> None:
                self.register_buffer("_dyn_tier_mask", bank.tier_mask, persistent=False)
                self.register_buffer("_dyn_w4_expert_ids", bank.w4_expert_ids, persistent=False)
                self.register_buffer("_dyn_st16_expert_ids", bank.st16_expert_ids, persistent=False)
                self.register_buffer("_dyn_w4_block_scale", bank.w4_block_scale, persistent=False)
                self.register_buffer("_dyn_w4_global_scale", bank.w4_global_scale, persistent=False)
                # Avoid duplicating the primary Parameter (self.weight) as a buffer when w4_qdata is None,
                # and keep st16_tiles out of GPU-movable buffers when host-only slab caching is enabled.
                if self._dyn_st16_host_only:
                    st16_buf = None
                else:
                    st16_buf = bank.st16_tiles if bank.w4_qdata is not None else None
                self.register_buffer("_dyn_st16_tiles", st16_buf, persistent=False)

            def set_st16_host_only(self, enabled: bool) -> None:
                """Keep cold st16_tiles pinned on CPU (excluded from GPU moves) for GPU slab caching."""
                enabled = bool(enabled)
                if self.dyn_bank is None or self.dyn_bank.st16_tiles is None:
                    self._dyn_st16_host_only = enabled
                    if not enabled:
                        self._st16_host_store = None
                    return
                if enabled:
                    host_tiles = self.dyn_bank.st16_tiles
                    if host_tiles.device.type != "cpu":
                        host_tiles = host_tiles.detach().to(device="cpu").contiguous()
                    self._dyn_st16_host_only = True
                    self._st16_host_store = _HostOnlyTensorBox(host_tiles)
                    self.dyn_bank.st16_tiles = self._st16_host_store.tensor
                    self.register_buffer("_dyn_st16_tiles", None, persistent=False)
                    if self.dyn_bank.w4_qdata is None:
                        dev = self.dyn_bank.tier_mask.device
                        self.weight = torch.nn.Parameter(
                            torch.empty((0, self.out_features, self.in_features // 2), dtype=torch.uint8, device=dev),
                            requires_grad=False,
                        )
                else:
                    tiles = (
                        self._st16_host_store.tensor
                        if self._st16_host_store is not None and self._st16_host_store.tensor is not None
                        else self.dyn_bank.st16_tiles
                    )
                    self._dyn_st16_host_only = False
                    self._st16_host_store = None
                    if tiles is not None:
                        dev = self.dyn_bank.tier_mask.device
                        if tiles.device != dev:
                            tiles = tiles.to(device=dev)
                        self.dyn_bank.st16_tiles = tiles
                    if self.dyn_bank.w4_qdata is None and tiles is not None:
                        self.weight = torch.nn.Parameter(tiles, requires_grad=False)
                        self.register_buffer("_dyn_st16_tiles", None, persistent=False)
                    else:
                        self.register_buffer("_dyn_st16_tiles", tiles, persistent=False)

            def _clear_nvfp4_state(self) -> None:
                self.nvfp4_bank = None
                self.dyn_bank = None
                self.nvfp4_layout_id = None
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm_config = False
                self._dyn_st16_host_only = False
                self._st16_host_store = None
                for buf_name in (
                    "_nvfp4_block_scale",
                    "_nvfp4_global_scale",
                    "_dyn_tier_mask",
                    "_dyn_w4_expert_ids",
                    "_dyn_st16_expert_ids",
                    "_dyn_w4_block_scale",
                    "_dyn_w4_global_scale",
                    "_dyn_st16_tiles",
                ):
                    self._buffers.pop(buf_name, None)

            def _load_from_state_dict(self, state_dict, prefix, *args):
                self._clear_nvfp4_state()
                layer_name = prefix.rstrip(".")
                experts_prefix = prefix.rsplit(".", 2)[0] + "." if "." in layer_name else ""
                has_tier_or_st16 = (
                    f"{prefix}st16_tiles" in state_dict
                    or f"{prefix}tier_mask" in state_dict
                    or (experts_prefix and f"{experts_prefix}tier_mask" in state_dict)
                )
                w4_q_cand = state_dict.get(f"{prefix}w4_qdata", None)
                has_complete_single_tier_nvfp4 = (
                    not has_tier_or_st16
                    and w4_q_cand is not None
                    and f"{prefix}w4_block_scale" in state_dict
                    and f"{prefix}w4_global_scale" in state_dict
                    and w4_q_cand.ndim == 3
                    and int(w4_q_cand.shape[0]) == self.num_experts
                )
                if has_complete_single_tier_nvfp4:
                    self._load_nvfp4_linear_from_state_dict(state_dict, prefix, *args)
                    return
                has_dyn_keys = has_tier_or_st16 or any(
                    f"{prefix}{suf}" in state_dict
                    for suf in ("w4_qdata", "w4_block_scale", "w4_global_scale")
                )
                if has_dyn_keys:
                    self._load_dyn_2tier_from_state_dict(state_dict, prefix, *args)
                    return

                layer_conf = state_dict.get(f"{prefix}comfy_quant", None)
                quant_format = json.loads(layer_conf.numpy().tobytes()).get("format") if layer_conf is not None else None
                scale = state_dict.get(f"{prefix}weight_scale", None)
                if quant_format in _GROUPED_INT8_FORMATS or (quant_format == "int8_tensorwise" and scale is not None and scale.ndim == 3):
                    # per-row scaled layouts are 2-D only: keep the bank as [E * out, in] and slice rows per expert
                    for name in ("weight", "weight_scale", "weight_s_rel", "weight_s_channel"):
                        t = state_dict.get(f"{prefix}{name}", None)
                        if t is not None and t.ndim > 1 and t.shape[0] == self.num_experts:
                            state_dict[f"{prefix}{name}"] = t.reshape(self.num_experts * t.shape[1], *t.shape[2:])
                    self._orig_shape = (self.num_experts * self.out_features, self.in_features)
                _load_quantized_module(self, super()._load_from_state_dict, state_dict, prefix, *args, load_extra_params=False)
                if self.quant_format == "nvfp4" and self.weight is not None:
                    self.nvfp4_layout_id = NVFP4_LAYOUT_COMFY_HIFIRST_BLOCKED

            def _load_dyn_2tier_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                device = self.factory_kwargs["device"]
                layer_name = prefix.rstrip(".")
                experts_prefix = prefix.rsplit(".", 2)[0] + "." if "." in layer_name else ""

                w4_qdata = state_dict.pop(f"{prefix}w4_qdata", None)
                w4_bscale = state_dict.pop(f"{prefix}w4_block_scale", None)
                w4_gscale = state_dict.pop(f"{prefix}w4_global_scale", None)
                st16_tiles = state_dict.pop(f"{prefix}st16_tiles", None)
                state_dict.pop(f"{prefix}comfy_quant", None)

                tier_mask = state_dict.get(f"{experts_prefix}tier_mask", None)
                w4_eids = state_dict.get(f"{experts_prefix}w4_expert_ids", None)
                st16_eids = state_dict.get(f"{experts_prefix}st16_expert_ids", None)
                if tier_mask is None:
                    tier_mask = state_dict.pop(f"{prefix}tier_mask", None)
                if w4_eids is None:
                    w4_eids = state_dict.pop(f"{prefix}w4_expert_ids", None)
                if st16_eids is None:
                    st16_eids = state_dict.pop(f"{prefix}st16_expert_ids", None)

                use_st16_host_only = st16_tiles is not None and resolve_st16_slab_cache_mib() > 0
                bank = Dyn2TierExpertBank.from_tensors(
                    num_experts=self.num_experts,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    tier_mask=tier_mask,
                    w4_expert_ids=w4_eids,
                    st16_expert_ids=st16_eids,
                    w4_qdata=w4_qdata,
                    w4_block_scale=w4_bscale,
                    w4_global_scale=w4_gscale,
                    st16_tiles=st16_tiles,
                    device=device,
                    st16_device="cpu" if use_st16_host_only else device,
                    layer_name=layer_name,
                )
                self.dyn_bank = bank
                self.quant_format = DYN_2TIER_FORMAT_V1
                self.layout_type = "Dyn2TierLayout"
                self.nvfp4_layout_id = NVFP4_LAYOUT_DYN_LOWFIRST_LINEAR if bank.w4_qdata is not None else None
                if use_st16_host_only:
                    primary = (
                        bank.w4_qdata
                        if bank.w4_qdata is not None
                        else torch.empty(
                            (0, self.out_features, self.in_features // 2),
                            dtype=torch.uint8,
                            device=bank.tier_mask.device,
                        )
                    )
                    self.weight = torch.nn.Parameter(primary, requires_grad=False)
                    self._dyn_st16_host_only = True
                    self._register_dyn_bank_buffers(bank)
                    self.set_st16_host_only(True)
                else:
                    primary = bank.w4_qdata if bank.w4_qdata is not None else bank.st16_tiles
                    self.weight = torch.nn.Parameter(primary, requires_grad=False)
                    self._register_dyn_bank_buffers(bank)
                peer_name = "down_proj." if prefix.endswith("gate_up_proj.") else "gate_up_proj."
                peer_has_dyn = any(
                    f"{experts_prefix}{peer_name}{suf}" in state_dict
                    for suf in ("w4_qdata", "st16_tiles")
                )
                if not peer_has_dyn and experts_prefix:
                    state_dict.pop(f"{experts_prefix}tier_mask", None)
                    state_dict.pop(f"{experts_prefix}w4_expert_ids", None)
                    state_dict.pop(f"{experts_prefix}st16_expert_ids", None)

            def convert_to_dyn_nvfp4_bank(self, device=None) -> "Dyn2TierExpertBank":
                """Convert loaded ComfyUI NVFP4 (high-first / blocked) bank once into kernel-ready low-first / linear layout."""
                if self.dyn_bank is not None:
                    return self.dyn_bank if device is None else self.dyn_bank.to(device)
                if not isinstance(self.weight, QuantizedTensor) or self.quant_format != "nvfp4":
                    raise ValueError(
                        f"convert_to_dyn_nvfp4_bank requires a loaded nvfp4 MoEExperts bank, got format={self.quant_format!r}"
                    )
                qdata = self.weight._qdata
                params = self.weight._params
                bank = convert_comfy_nvfp4_to_dyn_layout(
                    qdata,
                    params.block_scale,
                    params.scale,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    device=device,
                )
                primary = bank.w4_qdata if bank.w4_qdata is not None else bank.st16_tiles
                self.weight = torch.nn.Parameter(primary, requires_grad=False)
                self.dyn_bank = bank
                self.quant_format = DYN_2TIER_FORMAT_V1
                self.layout_type = "Dyn2TierLayout"
                self.nvfp4_layout_id = NVFP4_LAYOUT_DYN_LOWFIRST_LINEAR
                self._register_dyn_bank_buffers(bank)
                bank.sync_from_module(self)
                return bank

            def _load_nvfp4_linear_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                device = self.factory_kwargs["device"]
                layer_name = prefix.rstrip(".")
                w4_qdata = state_dict.pop(f"{prefix}w4_qdata", None)
                w4_bscale = state_dict.pop(f"{prefix}w4_block_scale", None)
                w4_gscale = state_dict.pop(f"{prefix}w4_global_scale", None)
                state_dict.pop(f"{prefix}comfy_quant", None)

                bank = Nvfp4ExpertBank.from_tensors(
                    num_experts=self.num_experts,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    w4_qdata=w4_qdata,
                    w4_block_scale=w4_bscale,
                    w4_global_scale=w4_gscale,
                    device=device,
                    layer_name=layer_name,
                )
                self.nvfp4_bank = bank
                self.quant_format = NVFP4_LINEAR_FORMAT_V1
                self.layout_type = "Nvfp4LinearLayout"
                self.nvfp4_layout_id = NVFP4_LAYOUT_LOWFIRST_LINEAR
                self.weight = torch.nn.Parameter(bank.w4_qdata, requires_grad=False)
                self._register_nvfp4_bank_buffers(bank)
                bank.sync_from_module(self)

            def convert_to_nvfp4_linear_bank(self, device=None) -> "Nvfp4ExpertBank":
                """Convert loaded ComfyUI NVFP4 (high-first / blocked) bank once into kernel-ready low-first / linear layout."""
                if self.nvfp4_bank is not None:
                    return self.nvfp4_bank if device is None else self.nvfp4_bank.to(device)
                if not isinstance(self.weight, QuantizedTensor) or self.quant_format != "nvfp4":
                    raise ValueError(
                        f"convert_to_nvfp4_linear_bank requires a loaded nvfp4 MoEExperts bank, got format={self.quant_format!r}"
                    )
                qdata = self.weight._qdata
                params = self.weight._params
                bank = convert_comfy_nvfp4_to_linear_layout(
                    qdata,
                    params.block_scale,
                    params.scale,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    device=device,
                )
                self.weight = torch.nn.Parameter(bank.w4_qdata, requires_grad=False)
                self.nvfp4_bank = bank
                self.quant_format = NVFP4_LINEAR_FORMAT_V1
                self.layout_type = "Nvfp4LinearLayout"
                self.nvfp4_layout_id = NVFP4_LAYOUT_LOWFIRST_LINEAR
                self._register_nvfp4_bank_buffers(bank)
                bank.sync_from_module(self)
                return bank

            def expert_weight(self, i: int):
                """Expert i's weight (Tensor or per-expert QuantizedTensor view)."""
                if self.dyn_bank is not None:
                    return self.dyn_bank.dequantize_expert(i, dtype=self.factory_kwargs["dtype"])
                if self.nvfp4_bank is not None:
                    return self.nvfp4_bank.dequantize_expert(i, dtype=self.factory_kwargs["dtype"])
                if isinstance(self.weight, QuantizedTensor):
                    return self._expert_qt_from(self.weight, i)
                return self.weight[i]

            def _cast_bank(self, input):
                if self.dyn_bank is not None:
                    return contextlib.nullcontext((self.dyn_bank, self.bias))
                if self.nvfp4_bank is not None:
                    return contextlib.nullcontext((self.nvfp4_bank, self.bias))
                # A quantized bank stays quantized: the layouts dequantize one [out, in] matrix at a time, per expert.
                if isinstance(self.weight, QuantizedTensor):
                    return CastBiasWeightContext(self, input=None, dtype=self.weight.dtype, device=input.device, bias_dtype=input.dtype, offloadable=True)
                return CastBiasWeightContext(self, input, offloadable=True)

            def _dequantize_bank(self, weight, dtype):
                # in expert chunks: the W4A8 dequantize kernel allocates over twice its output in temporaries
                flat = QuantizedTensor(weight._qdata, weight._layout_cls, dataclasses.replace(weight._params, orig_dtype=dtype))
                out = torch.empty((self.num_experts, self.out_features, self.in_features), dtype=dtype, device=weight.device)
                step = max(1, (256 << 20) // (self.out_features * self.in_features * out.element_size()))
                for first in range(0, self.num_experts, step):
                    last = min(first + step, self.num_experts)
                    out[first:last] = self._bank_rows(flat, first, last).dequantize().view(last - first, self.out_features, self.in_features)
                return out

            def _bank_rows(self, weight: QuantizedTensor, first: int, last: int) -> QuantizedTensor:
                """Experts [first, last) of a flat [E * out, in] bank as one QuantizedTensor."""
                params = weight._params
                rows = slice(first * self.out_features, last * self.out_features)
                per_row = {f.name: getattr(params, f.name)[rows] for f in dataclasses.fields(params) if torch.is_tensor(getattr(params, f.name)) and getattr(params, f.name).ndim >= 1 and getattr(params, f.name).shape[0] == weight._qdata.shape[0]}
                return QuantizedTensor(weight._qdata[rows], weight._layout_cls, dataclasses.replace(params, orig_shape=((last - first) * self.out_features, self.in_features), **per_row))

            @contextlib.contextmanager
            def bank_resident(self, input):
                """Cast the whole bank once; expert_linear inside reuses the cast.
                Not re-entrant — do not nest calls on the same instance.
                """
                with self._cast_bank(input) as (weight, bias):
                    if self._full_precision_mm and isinstance(weight, QuantizedTensor) and weight._qdata.ndim == 2:  # flat per-row banks; 3-D banks dequantize per expert
                        weight = self._dequantize_bank(weight, input.dtype)
                    self._resident_bank = (weight, bias)
                    try:
                        yield self
                    finally:
                        self._resident_bank = None

            def expert_linear(self, input: torch.Tensor, i: int) -> torch.Tensor:
                """Linear against expert i's weight (with optional bias)."""
                resident = getattr(self, "_resident_bank", None)
                if resident is not None:
                    weight, bias = resident
                    return self._expert_linear_impl(input, weight, bias, i)
                with self._cast_bank(input) as (weight, bias):
                    return self._expert_linear_impl(input, weight, bias, i)

            def _expert_linear_impl(self, input, weight, bias, i):
                if isinstance(weight, (Dyn2TierExpertBank, Nvfp4ExpertBank)):
                    w_deq = weight.dequantize_expert(i, dtype=input.dtype, device=input.device)
                    b = cast_to_input(bias[i], input, copy=False) if bias is not None else None
                    return torch.nn.functional.linear(input, w_deq, b)
                if isinstance(weight, QuantizedTensor):
                    qw = self._expert_qt_from(weight, i)
                else:
                    qw = cast_to_input(weight[i], input, copy=False)
                b = cast_to_input(bias[i], input, copy=False) if bias is not None else None

                if isinstance(qw, QuantizedTensor):
                    use_fast = (
                        not self._full_precision_mm
                        and qw.layout_cls.supports_fast_matmul()
                        and input.dim() == 2
                    )
                    if use_fast:
                        qin = QuantizedTensor.from_float(input, self.layout_type) if QUANT_ALGOS[self.quant_format].get("quantize_input", True) else input
                        return torch.nn.functional.linear(qin, qw, b)
                    qw = cast_to_input(qw.dequantize(), input, copy=False)
                return torch.nn.functional.linear(input, qw, b)

            def _expert_qt_from(self, weight: QuantizedTensor, i: int) -> QuantizedTensor:
                """Build a per-expert QuantizedTensor by indexing into a resident bank."""
                if weight._qdata.ndim == 2:
                    return self._bank_rows(weight, i, i + 1)
                params = weight._params
                kwargs = {
                    "scale": params.scale[i] if params.scale.dim() else params.scale,
                    "orig_dtype": params.orig_dtype,
                    "orig_shape": (self.out_features, self.in_features),
                }
                if hasattr(params, "block_scale"): # NVFP4
                    kwargs["block_scale"] = params.block_scale[i]
                if hasattr(params, "quant_group_size"):
                    kwargs["quant_group_size"] = params.quant_group_size
                if hasattr(params, "convrot"):
                    kwargs["convrot"] = params.convrot
                if hasattr(params, "convrot_groupsize"):
                    kwargs["convrot_groupsize"] = params.convrot_groupsize
                if hasattr(params, "linear_dtype"):
                    kwargs["linear_dtype"] = params.linear_dtype
                return QuantizedTensor(weight._qdata[i], weight._layout_cls, type(params)(**kwargs))

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix, extra_quant_conf={"num_experts": self.num_experts})

        class Embedding(manual_cast.Embedding):
            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                weight_key = f"{prefix}weight"
                layer_conf = state_dict.pop(f"{prefix}comfy_quant", None)
                if layer_conf is not None:
                    layer_conf = json.loads(layer_conf.numpy().tobytes())

                # Only fp8 and int8_tensorwise support per-row dequant via index select.
                # Block-scaled formats (NVFP4, MXFP8) can't do per-row lookup efficiently.
                quant_format = layer_conf.get("format") if layer_conf is not None else None
                manually_loaded_keys = []

                if quant_format in ("float8_e4m3fn", "float8_e5m2", "int8_tensorwise") and weight_key in state_dict:
                    self.quant_format = quant_format
                    qconfig = QUANT_ALGOS[quant_format]
                    self.layout_type = qconfig["comfy_tensor_layout"]
                    layout_cls = get_layout_class(self.layout_type)
                    weight = state_dict.pop(weight_key)
                    manually_loaded_keys.append(weight_key)

                    scale_key = f"{prefix}weight_scale"
                    scale = state_dict.pop(scale_key, None)
                    if scale is not None:
                        scale = scale.float()
                        manually_loaded_keys.append(scale_key)

                    extra = {}
                    if quant_format == "int8_tensorwise" and layer_conf.get("convrot", False):
                        # rotated embedding table: record it so the forward un-rotates after lookup
                        extra["convrot"] = True
                        extra["convrot_groupsize"] = int(layer_conf.get("convrot_groupsize", 256))
                    target_w = weight.to(dtype=qconfig["storage_t"])
                    if getattr(self, "_comfy_host_only", False):
                        target_w = target_w.to(device="cpu")
                        if scale is not None:
                            scale = scale.to(device="cpu")
                    params = layout_cls.Params(
                        scale=scale if scale is not None else torch.ones((), dtype=torch.float32),
                        orig_dtype=MixedPrecisionOps._compute_dtype,
                        orig_shape=(self.num_embeddings, self.embedding_dim),
                        **extra,
                    )
                    self.weight = torch.nn.Parameter(
                        QuantizedTensor(target_w, qconfig["comfy_tensor_layout"], params),
                        requires_grad=False)
                elif layer_conf is not None:
                    # Unsupported format — restore the marker so it round-trips; fall through to default load.
                    state_dict[f"{prefix}comfy_quant"] = torch.tensor(
                        list(json.dumps(layer_conf).encode('utf-8')), dtype=torch.uint8)

                super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
                for k in manually_loaded_keys:
                    if k in missing_keys:
                        missing_keys.remove(k)

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix)

            def host_rows(self, input, out_dtype=None):
                weight = self.weight
                if not isinstance(weight, QuantizedTensor):
                    return super().host_rows(input, out_dtype=out_dtype)
                if self.quant_format in ("float8_e4m3fn", "float8_e5m2"):
                    # Gather ONLY selected FP8 rows + applicable scales on host before transferring & dequantizing.
                    idx_cpu = input.reshape(-1).to(device="cpu", dtype=torch.long)
                    qdata = weight._qdata
                    idx_q = idx_cpu if qdata.device.type == "cpu" else idx_cpu.to(qdata.device)
                    rows_q = qdata.index_select(0, idx_q)
                    target_dtype = out_dtype if out_dtype is not None else weight._params.orig_dtype
                    scale = getattr(weight._params, "scale", None)
                    if scale is not None:
                        if scale.ndim >= 1 and scale.shape[0] == qdata.shape[0]:
                            idx_s = idx_cpu if scale.device.type == "cpu" else idx_cpu.to(scale.device)
                            scale = scale.index_select(0, idx_s)
                            while scale.ndim < rows_q.ndim:
                                scale = scale.unsqueeze(-1)
                        scale = scale.to(device=input.device, dtype=target_dtype)
                    x = rows_q.to(device=input.device, dtype=target_dtype)
                    if scale is not None:
                        x = x * scale
                    return x.view(*input.shape, x.shape[-1])
                if self.quant_format != "int8_tensorwise":
                    return self.forward_comfy_cast_weights(input, out_dtype=out_dtype)
                idx = input.reshape(-1).cpu()
                params = weight._params
                scale = params.scale[idx] if params.scale.dim() >= 2 else params.scale  # per-row scale is [vocab, 1], as dequantize_embedding expects
                params = dataclasses.replace(params, scale=scale.to(input.device))
                rows = weight._qdata[idx].to(input.device)
                x = get_layout_class(self.layout_type).dequantize_embedding(rows, params, torch.arange(idx.numel(), device=input.device))
                x = x.view(*input.shape, x.shape[-1])
                return x if out_dtype is None else x.to(dtype=out_dtype)

            def forward_comfy_cast_weights(self, input, out_dtype=None):
                weight = self.weight

                # Optimized path: lookup in fp8/int8, dequantize only the selected rows.
                if isinstance(weight, QuantizedTensor) and len(self.weight_function) == 0:
                    with CastBiasWeightContext(self, device=input.device, dtype=weight.dtype, offloadable=True) as (qdata, _bias):
                        if isinstance(qdata, QuantizedTensor):
                            params = qdata._params
                            scale = params.scale
                            qdata = qdata._qdata
                        else:
                            params = weight._params
                            scale = None

                        # int8: per-row scale possible ConvRot, so let the layout do the gather
                        if self.quant_format == "int8_tensorwise":
                            x = get_layout_class(self.layout_type).dequantize_embedding(qdata, params, input)
                            return x if out_dtype is None else x.to(dtype=out_dtype)

                        x = torch.nn.functional.embedding(
                            input, qdata, self.padding_idx, self.max_norm,
                            self.norm_type, self.scale_grad_by_freq, self.sparse)
                    target_dtype = out_dtype if out_dtype is not None else weight._params.orig_dtype
                    x = x.to(dtype=target_dtype)
                    if scale is not None:
                        x = x * scale.to(dtype=target_dtype)
                    return x

                # Fallback for non-quantized or weight_function (LoRA) case
                return super().forward_comfy_cast_weights(input, out_dtype=out_dtype)

    return MixedPrecisionOps

def get_disabled_quant_formats(device=None):
    disabled = set()
    if not comfy.model_management.supports_nvfp4_compute(device):
        disabled.add("nvfp4")
    if not comfy.model_management.supports_mxfp8_compute(device):
        disabled.add("mxfp8")
    if not comfy.model_management.supports_fp8_compute(device):
        disabled.add("float8_e4m3fn")
        disabled.add("float8_e5m2")
    if not comfy.model_management.supports_int8_compute(device):
        disabled.update(_INT8_COMPUTE_FORMATS)
    return disabled


@contextlib.contextmanager
def use_quantized_matmul(model, device):
    disabled = get_disabled_quant_formats(device)
    previous = []
    try:
        for module in model.modules():
            if isinstance(module, MixedPrecisionOp) and module.can_use_quantized_matmul(disabled):
                previous.append((module, module._full_precision_mm))
                module._full_precision_mm = False
        yield
    finally:
        for module, full_precision_mm in previous:
            module._full_precision_mm = full_precision_mm


def pick_operations(weight_dtype, compute_dtype, load_device=None, disable_fast_fp8=False, fp8_optimizations=False, model_config=None):
    if model_config and hasattr(model_config, 'quant_config') and model_config.quant_config:
        logging.info("Using mixed precision operations")
        disabled = get_disabled_quant_formats(load_device)
        logging.info("Native ops: {} {}".format(", ".join(QUANT_ALGOS.keys() - disabled), ", emulated ops: {}".format(", ".join(disabled)) if len(disabled) > 0 else ""))
        return mixed_precision_ops(model_config.quant_config, compute_dtype, disabled=disabled)

    fp8_compute = comfy.model_management.supports_fp8_compute(load_device)
    if (
        fp8_compute and
        (fp8_optimizations or PerformanceFeature.Fp8MatrixMultiplication in args.fast) and
        not disable_fast_fp8
    ):
        return fp8_ops

    if (
        PerformanceFeature.CublasOps in args.fast and
        CUBLAS_IS_AVAILABLE and
        weight_dtype == torch.float16 and
        (compute_dtype == torch.float16 or compute_dtype is None)
    ):
        logging.info("Using cublas ops")
        return cublas_ops

    if compute_dtype is None or weight_dtype == compute_dtype:
        return disable_weight_init

    return manual_cast


# ==============================================================================
# Single-Tier NVFP4 Expert Bank, NVRTC Op Resolver & W8A8-G32 / DP4A Adapter
# ==============================================================================

NVFP4_LINEAR_FORMAT_V1 = "nvfp4_linear_v1"
DYN_2TIER_FORMAT_V1 = "dyn_2tier_w4_st16_v1"
NVFP4_LAYOUT_COMFY_HIFIRST_BLOCKED = "nvfp4_comfy_hifirst_blocked"
NVFP4_LAYOUT_LOWFIRST_LINEAR = "nvfp4_e2m1_g16_lowfirst_linear"
NVFP4_LAYOUT_DYN_LOWFIRST_LINEAR = NVFP4_LAYOUT_LOWFIRST_LINEAR

_NVFP4_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_CONVROT_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _unswizzle_nvfp4_block_scales_batched(
    blocked_scales: torch.Tensor,
    num_rows: int,
    num_cols: int,
) -> torch.Tensor:
    """Unswizzle cuBLAS blocked NVFP4 E4M3 scales ``[E, pad_R, pad_C]`` or ``[pad_R, pad_C]`` -> ``[..., num_rows, num_cols]``."""
    was_2d = blocked_scales.ndim == 2
    bs = blocked_scales.unsqueeze(0) if was_2d else blocked_scales
    if bs.ndim != 3:
        raise ValueError(f"Expected 2D or 3D blocked NVFP4 scales, got shape {tuple(blocked_scales.shape)}")
    e_cnt = bs.shape[0]
    n_row_blocks = (num_rows + 127) // 128
    n_col_blocks = (num_cols + 3) // 4
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4
    if bs.shape[1] * bs.shape[2] < padded_rows * padded_cols:
        raise ValueError(
            f"Blocked NVFP4 scale shape {tuple(blocked_scales.shape)} too small for "
            f"padded ({padded_rows}, {padded_cols}) covering ({num_rows}, {num_cols})"
        )
    step1 = bs.contiguous().reshape(e_cnt, -1, 32, 16)
    step2 = step1.reshape(e_cnt, -1, 32, 4, 4).transpose(2, 3)
    step3 = step2.reshape(e_cnt, n_row_blocks, n_col_blocks, 4, 32, 4)
    step4 = step3.reshape(e_cnt, n_row_blocks, n_col_blocks, 128, 4)
    step5 = step4.permute(0, 1, 3, 2, 4)
    unblocked = step5.reshape(e_cnt, padded_rows, padded_cols)[:, :num_rows, :num_cols].contiguous()
    return unblocked[0] if was_2d else unblocked


def convert_comfy_nvfp4_to_linear_layout(
    qdata: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    device: torch.device | str | None = None,
) -> "Nvfp4ExpertBank":
    """Convert ComfyUI NVFP4 (high-first nibbles, cuBLAS-swizzled E4M3 scales) to kernel-ready low-first / linear layout.

    - Swaps nibbles so even-indexed element ``2j`` occupies the low nibble and ``2j+1`` the high nibble.
    - Unswizzles ``block_scale`` into row-major ``[E, N, K//16]`` ``float8_e4m3fn``.
    - Normalizes ``global_scale`` to ``float32 [E]``.
    """
    was_2d = qdata.ndim == 2
    qd = qdata.unsqueeze(0) if was_2d else qdata
    bs = block_scale.unsqueeze(0) if block_scale.ndim == 2 else block_scale
    if qd.ndim != 3 or qd.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 [E, N, K//2] Comfy NVFP4 qdata, got {qd.dtype} {tuple(qd.shape)}")
    e_cnt = int(qd.shape[0])
    n = int(out_features)
    k = int(in_features)
    if k % 16 != 0:
        raise ValueError(f"NVFP4 in_features must be divisible by 16, got {k}")
    if qd.shape[1] < n or qd.shape[2] < k // 2:
        raise ValueError(f"NVFP4 qdata shape {tuple(qd.shape)} smaller than ({e_cnt}, {n}, {k // 2})")

    target_dev = qd.device if device is None else torch.device(device)
    qd_slice = qd[:, :n, : k // 2].to(device=target_dev)
    w4_qdata = (((qd_slice & 0x0F) << 4) | ((qd_slice >> 4) & 0x0F)).contiguous()

    bs_dev = bs.to(device=target_dev)
    if bs_dev.dtype == torch.uint8:
        bs_dev = bs_dev.view(torch.float8_e4m3fn)
    elif bs_dev.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected uint8 or float8_e4m3fn NVFP4 block_scale, got {bs_dev.dtype}")
    w4_bscale = _unswizzle_nvfp4_block_scales_batched(bs_dev, n, k // 16)

    gs = global_scale.to(device=target_dev, dtype=torch.float32)
    if gs.ndim == 0:
        w4_gscale = gs.reshape(1).expand(e_cnt).contiguous()
    elif gs.numel() == e_cnt:
        w4_gscale = gs.reshape(e_cnt).contiguous()
    else:
        raise ValueError(f"NVFP4 global_scale numel {gs.numel()} incompatible with num_experts={e_cnt}")

    return Nvfp4ExpertBank(
        num_experts=e_cnt,
        out_features=n,
        in_features=k,
        w4_qdata=w4_qdata,
        w4_block_scale=w4_bscale,
        w4_global_scale=w4_gscale,
        format_version=NVFP4_LINEAR_FORMAT_V1,
        w4_layout_id=NVFP4_LAYOUT_LOWFIRST_LINEAR,
    )


class Nvfp4ExpertBank:
    """Validated single-tier NVFP4 MoE expert bank (low-first E2M1 nibbles + linear E4M3 block scales)."""

    def __init__(
        self,
        *,
        num_experts: int,
        out_features: int,
        in_features: int,
        w4_qdata: torch.Tensor,
        w4_block_scale: torch.Tensor,
        w4_global_scale: torch.Tensor,
        format_version: str = NVFP4_LINEAR_FORMAT_V1,
        w4_layout_id: str = NVFP4_LAYOUT_LOWFIRST_LINEAR,
    ) -> None:
        self.num_experts = int(num_experts)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.w4_qdata = w4_qdata
        self.w4_block_scale = w4_block_scale
        self.w4_global_scale = w4_global_scale
        self.format_version = str(format_version)
        self.w4_layout_id = str(w4_layout_id)
        self.validate()

    def validate(self, layer_name: str = "") -> None:
        tag = f" ({layer_name})" if layer_name else ""
        if self.format_version != NVFP4_LINEAR_FORMAT_V1:
            raise ValueError(f"Unsupported NVFP4 linear bank format{tag}: {self.format_version!r}")
        e_cnt, n, k = self.num_experts, self.out_features, self.in_features
        if k % 16 != 0:
            raise ValueError(f"NVFP4 in_features must be divisible by 16{tag}, got {k}")
        if self.w4_qdata is None or self.w4_block_scale is None or self.w4_global_scale is None:
            raise ValueError(f"Missing NVFP4 bank tensors{tag}")
        if self.w4_qdata.dtype != torch.uint8 or tuple(self.w4_qdata.shape) != (e_cnt, n, k // 2):
            raise ValueError(
                f"Invalid w4_qdata{tag}: expected uint8 {(e_cnt, n, k // 2)}, "
                f"got {self.w4_qdata.dtype} {tuple(self.w4_qdata.shape)}"
            )
        if self.w4_block_scale.dtype == torch.uint8:
            self.w4_block_scale = self.w4_block_scale.view(torch.float8_e4m3fn)
        if self.w4_block_scale.dtype != torch.float8_e4m3fn or tuple(self.w4_block_scale.shape) != (e_cnt, n, k // 16):
            raise ValueError(
                f"Invalid w4_block_scale{tag}: expected float8_e4m3fn {(e_cnt, n, k // 16)}, "
                f"got {self.w4_block_scale.dtype} {tuple(self.w4_block_scale.shape)}"
            )
        if self.w4_global_scale.numel() != e_cnt:
            raise ValueError(
                f"Invalid w4_global_scale{tag}: expected {e_cnt} elements, got {self.w4_global_scale.numel()}"
            )
        self.w4_global_scale = self.w4_global_scale.to(torch.float32).reshape(e_cnt)

    @classmethod
    def from_tensors(
        cls,
        *,
        num_experts: int,
        out_features: int,
        in_features: int,
        w4_qdata: torch.Tensor | None,
        w4_block_scale: torch.Tensor | None,
        w4_global_scale: torch.Tensor | None,
        device: torch.device | str | None = None,
        layer_name: str = "",
    ) -> "Nvfp4ExpertBank":
        def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None or device is None:
                return t
            return t.to(device=device)

        bank = cls(
            num_experts=num_experts,
            out_features=out_features,
            in_features=in_features,
            w4_qdata=_mv(w4_qdata),  # type: ignore[arg-type]
            w4_block_scale=_mv(w4_block_scale),  # type: ignore[arg-type]
            w4_global_scale=_mv(w4_global_scale),  # type: ignore[arg-type]
        )
        bank.validate(layer_name=layer_name)
        return bank

    def sync_from_module(self, module: torch.nn.Module) -> None:
        """Keep bank tensor references synchronized with module parameters/buffers after ``_apply``."""
        w = getattr(module, "weight", None)
        if w is not None and not isinstance(w, QuantizedTensor):
            self.w4_qdata = w.data if isinstance(w, torch.nn.Parameter) else w
        bs = getattr(module, "_nvfp4_block_scale", None)
        if bs is not None:
            self.w4_block_scale = bs
        gs = getattr(module, "_nvfp4_global_scale", None)
        if gs is not None:
            self.w4_global_scale = gs

    def to(self, device: torch.device | str) -> "Nvfp4ExpertBank":
        dev = torch.device(device)
        return Nvfp4ExpertBank(
            num_experts=self.num_experts,
            out_features=self.out_features,
            in_features=self.in_features,
            w4_qdata=self.w4_qdata.to(dev),
            w4_block_scale=self.w4_block_scale.to(dev),
            w4_global_scale=self.w4_global_scale.to(dev),
            format_version=self.format_version,
            w4_layout_id=self.w4_layout_id,
        )

    def dequantize_expert(
        self,
        expert_id: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Dequantize one expert ``[N, K]`` from low-first linear NVFP4 storage."""
        eid = int(expert_id)
        if eid < 0 or eid >= self.num_experts:
            raise IndexError(f"Expert id {eid} out of range [0, {self.num_experts})")
        dev = self.w4_qdata.device if device is None else torch.device(device)
        qd = self.w4_qdata[eid].to(dev)
        bs = self.w4_block_scale[eid].to(dev).float()
        gs = self.w4_global_scale[eid].to(dev).float()
        lut = torch.tensor(_NVFP4_E2M1_LUT, dtype=torch.float32, device=dev)
        lo = qd & 0x0F
        hi = (qd >> 4) & 0x0F
        nibs = torch.stack([lo, hi], dim=-1).reshape(self.out_features, self.in_features)
        mag = lut[(nibs & 0x07).long()]
        sgn = torch.where((nibs & 0x08) != 0, -1.0, 1.0)
        vals = (mag * sgn).reshape(self.out_features, self.in_features // 16, 16)
        out = (vals * bs.unsqueeze(-1) * gs).reshape(self.out_features, self.in_features)
        return out.to(dtype=dtype)


def convert_comfy_nvfp4_to_dyn_layout(
    qdata: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    device: torch.device | str | None = None,
) -> "Dyn2TierExpertBank":
    """Convert ComfyUI NVFP4 (high-first nibbles, cuBLAS-swizzled E4M3 scales) to Dyn 2-tier layout."""
    lin_bank = convert_comfy_nvfp4_to_linear_layout(
        qdata,
        block_scale,
        global_scale,
        out_features=out_features,
        in_features=in_features,
        device=device,
    )
    e_cnt = lin_bank.num_experts
    target_dev = lin_bank.w4_qdata.device
    tier_mask = torch.ones((e_cnt,), dtype=torch.uint8, device=target_dev)
    w4_ids = torch.arange(e_cnt, dtype=torch.int16, device=target_dev)
    st16_ids = torch.empty((0,), dtype=torch.int16, device=target_dev)
    return Dyn2TierExpertBank(
        num_experts=e_cnt,
        out_features=lin_bank.out_features,
        in_features=lin_bank.in_features,
        tier_mask=tier_mask,
        w4_expert_ids=w4_ids,
        st16_expert_ids=st16_ids,
        w4_qdata=lin_bank.w4_qdata,
        w4_block_scale=lin_bank.w4_block_scale,
        w4_global_scale=lin_bank.w4_global_scale,
        st16_tiles=None,
        format_version=DYN_2TIER_FORMAT_V1,
        w4_layout_id=NVFP4_LAYOUT_DYN_LOWFIRST_LINEAR,
    )


def resolve_st16_slab_cache_mib(device: torch.device | str | None = None) -> int:
    """Return configured GPU slab cache budget (MiB) for host-resident st16x256 cold experts, or 0 if disabled.

    Honors ``COMFY_QWEN4_ST16_CACHE_MIB`` when set (``0``/``off`` disables, positive int sets MiB).
    When unset, automatically enables a bounded slab cache on GPUs with < 15 GiB total VRAM so the
    hot spine (dense weights + hot NVFP4 experts) stays 100% resident without PCIe thrashing.
    """
    env_val = os.environ.get("COMFY_QWEN4_ST16_CACHE_MIB", "").strip().lower()
    if env_val:
        if env_val in ("0", "off", "false", "no", "none"):
            return 0
        try:
            return max(0, int(env_val))
        except ValueError:
            logging.warning("Ignoring invalid COMFY_QWEN4_ST16_CACHE_MIB=%r", env_val)
            return 0

    if not torch.cuda.is_available():
        return 0
    try:
        if device is not None:
            dev = torch.device(device)
            if dev.type != "cuda":
                return 0
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
        else:
            dev = comfy.model_management.get_torch_device()
            if dev.type != "cuda":
                return 0
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
        total_bytes = int(torch.cuda.get_device_properties(idx).total_memory)
    except Exception:
        return 0

    if 9 * (1024 ** 3) <= total_bytes < 15 * (1024 ** 3):
        total_mib = total_bytes // (1024 * 1024)
        return max(512, min(2600, total_mib - 9600))
    return 0


class _HostOnlyTensorBox(torch.nn.Module):
    """Host-resident tensor container excluded from GPU ``.to(cuda)`` moves and VRAM accounting."""

    def __init__(self, tensor: torch.Tensor) -> None:
        super().__init__()
        self._comfy_host_only = True
        if tensor.device.type != "cpu":
            tensor = tensor.detach().to(device="cpu").contiguous()
        self.register_buffer("tensor", tensor, persistent=False)

    def _apply(self, fn, recurse=True):
        probe = fn(torch.empty((1,), dtype=torch.float32, device="cpu"))
        if probe.device.type != "cpu":
            return self
        return super()._apply(fn, recurse)

    def ensure_pinned(self) -> torch.Tensor:
        t = self.tensor
        assert t is not None
        if t.device.type == "cpu" and not t.is_pinned() and torch.cuda.is_available():
            t = t.contiguous().pin_memory()
            self.register_buffer("tensor", t, persistent=False)
        return t


class Dyn2TierExpertBank:
    """Validated versioned Dyn 2-tier MoE expert bank (NVFP4 low-first linear + optional st16 tiles)."""

    def __init__(
        self,
        *,
        num_experts: int,
        out_features: int,
        in_features: int,
        tier_mask: torch.Tensor,
        w4_expert_ids: torch.Tensor,
        st16_expert_ids: torch.Tensor,
        w4_qdata: torch.Tensor | None,
        w4_block_scale: torch.Tensor | None,
        w4_global_scale: torch.Tensor | None,
        st16_tiles: torch.Tensor | None,
        format_version: str = DYN_2TIER_FORMAT_V1,
        w4_layout_id: str = NVFP4_LAYOUT_DYN_LOWFIRST_LINEAR,
    ) -> None:
        self.num_experts = int(num_experts)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.tier_mask = tier_mask
        self.w4_expert_ids = w4_expert_ids
        self.st16_expert_ids = st16_expert_ids
        self.w4_qdata = w4_qdata
        self.w4_block_scale = w4_block_scale
        self.w4_global_scale = w4_global_scale
        self.st16_tiles = st16_tiles
        self.format_version = str(format_version)
        self.w4_layout_id = str(w4_layout_id)
        self._w4_id_to_local: dict[int, int] = {}
        self._st16_id_to_local: dict[int, int] = {}
        self.validate()

    def validate(self, layer_name: str = "") -> None:
        tag = f" ({layer_name})" if layer_name else ""
        if self.format_version != DYN_2TIER_FORMAT_V1:
            raise ValueError(f"Unsupported Dyn 2-tier format{tag}: {self.format_version!r}")
        if self.tier_mask is None or self.tier_mask.ndim != 1 or self.tier_mask.shape[0] != self.num_experts:
            raise ValueError(
                f"Invalid Dyn tier_mask{tag}: expected 1D length {self.num_experts}, "
                f"got {None if self.tier_mask is None else tuple(self.tier_mask.shape)}"
            )
        w4_ids = [int(x) for x in self.w4_expert_ids.tolist()] if self.w4_expert_ids is not None else []
        st_ids = [int(x) for x in self.st16_expert_ids.tolist()] if self.st16_expert_ids is not None else []
        if len(w4_ids) + len(st_ids) != self.num_experts:
            raise ValueError(
                f"Dyn expert ID partition mismatch{tag}: len(w4)={len(w4_ids)} + len(st16)={len(st_ids)} != {self.num_experts}"
            )
        combined = set(w4_ids) | set(st_ids)
        if len(combined) != self.num_experts or combined != set(range(self.num_experts)):
            raise ValueError(f"Dyn expert IDs{tag} must form an exact disjoint partition of 0..{self.num_experts - 1}")
        mask_list = [int(x) for x in self.tier_mask.tolist()]
        for eid in w4_ids:
            if mask_list[eid] != 1:
                raise ValueError(f"Dyn tier_mask[{eid}] != 1 for W4 expert{tag}")
        for eid in st_ids:
            if mask_list[eid] != 0:
                raise ValueError(f"Dyn tier_mask[{eid}] != 0 for st16 expert{tag}")

        n, k = self.out_features, self.in_features
        if w4_ids:
            if self.w4_qdata is None or self.w4_block_scale is None or self.w4_global_scale is None:
                raise ValueError(f"Missing W4 NVFP4 tensors{tag} for {len(w4_ids)} W4 experts")
            if self.w4_qdata.dtype != torch.uint8 or tuple(self.w4_qdata.shape) != (len(w4_ids), n, k // 2):
                raise ValueError(
                    f"Invalid w4_qdata{tag}: expected uint8 {(len(w4_ids), n, k // 2)}, "
                    f"got {self.w4_qdata.dtype} {tuple(self.w4_qdata.shape)}"
                )
            if self.w4_block_scale.dtype == torch.uint8:
                self.w4_block_scale = self.w4_block_scale.view(torch.float8_e4m3fn)
            if self.w4_block_scale.dtype != torch.float8_e4m3fn or tuple(self.w4_block_scale.shape) != (len(w4_ids), n, k // 16):
                raise ValueError(
                    f"Invalid w4_block_scale{tag}: expected float8_e4m3fn {(len(w4_ids), n, k // 16)}, "
                    f"got {self.w4_block_scale.dtype} {tuple(self.w4_block_scale.shape)}"
                )
            if self.w4_global_scale.numel() != len(w4_ids):
                raise ValueError(
                    f"Invalid w4_global_scale{tag}: expected {len(w4_ids)} elements, got {self.w4_global_scale.numel()}"
                )
            self.w4_global_scale = self.w4_global_scale.to(torch.float32).reshape(len(w4_ids))

        if st_ids:
            if self.st16_tiles is None:
                raise ValueError(f"Missing st16_tiles{tag} for {len(st_ids)} st16 experts")
            if n % 16 != 0 or k % 256 != 0:
                raise ValueError(f"st16 requires N%16==0 and K%256==0{tag}, got N={n}, K={k}")
            exp_st_shape = (len(st_ids), n // 16, k // 256, 328)
            if self.st16_tiles.dtype != torch.int32 or tuple(self.st16_tiles.shape) != exp_st_shape:
                raise ValueError(
                    f"Invalid st16_tiles{tag}: expected int32 {exp_st_shape}, "
                    f"got {self.st16_tiles.dtype} {tuple(self.st16_tiles.shape)}"
                )

        self._w4_id_to_local = {eid: idx for idx, eid in enumerate(w4_ids)}
        self._st16_id_to_local = {eid: idx for idx, eid in enumerate(st_ids)}

    @classmethod
    def from_tensors(
        cls,
        *,
        num_experts: int,
        out_features: int,
        in_features: int,
        tier_mask: torch.Tensor | None,
        w4_expert_ids: torch.Tensor | None,
        st16_expert_ids: torch.Tensor | None,
        w4_qdata: torch.Tensor | None,
        w4_block_scale: torch.Tensor | None,
        w4_global_scale: torch.Tensor | None,
        st16_tiles: torch.Tensor | None,
        device: torch.device | str | None = None,
        st16_device: torch.device | str | None = None,
        layer_name: str = "",
    ) -> "Dyn2TierExpertBank":
        if tier_mask is None:
            raise ValueError(f"Missing required Dyn tier_mask for {layer_name}")
        if w4_expert_ids is None:
            w4_expert_ids = torch.nonzero(tier_mask == 1, as_tuple=False).flatten().to(torch.int16)
        if st16_expert_ids is None:
            st16_expert_ids = torch.nonzero(tier_mask == 0, as_tuple=False).flatten().to(torch.int16)

        def _mv(t: torch.Tensor | None, dst: torch.device | str | None = device) -> torch.Tensor | None:
            if t is None or dst is None:
                return t
            return t.to(device=dst)

        eff_st16_dev = device if st16_device is None else st16_device
        bank = cls(
            num_experts=num_experts,
            out_features=out_features,
            in_features=in_features,
            tier_mask=_mv(tier_mask),  # type: ignore[arg-type]
            w4_expert_ids=_mv(w4_expert_ids),  # type: ignore[arg-type]
            st16_expert_ids=_mv(st16_expert_ids),  # type: ignore[arg-type]
            w4_qdata=_mv(w4_qdata),
            w4_block_scale=_mv(w4_block_scale),
            w4_global_scale=_mv(w4_global_scale),
            st16_tiles=_mv(st16_tiles, eff_st16_dev),
        )
        bank.validate(layer_name=layer_name)
        return bank

    @property
    def num_w4_experts(self) -> int:
        return len(self._w4_id_to_local)

    @property
    def num_st16_experts(self) -> int:
        return len(self._st16_id_to_local)

    def sync_from_module(self, module: torch.nn.Module) -> None:
        """Keep bank tensor references synchronized with module parameters/buffers after ``_apply``."""
        st16_host_only = bool(getattr(module, "_dyn_st16_host_only", False))
        w = getattr(module, "weight", None)
        if w is not None and not isinstance(w, QuantizedTensor):
            raw = w.data if isinstance(w, torch.nn.Parameter) else w
            if self.w4_qdata is not None:
                self.w4_qdata = raw
            elif self.st16_tiles is not None and not st16_host_only:
                self.st16_tiles = raw
        for attr, buf_name in (
            ("tier_mask", "_dyn_tier_mask"),
            ("w4_expert_ids", "_dyn_w4_expert_ids"),
            ("st16_expert_ids", "_dyn_st16_expert_ids"),
            ("w4_block_scale", "_dyn_w4_block_scale"),
            ("w4_global_scale", "_dyn_w4_global_scale"),
            ("st16_tiles", "_dyn_st16_tiles"),
        ):
            if attr == "st16_tiles" and st16_host_only:
                continue
            buf = getattr(module, buf_name, None)
            if buf is not None:
                setattr(self, attr, buf)
        if st16_host_only:
            store = getattr(module, "_st16_host_store", None)
            if store is not None and getattr(store, "tensor", None) is not None:
                self.st16_tiles = store.tensor

    def validate_compatible_pair(self, other: "Dyn2TierExpertBank", layer_name: str = "") -> None:
        """Verify two paired expert banks (e.g. gate_up_proj and down_proj) share identical ordered expert partitions."""
        tag = f" ({layer_name})" if layer_name else ""
        if self.num_experts != other.num_experts:
            raise ValueError(
                f"Dyn bank pair num_experts mismatch{tag}: {self.num_experts} != {other.num_experts}"
            )
        if not torch.equal(self.tier_mask.detach().cpu(), other.tier_mask.detach().cpu()):
            raise ValueError(f"Dyn bank pair tier_mask mismatch{tag}")
        if not torch.equal(self.w4_expert_ids.detach().cpu(), other.w4_expert_ids.detach().cpu()):
            raise ValueError(
                f"Dyn bank pair w4_expert_ids ordering mismatch{tag}: "
                f"{self.w4_expert_ids.tolist()[:8]} != {other.w4_expert_ids.tolist()[:8]}"
            )
        if not torch.equal(self.st16_expert_ids.detach().cpu(), other.st16_expert_ids.detach().cpu()):
            raise ValueError(
                f"Dyn bank pair st16_expert_ids ordering mismatch{tag}: "
                f"{self.st16_expert_ids.tolist()[:8]} != {other.st16_expert_ids.tolist()[:8]}"
            )

    def to(self, device: torch.device | str) -> "Dyn2TierExpertBank":
        dev = torch.device(device)
        return Dyn2TierExpertBank(
            num_experts=self.num_experts,
            out_features=self.out_features,
            in_features=self.in_features,
            tier_mask=self.tier_mask.to(dev),
            w4_expert_ids=self.w4_expert_ids.to(dev),
            st16_expert_ids=self.st16_expert_ids.to(dev),
            w4_qdata=None if self.w4_qdata is None else self.w4_qdata.to(dev),
            w4_block_scale=None if self.w4_block_scale is None else self.w4_block_scale.to(dev),
            w4_global_scale=None if self.w4_global_scale is None else self.w4_global_scale.to(dev),
            st16_tiles=None if self.st16_tiles is None else self.st16_tiles.to(dev),
            format_version=self.format_version,
            w4_layout_id=self.w4_layout_id,
        )

    def dequantize_expert(
        self,
        expert_id: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Dequantize one expert ``[N, K]`` from either W4 NVFP4 (low-first linear) or st16 tiles."""
        eid = int(expert_id)
        if eid in self._w4_id_to_local:
            assert self.w4_qdata is not None and self.w4_block_scale is not None and self.w4_global_scale is not None
            loc = self._w4_id_to_local[eid]
            dev = self.w4_qdata.device if device is None else torch.device(device)
            qd = self.w4_qdata[loc].to(dev)
            bs = self.w4_block_scale[loc].to(dev).float()
            gs = self.w4_global_scale[loc].to(dev).float()
            lut = torch.tensor(_NVFP4_E2M1_LUT, dtype=torch.float32, device=dev)
            lo = qd & 0x0F
            hi = (qd >> 4) & 0x0F
            nibs = torch.stack([lo, hi], dim=-1).reshape(self.out_features, self.in_features)
            mag = lut[(nibs & 0x07).long()]
            sgn = torch.where((nibs & 0x08) != 0, -1.0, 1.0)
            vals = (mag * sgn).reshape(self.out_features, self.in_features // 16, 16)
            out = (vals * bs.unsqueeze(-1) * gs).reshape(self.out_features, self.in_features)
            return out.to(dtype=dtype)

        if eid in self._st16_id_to_local:
            assert self.st16_tiles is not None
            loc = self._st16_id_to_local[eid]
            dev = self.st16_tiles.device if device is None else torch.device(device)
            w = dequantize_st16_tiles(self.st16_tiles[loc : loc + 1], inverse_fwht=True)[0]
            return w.to(device=dev, dtype=dtype)

        raise IndexError(f"Expert id {eid} out of range [0, {self.num_experts})")


def _fwht128_local(x: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal 128-point Fast Walsh-Hadamard Transform along the last dimension."""
    orig = x.shape
    v = x.float().reshape(-1, orig[-1] // 128, 128)
    h = 1
    while h < 128:
        v = v.reshape(-1, 128 // (2 * h), 2, h)
        a = v[..., 0, :]
        b = v[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(-1, 128)
        h *= 2
    return (v * (1.0 / (128.0 ** 0.5))).reshape(orig)


def dequantize_st16_tiles(st16_tiles: torch.Tensor, *, inverse_fwht: bool = True) -> torch.Tensor:
    """Self-contained pure-PyTorch/NumPy Irwin-Hall decoder for st16x256 super-tiles ``[E, N/16, K/256, 328] -> [E, N, K]``."""
    import numpy as np

    with np.errstate(over="ignore"):
        t = st16_tiles.detach().cpu().numpy().view(np.uint32)
        e_num, n_rt, n_k256, _ = t.shape
        n, k = n_rt * 16, n_k256 * 256
        sc_u16 = t[..., 320:328].view(np.uint16)
        scales = (sc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

        ws = np.empty((e_num, n_rt, n_k256, 32, 10), dtype=np.uint32)
        ws[..., 0:4] = t[..., 0:128].reshape(e_num, n_rt, n_k256, 32, 4)
        ws[..., 4:8] = t[..., 128:256].reshape(e_num, n_rt, n_k256, 32, 4)
        ws[..., 8:10] = t[..., 256:320].reshape(e_num, n_rt, n_k256, 32, 2)

        state = np.zeros((e_num, n_rt, n_k256, 32), dtype=np.uint32)
        decoded = np.empty((e_num, n_rt, n_k256, 32, 128), dtype=np.float32)
        c_mul = np.uint32(0x9E3779B9)
        for s in range(32):
            bit = s * 10
            wi = bit >> 5
            sh = bit & 31
            lo = ws[..., wi] >> np.uint32(sh)
            if sh <= 22:
                b10 = lo & np.uint32(0x3FF)
            else:
                b10 = (lo | (ws[..., wi + 1] << np.uint32(32 - sh))) & np.uint32(0x3FF)
            idx0 = ((state << np.uint32(5)) | (b10 & np.uint32(0x1F))) & np.uint32(0x1FFF)
            idx1 = (((idx0 & np.uint32(0xFF)) << np.uint32(5)) | (b10 >> np.uint32(5))) & np.uint32(0x1FFF)
            state = idx1 & np.uint32(0xFF)

            for sub_i, idx in ((0, idx0), (2, idx1)):
                m = idx * c_mul
                h = m ^ (m >> np.uint32(13))
                s2 = (h & np.uint32(0x0F0F0F0F)) + ((h >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
                u6 = (s2 & np.uint32(0x00FF00FF)) + ((s2 >> np.uint32(8)) & np.uint32(0x00FF00FF))
                v0 = (u6 & np.uint32(0xFFFF)).astype(np.int32) - 30
                v1 = ((u6 >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.int32) - 30
                decoded[..., s * 4 + sub_i + 0] = v0.astype(np.float32)
                decoded[..., s * 4 + sub_i + 1] = v1.astype(np.float32)

        decoded = decoded.reshape(e_num, n_rt, n_k256, 16, 2, 128) * scales[..., :, None, None]
        out = np.transpose(decoded, (0, 1, 3, 2, 4, 5)).reshape(e_num, n, k)
    res = torch.from_numpy(out).to(st16_tiles.device)
    return _fwht128_local(res.cpu()).to(st16_tiles.device) if inverse_fwht else res


def build_convrot_hadamard(
    group_size: int = 256,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build normalized Regular Hadamard matrix matching comfy_kitchen ConvRot basis."""
    dev = torch.device(device)
    key = (int(group_size), str(dev), dtype)
    cached = _CONVROT_HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    gs = int(group_size)
    if gs < 4 or (gs & (gs - 1)) != 0 or (gs.bit_length() - 1) % 2 != 0:
        raise ValueError(f"ConvRot Regular Hadamard group_size must be a power of 4, got {gs}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=dev,
    )
    h = h4
    cur = 4
    while cur < gs:
        h = torch.kron(h, h4)
        cur *= 4
    h_norm = (h / (gs ** 0.5)).contiguous()
    _CONVROT_HADAMARD_CACHE[key] = h_norm
    return h_norm


def apply_convrot_activation(x: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Rotate activations ``x`` into the ConvRot basis along the last dimension."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"Activation width {k} not divisible by convrot_groupsize={group_size}")
    h = build_convrot_hadamard(group_size, device=x.device, dtype=torch.float32)
    x_g = x.float().reshape(-1, k // group_size, group_size)
    return torch.matmul(x_g, h).reshape(orig_shape).to(dtype=x.dtype)


def _resolve_ck_nvrtc_op(op_name: str, device: torch.device | str | None = None):
    """Resolve an optional ``comfy_kitchen`` op (top-level or NVRTC backend) without raising on older wheels."""
    ck_mod = getattr(quant_ops, "ck", None)
    if ck_mod is None:
        try:
            import comfy_kitchen as ck_mod  # type: ignore
        except Exception:
            return None
    fn = getattr(ck_mod, op_name, None)
    if callable(fn):
        return fn
    reg = getattr(ck_mod, "registry", None)
    if reg is None:
        return None
    is_cuda = device is not None and torch.device(device).type == "cuda"
    backend = "nvrtc_cuda" if is_cuda else "nvrtc_cpu"
    try:
        if reg.is_available(backend):
            return reg.get_implementation(op_name, backend=backend)
    except Exception:
        return None
    return None


def resolve_comfy_kitchen_nvrtc_op(op_name: str, device: torch.device | str | None = None):
    """Public wrapper around :func:`_resolve_ck_nvrtc_op`."""
    return _resolve_ck_nvrtc_op(op_name, device)


def _quant_tok_to_i8_dense(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric INT8 activation quantization returning ``(x_i8x4 [M, K//4] int32, x_sc [M] fp32)``."""
    if x_2d.is_cuda:
        try:
            from comfy_kitchen.backends.nvrtc.splitk_dense_and_glue_kernels import (  # type: ignore
                quant_tok_to_i8_cuda,
            )

            return quant_tok_to_i8_cuda(x_2d)
        except Exception:
            pass
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m == 0 or k == 0:
        return (
            torch.empty((m, k // 4), dtype=torch.int32, device=x_2d.device),
            torch.empty((m,), dtype=torch.float32, device=x_2d.device),
        )
    xf = x_2d.float()
    am = xf.abs().amax(dim=-1)
    sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
    inv = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
    q = torch.round(torch.clamp(xf * inv.unsqueeze(-1), -127.0, 127.0)).to(torch.int8).contiguous()
    return q.view(torch.int32).reshape(m, k // 4), sc.contiguous()


def normalize_dp4a_int8_weight(
    qweight: torch.Tensor,
    scale: torch.Tensor,
    *,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    group_size: int | None = None,
    g32_scale_is_amax: bool = True,
) -> dict:
    """Normalize per-channel or Group-32 INT8 dense/lm_head weights & scales while preserving ConvRot metadata."""
    if qweight.ndim != 2 or qweight.dtype != torch.int8:
        raise ValueError(f"Expected 2D int8 qweight, got {qweight.dtype} {tuple(qweight.shape)}")
    n, k = int(qweight.shape[0]), int(qweight.shape[1])

    is_g32 = (
        k > 0
        and (k % 32) == 0
        and scale.ndim == 2
        and tuple(scale.shape) == (n, k // 32)
        and (group_size == 32 or (group_size is None and (k // 32) > 1))
    )
    if group_size == 32 and not is_g32:
        raise ValueError(
            f"Group-32 INT8 requires K % 32 == 0 and scale shape ({n}, {k // 32}), "
            f"got K={k}, scale={tuple(scale.shape)}"
        )

    if is_g32:
        if g32_scale_is_amax:
            w_amax_f16 = scale.to(dtype=torch.float16).contiguous()
        else:
            w_amax_f16 = (scale.to(dtype=torch.float32) * 127.0).clamp(max=65504.0).to(dtype=torch.float16).contiguous()
        return {
            "qweight": qweight.contiguous(),
            "scale_1d": None,
            "w_amax_f16": w_amax_f16,
            "is_group32": True,
            "group_size": 32,
            "convrot": bool(convrot),
            "convrot_groupsize": int(convrot_groupsize),
            "out_features": n,
            "in_features": k,
        }

    sc = scale.to(dtype=torch.float32)
    if sc.ndim == 2 and sc.shape == (n, 1):
        sc_1d = sc.squeeze(1).contiguous()
    elif sc.ndim == 1 and sc.shape[0] == n:
        sc_1d = sc.contiguous()
    elif sc.ndim == 0 or sc.numel() == 1:
        sc_1d = sc.reshape(1).expand(n).contiguous()
    else:
        raise ValueError(f"Incompatible INT8 scale shape {tuple(scale.shape)} for N={n}")
    return {
        "qweight": qweight.contiguous(),
        "scale_1d": sc_1d,
        "w_amax_f16": None,
        "is_group32": False,
        "group_size": None,
        "convrot": bool(convrot),
        "convrot_groupsize": int(convrot_groupsize),
        "out_features": n,
        "in_features": k,
    }


class Dp4aInt8LinearAdapter:
    """DP4A / IMMA INT8 dense & lm_head adapter supporting per-channel and Group-32 INT8 weights."""

    def __init__(
        self,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        *,
        convrot: bool = False,
        convrot_groupsize: int = 256,
        bias: torch.Tensor | None = None,
        group_size: int | None = None,
        g32_scale_is_amax: bool = True,
        exec_counters: object | None = None,
    ) -> None:
        info = normalize_dp4a_int8_weight(
            qweight,
            scale,
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
            group_size=group_size,
            g32_scale_is_amax=g32_scale_is_amax,
        )
        self.qweight: torch.Tensor = info["qweight"]
        self.scale_1d: torch.Tensor | None = info["scale_1d"]
        self.w_amax_f16: torch.Tensor | None = info["w_amax_f16"]
        self.is_group32: bool = bool(info["is_group32"])
        self.group_size: int | None = info["group_size"]
        self.convrot: bool = info["convrot"]
        self.convrot_groupsize: int = info["convrot_groupsize"]
        self.bias: torch.Tensor | None = bias
        self._exec_counters: object | None = exec_counters
        self.w8a8_g32_calls: int = 0
        self.w8a8_g32_cuda_calls: int = 0
        self.w8a8_g32_cpu_calls: int = 0
        self.w8a8_imma_prefill_calls: int = 0
        self.w8a8_dp4a_fallback_calls: int = 0
        self.pytorch_fallback_calls: int = 0

    def apply_tensor_fn(self, fn) -> None:
        """Apply a torch module ``_apply`` transform (e.g. ``.to(device)``) to adapter tensors."""
        self.qweight = fn(self.qweight)
        if self.scale_1d is not None:
            self.scale_1d = fn(self.scale_1d)
        if self.w_amax_f16 is not None:
            self.w_amax_f16 = fn(self.w_amax_f16)
        if self.bias is not None:
            self.bias = fn(self.bias)

    def sync_from_module(self, module: torch.nn.Module, fn=None) -> None:
        """Rebind adapter references to already-transformed module tensors; apply ``fn`` only to private storage."""
        w = getattr(module, "weight", None)
        if w is not None:
            if isinstance(w, QuantizedTensor):
                self.qweight = w._qdata
            else:
                self.qweight = w.data if isinstance(w, torch.nn.Parameter) else w
        elif fn is not None:
            self.qweight = fn(self.qweight)

        buf_amax = getattr(module, "_dp4a_w_amax", None)
        if buf_amax is not None:
            self.w_amax_f16 = buf_amax
        elif self.w_amax_f16 is not None and fn is not None:
            self.w_amax_f16 = fn(self.w_amax_f16)

        buf_sc = getattr(module, "_dp4a_scale_1d", None)
        if buf_sc is not None:
            self.scale_1d = buf_sc
        elif self.scale_1d is not None and fn is not None:
            self.scale_1d = fn(self.scale_1d)

        mod_bias = getattr(module, "bias", None)
        if mod_bias is not None:
            self.bias = mod_bias
        elif self.bias is not None and fn is not None:
            self.bias = fn(self.bias)

    def dequantize_weight(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        qweight: torch.Tensor | None = None,
        w_amax_f16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dequantize adapter weight to dense float (un-rotating ConvRot basis when present)."""
        src_qw = self.qweight if qweight is None else qweight
        if isinstance(src_qw, QuantizedTensor):
            src_qw = src_qw._qdata
        dev = src_qw.device if device is None else torch.device(device)
        qw = src_qw if src_qw.device == dev else src_qw.to(device=dev)
        n, k = int(qw.shape[0]), int(qw.shape[1])
        if self.is_group32:
            src_amax = self.w_amax_f16 if w_amax_f16 is None else w_amax_f16
            assert src_amax is not None
            wa = src_amax if src_amax.device == dev else src_amax.to(device=dev)
            w_f = (
                qw.float().reshape(n, k // 32, 32)
                * (wa.float() * (1.0 / 127.0)).unsqueeze(-1)
            ).reshape(n, k)
        else:
            assert self.scale_1d is not None
            sc = self.scale_1d if self.scale_1d.device == dev else self.scale_1d.to(device=dev)
            w_f = qw.float() * sc.float().unsqueeze(1)
        if self.convrot:
            gs = self.convrot_groupsize
            if k % gs != 0:
                raise ValueError(f"Weight width {k} not divisible by convrot_groupsize={gs}")
            h = build_convrot_hadamard(gs, device=dev, dtype=torch.float32)
            w_f = torch.matmul(w_f.reshape(n, k // gs, gs), h.transpose(-1, -2)).reshape(n, k)
        return w_f.to(dtype=dtype)

    @classmethod
    def from_quantized_linear(cls, module: torch.nn.Module) -> "Dp4aInt8LinearAdapter":
        existing = getattr(module, "_dp4a_adapter", None)
        if isinstance(existing, Dp4aInt8LinearAdapter):
            return existing
        w = module.weight
        if not isinstance(w, QuantizedTensor):
            raise ValueError("Dp4aInt8LinearAdapter requires a QuantizedTensor INT8 weight")
        params = w._params
        return cls(
            w._qdata,
            params.scale,
            convrot=bool(getattr(params, "convrot", False)),
            convrot_groupsize=int(getattr(params, "convrot_groupsize", 256)),
            bias=getattr(module, "bias", None),
            group_size=getattr(params, "quant_group_size", getattr(params, "group_size", None)),
        )

    @classmethod
    def from_float_weight(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        group_size: int | None = 32,
        exec_counters: object | None = None,
    ) -> "Dp4aInt8LinearAdapter":
        """Quantize a 2D float weight into a Group-32 (default) or per-channel INT8 adapter."""
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
        n, k = int(weight.shape[0]), int(weight.shape[1])
        if group_size == 32:
            if k <= 0 or (k % 32) != 0:
                raise ValueError(f"Group-32 INT8 requires K % 32 == 0, got K={k}")
            try:
                try:
                    from comfy_kitchen.backends.nvrtc.w8a8_g32_dense_kernels import (  # type: ignore
                        quantize_weights_g32_i8,
                    )
                except ImportError:
                    from comfy_kitchen.backends.nvrtc.w8a8_g32_and_sink_kernels import (  # type: ignore
                        quantize_weights_g32_i8,
                    )

                w_i8, w_amax_f16, _ = quantize_weights_g32_i8(weight)
            except Exception:
                sub_f = weight.float().reshape(n, k // 32, 32)
                amax_h = sub_f.abs().amax(dim=-1).clamp(max=65504.0).to(torch.float16)
                amax_eff = amax_h.float()
                inv = torch.where(amax_eff > 0.0, 127.0 / amax_eff.clamp_min(1e-38), torch.zeros_like(amax_eff))
                w_i8 = torch.round(sub_f * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(n, k).contiguous()
                w_amax_f16 = amax_h.contiguous()
            return cls(
                w_i8,
                w_amax_f16,
                bias=bias,
                group_size=32,
                g32_scale_is_amax=True,
                exec_counters=exec_counters,
            )
        wf = weight.float()
        amax = wf.abs().amax(dim=-1)
        sc = torch.where(amax > 0.0, amax / 127.0, torch.zeros_like(amax))
        inv = torch.where(amax > 0.0, 127.0 / amax.clamp_min(1e-38), torch.zeros_like(amax))
        w_i8 = torch.round(wf * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        return cls(w_i8, sc, bias=bias, group_size=None, exec_counters=exec_counters)

    def __call__(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward(x, **kwargs)

    @staticmethod
    def _g32_tiled_fallback_linear(
        x_2d: torch.Tensor,
        qw: torch.Tensor,
        w_amax: torch.Tensor,
        bias_f32: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Bounded-memory tiled FP32 Group-32 linear fallback (avoids giant [M,N,K/32] or [N,K] temporaries)."""
        m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
        n = int(qw.shape[0])
        if m == 0 or n == 0:
            return torch.empty((m, n), dtype=out_dtype, device=x_2d.device)
        n_tile = max(32, min(n, (8 * 1024 * 1024) // max(k, 1)))
        m_tile = max(1, min(m, 512))
        x_f = x_2d.float()
        if n_tile >= n and m_tile >= m:
            w_deq = (
                qw.float().reshape(n, k // 32, 32)
                * (w_amax.float() * (1.0 / 127.0)).unsqueeze(-1)
            ).reshape(n, k)
            return torch.nn.functional.linear(x_f, w_deq, bias_f32).to(dtype=out_dtype)

        out = torch.empty((m, n), dtype=out_dtype, device=x_2d.device)
        for n0 in range(0, n, n_tile):
            n1 = min(n, n0 + n_tile)
            nt = n1 - n0
            w_sub = (
                qw[n0:n1].float().reshape(nt, k // 32, 32)
                * (w_amax[n0:n1].float() * (1.0 / 127.0)).unsqueeze(-1)
            ).reshape(nt, k)
            b_sub = bias_f32[n0:n1] if bias_f32 is not None else None
            for m0 in range(0, m, m_tile):
                m1 = min(m, m0 + m_tile)
                out[m0:m1, n0:n1] = torch.nn.functional.linear(x_f[m0:m1], w_sub, b_sub).to(dtype=out_dtype)
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_dp4a_kernel: bool = True,
        allow_imma_prefill: bool = True,
        counters: object | None = None,
        qweight: torch.Tensor | None = None,
        w_amax_f16: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        x_i8x4: torch.Tensor | None = None,
        x_sc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_in = apply_convrot_activation(x, self.convrot_groupsize) if (self.convrot and (x_i8x4 is None or x_sc is None)) else x
        orig_shape = x_in.shape
        x_2d = x_in.reshape(-1, orig_shape[-1]).contiguous()
        m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
        src_qw = self.qweight if qweight is None else qweight
        if isinstance(src_qw, QuantizedTensor):
            src_qw = src_qw._qdata
        n = int(src_qw.shape[0])
        qw = src_qw if src_qw.device == x_2d.device else src_qw.to(device=x_2d.device)
        src_bias = self.bias if bias is None else bias
        bias_f32 = (
            src_bias.to(device=x_2d.device, dtype=torch.float32).contiguous()
            if src_bias is not None
            else None
        )
        eff_counters = counters if counters is not None else self._exec_counters

        if self.is_group32:
            src_amax = self.w_amax_f16 if w_amax_f16 is None else w_amax_f16
            assert src_amax is not None
            w_amax = src_amax if src_amax.device == x_2d.device else src_amax.to(device=x_2d.device)
            if w_amax.dtype != torch.float16 or not w_amax.is_contiguous():
                w_amax = w_amax.to(dtype=torch.float16).contiguous()
            if use_dp4a_kernel and x_2d.is_cuda and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32):
                prequant_op = (
                    _resolve_ck_nvrtc_op("w8a8_g32_dp4a_dense_prequant", x_2d.device)
                    if (x_i8x4 is not None and x_sc is not None)
                    else None
                )
                g32_op = _resolve_ck_nvrtc_op("w8a8_g32_dp4a_dense", x_2d.device) if prequant_op is None else None
                if prequant_op is not None:
                    out = prequant_op(
                        x_i8x4,
                        x_sc,
                        qw,
                        w_amax,
                        bias_f32,
                        out_dtype=x_2d.dtype,
                    )
                    self.w8a8_g32_calls += 1
                    self.w8a8_g32_cuda_calls += 1
                    if eff_counters is not None:
                        if hasattr(eff_counters, "w8a8_g32_calls"):
                            eff_counters.w8a8_g32_calls += 1
                        if hasattr(eff_counters, "w8a8_g32_cuda_calls"):
                            eff_counters.w8a8_g32_cuda_calls += 1
                    return out.reshape(*orig_shape[:-1], n).to(dtype=x.dtype)
                if g32_op is not None:
                    if x_i8x4 is not None and x_sc is not None:
                        out = g32_op(
                            x_2d,
                            qw,
                            w_amax,
                            bias_f32,
                            x_i8x4=x_i8x4,
                            x_sc=x_sc,
                            out_dtype=x_2d.dtype,
                        )
                    else:
                        qact_op = _resolve_ck_nvrtc_op("quant_act_g32_i8", x_2d.device)
                        if qact_op is not None:
                            q_x, q_sc = qact_op(x_2d)
                            out = g32_op(
                                x_2d,
                                qw,
                                w_amax,
                                bias_f32,
                                x_i8x4=q_x,
                                x_sc=q_sc,
                                out_dtype=x_2d.dtype,
                            )
                        else:
                            out = g32_op(x_2d, qw, w_amax, bias_f32, out_dtype=x_2d.dtype)
                    self.w8a8_g32_calls += 1
                    self.w8a8_g32_cuda_calls += 1
                    if eff_counters is not None:
                        if hasattr(eff_counters, "w8a8_g32_calls"):
                            eff_counters.w8a8_g32_calls += 1
                        if hasattr(eff_counters, "w8a8_g32_cuda_calls"):
                            eff_counters.w8a8_g32_cuda_calls += 1
                    return out.reshape(*orig_shape[:-1], n).to(dtype=x.dtype)

            out = self._g32_tiled_fallback_linear(x_2d, qw, w_amax, bias_f32, x.dtype)
            self.pytorch_fallback_calls += 1
            if eff_counters is not None and hasattr(eff_counters, "w8a8_g32_pytorch_fallback_calls"):
                eff_counters.w8a8_g32_pytorch_fallback_calls += 1
            return out.reshape(*orig_shape[:-1], n)

        assert self.scale_1d is not None
        sc = self.scale_1d if self.scale_1d.device == x_2d.device else self.scale_1d.to(device=x_2d.device)

        if (
            use_dp4a_kernel
            and x_2d.is_cuda
            and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and k > 0
            and (k % 4) == 0
        ):
            imma_op = _resolve_ck_nvrtc_op("w8a8_imma_dense", x_2d.device)
            if imma_op is not None:
                cc_major = int(torch.cuda.get_device_properties(x_2d.device).major)
                use_imma = (
                    bool(allow_imma_prefill)
                    and cc_major >= 8
                    and m >= 32
                    and (k % 32) == 0
                    and k <= 131_072
                )
                x_i8x4_pc, x_sc_pc = _quant_tok_to_i8_dense(x_2d)
                out = imma_op(
                    x_i8x4_pc,
                    x_sc_pc,
                    qw,
                    sc,
                    bias=bias_f32,
                    out_dtype=x_2d.dtype,
                    variant="auto" if use_imma else "dp4a",
                )
                if use_imma:
                    self.w8a8_imma_prefill_calls += 1
                    if eff_counters is not None and hasattr(eff_counters, "w8a8_imma_prefill_calls"):
                        eff_counters.w8a8_imma_prefill_calls += 1
                else:
                    self.w8a8_dp4a_fallback_calls += 1
                return out.reshape(*orig_shape[:-1], n).to(dtype=x.dtype)

        ck_mod = getattr(quant_ops, "ck", None)
        if use_dp4a_kernel and x_2d.is_cuda and ck_mod is not None and hasattr(ck_mod, "dp4a_dense_gemm"):
            out = ck_mod.dp4a_dense_gemm(x_2d, qw, sc)
            if src_bias is not None:
                out = out + src_bias.to(device=out.device, dtype=out.dtype)
            self.w8a8_dp4a_fallback_calls += 1
            return out.reshape(*orig_shape[:-1], n).to(dtype=x.dtype)

        out = torch.nn.functional.linear(x_2d.float(), qw.float() * sc.unsqueeze(1), bias_f32).to(dtype=x.dtype)
        self.pytorch_fallback_calls += 1
        return out.reshape(*orig_shape[:-1], n)


def g32_linear_group_forward(
    x: torch.Tensor,
    modules: tuple[torch.nn.Module, ...],
    *,
    counters: object | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Shared-activation Group-32 projection for sibling Linear layers reading the same input ``x``."""
    if (
        len(modules) < 2
        or not x.is_cuda
        or x.requires_grad
        or isinstance(x, QuantizedTensor)
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    adapters: list[Dp4aInt8LinearAdapter] = []
    convrot_sig = None
    for mod in modules:
        adp = getattr(mod, "_dp4a_adapter", None)
        if (
            adp is None
            or not adp.is_group32
            or getattr(mod, "pre_quant_scale", None) is not None
            or len(getattr(mod, "weight_function", ())) > 0
            or len(getattr(mod, "bias_function", ())) > 0
        ):
            return None
        sig = (bool(adp.convrot), int(adp.convrot_groupsize))
        if convrot_sig is None:
            convrot_sig = sig
        elif sig != convrot_sig:
            return None
        adapters.append(adp)

    qact_op = _resolve_ck_nvrtc_op("quant_act_g32_i8", x.device)
    if qact_op is None:
        return None
    prequant_op = _resolve_ck_nvrtc_op("w8a8_g32_dp4a_dense_prequant", x.device)
    g32_op = _resolve_ck_nvrtc_op("w8a8_g32_dp4a_dense", x.device) if prequant_op is None else None
    if prequant_op is None and g32_op is None:
        return None

    x_rot = apply_convrot_activation(x, convrot_sig[1]) if (convrot_sig and convrot_sig[0]) else x
    x_2d = x_rot.reshape(-1, x_rot.shape[-1]).contiguous()
    x_i8x4, x_sc = qact_op(x_2d)

    eff_counters = counters if counters is not None else adapters[0]._exec_counters
    if eff_counters is not None and hasattr(eff_counters, "g32_shared_act_quant_saves"):
        eff_counters.g32_shared_act_quant_saves += len(modules) - 1

    # Single-launch small-M (1..5) multi-projection fast path (2 or 3 sibling projections sharing one x_i8x4).
    if 1 <= int(x_2d.shape[0]) <= 5 and len(modules) in (2, 3):
        multi_op = _resolve_ck_nvrtc_op("w8a8_g32_dp4a_dense_prequant_multi", x.device)
        if multi_op is not None:
            lead_shape = tuple(x.shape[:-1])
            with contextlib.ExitStack() as stack:
                w_list: list[torch.Tensor] = []
                ws_list: list[torch.Tensor] = []
                b_list: list[torch.Tensor | None] = []
                ok = True
                for mod, adp in zip(modules, adapters):
                    run_every_op()
                    w_amax = getattr(mod, "_dp4a_w_amax", None)
                    if w_amax is None:
                        w_amax = getattr(adp, "w_amax_f16", None)
                    if getattr(mod, "comfy_cast_weights", False) and mod.weight is not None:
                        qw, bias = stack.enter_context(
                            CastBiasWeightContext(
                                mod,
                                input=None,
                                dtype=mod.weight.dtype,
                                device=x.device,
                                bias_dtype=x.dtype,
                                offloadable=True,
                            )
                        )
                        if isinstance(qw, QuantizedTensor):
                            qw = qw._qdata
                    else:
                        qw = mod.weight._qdata if isinstance(mod.weight, QuantizedTensor) else mod.weight
                        bias = mod.bias
                    if qw is None or w_amax is None or not qw.is_cuda:
                        ok = False
                        break
                    ws_dev = w_amax if w_amax.device == x.device else w_amax.to(device=x.device)
                    b_f32 = None
                    if bias is not None:
                        b_f32 = bias if (bias.device == x.device and bias.dtype == torch.float32) else bias.to(device=x.device, dtype=torch.float32)
                    w_list.append(qw)
                    ws_list.append(ws_dev)
                    b_list.append(b_f32)
                if ok:
                    raw_outs = multi_op(
                        x_i8x4,
                        x_sc,
                        tuple(w_list),
                        tuple(ws_list),
                        tuple(b_list),
                        out_dtype=x.dtype,
                    )
                    if eff_counters is not None:
                        if hasattr(eff_counters, "w8a8_g32_calls"):
                            eff_counters.w8a8_g32_calls += len(modules)
                        if hasattr(eff_counters, "w8a8_g32_cuda_calls"):
                            eff_counters.w8a8_g32_cuda_calls += len(modules)
                    return tuple(y.reshape(*lead_shape, int(y.shape[-1])) for y in raw_outs)

    outputs: list[torch.Tensor] = []
    for mod, adp in zip(modules, adapters):
        run_every_op()
        w_amax = getattr(mod, "_dp4a_w_amax", None)
        if getattr(mod, "comfy_cast_weights", False) and mod.weight is not None:
            with CastBiasWeightContext(
                mod,
                input=None,
                dtype=mod.weight.dtype,
                device=x.device,
                bias_dtype=x.dtype,
                offloadable=True,
            ) as (qw, bias):
                if isinstance(qw, QuantizedTensor):
                    qw = qw._qdata
                outputs.append(
                    adp.forward(
                        x_rot,
                        counters=counters,
                        qweight=qw,
                        w_amax_f16=w_amax,
                        bias=bias,
                        x_i8x4=x_i8x4,
                        x_sc=x_sc,
                    )
                )
        else:
            qw = mod.weight._qdata if isinstance(mod.weight, QuantizedTensor) else mod.weight
            outputs.append(
                adp.forward(
                    x_rot,
                    counters=counters,
                    qweight=qw,
                    w_amax_f16=w_amax,
                    bias=mod.bias,
                    x_i8x4=x_i8x4,
                    x_sc=x_sc,
                )
            )
    return tuple(outputs)


def is_g32_prequant_eligible(mod: torch.nn.Module, device: torch.device) -> bool:
    """Return True if ``mod`` can consume pre-quantized G32 INT8 activations via ``w8a8_g32_dp4a_dense_prequant``."""
    adp = getattr(mod, "_dp4a_adapter", None)
    if (
        adp is None
        or not adp.is_group32
        or adp.convrot
        or getattr(mod, "pre_quant_scale", None) is not None
        or len(getattr(mod, "weight_function", ())) > 0
        or len(getattr(mod, "bias_function", ())) > 0
    ):
        return False
    return resolve_comfy_kitchen_nvrtc_op("w8a8_g32_dp4a_dense_prequant", device) is not None


def g32_linear_prequant_forward(
    mod: torch.nn.Module,
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    lead_shape: tuple[int, ...],
    out_dtype: torch.dtype,
    *,
    counters: object | None = None,
) -> torch.Tensor | None:
    """Execute a Group-32 INT8 linear layer directly on pre-quantized ``(x_i8x4, x_sc)`` activations."""
    if not x_i8x4.is_cuda or out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    adp = getattr(mod, "_dp4a_adapter", None)
    if (
        adp is None
        or not adp.is_group32
        or adp.convrot
        or getattr(mod, "pre_quant_scale", None) is not None
        or len(getattr(mod, "weight_function", ())) > 0
        or len(getattr(mod, "bias_function", ())) > 0
    ):
        return None
    prequant_op = resolve_comfy_kitchen_nvrtc_op("w8a8_g32_dp4a_dense_prequant", x_i8x4.device)
    if prequant_op is None:
        return None

    run_every_op()
    dev = x_i8x4.device
    w_amax = getattr(mod, "_dp4a_w_amax", None)
    if w_amax is None:
        w_amax = adp.w_amax_f16
    if w_amax is None:
        return None
    w_amax_dev = w_amax if w_amax.device == dev else w_amax.to(device=dev)
    if w_amax_dev.dtype != torch.float16 or not w_amax_dev.is_contiguous():
        w_amax_dev = w_amax_dev.to(dtype=torch.float16).contiguous()

    def _run(qw_raw: torch.Tensor, bias_raw: torch.Tensor | None) -> torch.Tensor:
        if isinstance(qw_raw, QuantizedTensor):
            qw_raw = qw_raw._qdata
        qw_dev = qw_raw if qw_raw.device == dev else qw_raw.to(device=dev)
        bias_f32 = (
            bias_raw.to(device=dev, dtype=torch.float32).contiguous()
            if bias_raw is not None
            else None
        )
        out = prequant_op(x_i8x4, x_sc, qw_dev, w_amax_dev, bias_f32, out_dtype=out_dtype)
        adp.w8a8_g32_calls += 1
        adp.w8a8_g32_cuda_calls += 1
        eff_counters = counters if counters is not None else adp._exec_counters
        if eff_counters is not None:
            if hasattr(eff_counters, "w8a8_g32_calls"):
                eff_counters.w8a8_g32_calls += 1
            if hasattr(eff_counters, "w8a8_g32_cuda_calls"):
                eff_counters.w8a8_g32_cuda_calls += 1
        return out.reshape(*lead_shape, int(qw_dev.shape[0])).to(dtype=out_dtype)

    if getattr(mod, "comfy_cast_weights", False) and mod.weight is not None:
        with CastBiasWeightContext(
            mod,
            input=None,
            dtype=mod.weight.dtype,
            device=dev,
            bias_dtype=out_dtype,
            offloadable=True,
        ) as (qw, bias):
            return _run(qw, bias)
    return _run(mod.weight, getattr(mod, "bias", None))


class W8A8G32LinearAdapter(Dp4aInt8LinearAdapter):
    """Explicit Group-32 INT8 (W8A8-G32) linear adapter."""

    def __init__(
        self,
        qweight: torch.Tensor,
        w_amax_f16: torch.Tensor,
        *,
        convrot: bool = False,
        convrot_groupsize: int = 256,
        bias: torch.Tensor | None = None,
        scale_is_amax: bool = True,
        group_size: int | None = 32,
        g32_scale_is_amax: bool | None = None,
        exec_counters: object | None = None,
    ) -> None:
        if group_size not in (None, 32):
            raise ValueError(f"W8A8G32LinearAdapter requires group_size=32, got {group_size}")
        eff_scale_is_amax = scale_is_amax if g32_scale_is_amax is None else bool(g32_scale_is_amax)
        super().__init__(
            qweight,
            w_amax_f16,
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
            bias=bias,
            group_size=32,
            g32_scale_is_amax=eff_scale_is_amax,
            exec_counters=exec_counters,
        )
