"""RadixArk Qwen4 DFlash2 parallel draft model."""

import os
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.utils
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from .llama import MLP, apply_rope, precompute_freqs_cis


@dataclass(frozen=True)
class DFlash2Config:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    sliding_window: int = 2048
    mlp_activation: str = "silu"
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    mask_token_id: int = 248077
    target_layer_ids: tuple[int, ...] = (19, 23, 27, 31, 35)


class _BlockConv(nn.Module):
    """Both convolutions use coefficients predicted from the same normalized input."""

    def __init__(self, config, ops, **kwargs):
        super().__init__()
        h = config.hidden_size
        self.group_size = config.conv_group_size
        self.register_buffer("base_kernel", torch.empty(2, 2, h, **kwargs))
        self.kernel_projection = ops.Linear(h, 4 * (h // self.group_size), bias=False, **kwargs)

    def forward(self, x, op):
        coeff = self.kernel_projection(x).unflatten(-1, (2, 2, -1))
        base = comfy.ops.cast_to_input(self.base_kernel, x, copy=False)
        kernels = base.float() + coeff.float().repeat_interleave(self.group_size, dim=-1)

        def convolve(rows, side):
            current, previous = kernels[:, :, side].unbind(2)
            shifted = F.pad(rows[:, :-1], (0, 0, 1, 0))
            return torch.addcmul(current * rows, previous, shifted).to(rows.dtype)

        return convolve(op(convolve(x, 0)), 1)


class _Attention(nn.Module):
    def __init__(self, config, ops, **kwargs):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        h = config.hidden_size
        self.heads = config.num_attention_heads
        self.dim = config.head_dim
        kv = config.num_key_value_heads * self.dim
        self.q_proj = ops.Linear(h, self.heads * self.dim, bias=False, **kwargs)
        self.k_proj = ops.Linear(h, kv, bias=False, **kwargs)
        self.v_proj = ops.Linear(h, kv, bias=False, **kwargs)
        self.o_proj = ops.Linear(self.heads * self.dim, h, bias=False, **kwargs)
        self.q_norm = ops.RMSNorm(self.dim, eps=config.rms_norm_eps, **kwargs)
        self.k_norm = ops.RMSNorm(self.dim, eps=config.rms_norm_eps, **kwargs)

    def kv(self, x):
        k = self.k_norm(self.k_proj(x).unflatten(-1, (-1, self.dim)))
        v = self.v_proj(x).unflatten(-1, (-1, self.dim))
        return k.transpose(1, 2), v.transpose(1, 2)

    def forward(self, x, context, freqs, mask, attention):
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.heads, self.dim)))
        k, v = self.kv(x)
        q, k = apply_rope(q.transpose(1, 2), k, freqs)
        k = torch.cat((context[0], k), dim=2)
        v = torch.cat((context[1], v), dim=2)
        q, k, v = map(AttentionTensorContainer, (q, k, v))
        out = attention(q, k, v, self.heads, mask=mask, skip_reshape=True, enable_gqa=True,
                        preferred_attention=self.comfy_attention)
        return self.o_proj(out)


class _DraftLayer(nn.Module):
    def __init__(self, config, ops, **kwargs):
        super().__init__()
        self.input_layernorm = ops.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, **kwargs)
        self.attention_conv = _BlockConv(config, ops, **kwargs)
        self.self_attn = _Attention(config, ops, **kwargs)
        self.post_attention_layernorm = ops.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, **kwargs)
        self.mlp_conv = _BlockConv(config, ops, **kwargs)
        self.mlp = MLP(config, ops=ops, **kwargs)

    def forward(self, x, context, freqs, mask, attention):
        def attend(rows):
            return self.self_attn(rows, context, freqs, mask, attention)

        x = x + self.attention_conv(self.input_layernorm(x), attend)
        return x + self.mlp_conv(self.post_attention_layernorm(x), self.mlp)


def _lookup(table, ids, dtype):
    if (hasattr(table, "_v") and table.weight_lowvram_function is None
            and not table.weight_function and comfy.ops.vbar_above_watermark(table)):
        return table.host_rows(ids, out_dtype=dtype)
    return table(ids, out_dtype=dtype).to(dtype)


class _CandidateSelector(nn.Module):
    def __init__(self, config, ops, **kwargs):
        super().__init__()
        self.top_k = config.selector_top_k
        self.hidden_projection = ops.Linear(config.hidden_size, config.selector_rank, bias=False, **kwargs)
        self.predecessor_codebook = ops.Embedding(config.vocab_size, config.selector_rank, **kwargs)
        self.successor_codebook = ops.Embedding(config.vocab_size, config.selector_rank, **kwargs)

    def forward(self, hidden, logits, anchor):
        scores, ids = logits.topk(self.top_k, dim=-1)
        projected = self.hidden_projection(hidden).float()
        successors = _lookup(self.successor_codebook, ids, torch.float32)
        # Gather each table just once, including every possible predecessor.
        pred_ids = torch.cat((anchor, ids[:, :-1].flatten(1)), dim=1)
        predecessors = _lookup(self.predecessor_codebook, pred_ids, torch.float32)
        prev = predecessors[:, :1]
        tokens = []
        for i in range(ids.shape[1]):
            pair = (successors[:, i] * (prev * projected[:, i:i + 1])).sum(-1)
            best = (scores[:, i] + pair).argmax(dim=-1, keepdim=True)
            tokens.append(ids[:, i].gather(1, best))
            if i + 1 < ids.shape[1]:
                index = 1 + i * self.top_k + best
                prev = predecessors.gather(1, index.unsqueeze(-1).expand_as(prev))
        return torch.cat(tokens, dim=1)


class Qwen4DFlash2Drafter(nn.Module):
    def __init__(self, config=DFlash2Config(), *, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.config = config
        kwargs = dict(device=device, dtype=dtype)
        h = config.hidden_size
        self.fc = ops.Linear(len(config.target_layer_ids) * h, h, bias=False, **kwargs)
        self.hidden_norm = ops.RMSNorm(h, eps=config.rms_norm_eps, **kwargs)
        self.layers = nn.ModuleList(_DraftLayer(config, ops, **kwargs) for _ in range(config.num_hidden_layers))
        self.norm = ops.RMSNorm(h, eps=config.rms_norm_eps, **kwargs)
        self.candidate_selector = _CandidateSelector(config, ops, **kwargs)

    def graph_safe(self, device):
        for module in self.modules():
            if (hasattr(module, "_v") or getattr(module, "weight_lowvram_function", None) is not None
                    or getattr(module, "weight_function", ()) or getattr(module, "bias_function", ())):
                return False
        return all(p.device == device for p in self.parameters()) and all(b.device == device for b in self.buffers())

    def new_cache(self, device, dtype):
        c = self.config
        return torch.zeros(len(self.layers), 2, 1, c.num_key_value_heads, c.sliding_window, c.head_dim,
                           device=device, dtype=dtype)

    def tap_buffers(self, length, device, dtype):
        shape = (1, min(length, self.config.sliding_window), self.config.hidden_size)
        return {i: torch.empty(shape, device=device, dtype=dtype) for i in self.config.target_layer_ids}

    def _freqs(self, positions):
        return precompute_freqs_cis(self.config.head_dim, positions.unsqueeze(0), self.config.rope_theta,
                                    device=positions.device)

    def append_context(self, cache, taps, start, keep=None):
        """Only committed target rows enter the ring. Captured verification has a device-side prefix length."""
        x = self.hidden_norm(self.fc(torch.cat([taps[i] for i in self.config.target_layer_ids], dim=-1)))
        offsets = torch.arange(x.shape[1], device=x.device)
        positions = offsets + start
        slots = positions.remainder(self.config.sliding_window)
        freqs = self._freqs(positions)
        for layer, dest in zip(self.layers, cache.unbind()):
            k, v = layer.self_attn.kv(x)
            k, _ = apply_rope(k, k, freqs)
            rows = torch.stack((k, v))
            if keep is not None:
                rows = torch.where((offsets < keep).view(1, 1, 1, -1, 1), rows, dest.index_select(3, slots))
            dest.index_copy_(3, slots, rows)

    def forward(self, embeddings, cache, start):
        """Decode the anchor and all mask positions in one causal pass."""
        x = embeddings
        window = self.config.sliding_window
        positions = torch.arange(x.shape[1], device=x.device) + start
        freqs = self._freqs(positions)
        slots = torch.arange(window, device=x.device)
        context_pos = start - 1 - (start - 1 - slots).remainder(window)
        keys = torch.cat((context_pos, positions))
        distance = positions[:, None] - keys
        valid = (keys >= 0) & (distance >= 0) & (distance < window)
        mask = x.new_zeros(valid.shape).masked_fill_(~valid, float("-inf"))
        attention = optimized_attention_for_device(x.device, mask=True, small_input=True)
        # Tail capture already pins the entire drafter, including the selector.
        # A second prefetch queue would unpin its layers during capture.
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            for layer, context in zip(self.layers, cache.unbind()):
                x = layer(x, context, freqs, mask, attention)
            return self.norm(x)
        queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), x.device,
                                                        {"prefetch_dynamic_vbars": hasattr(self.layers[0], "_v_block")})
        for layer, context in zip(self.layers, cache.unbind()):
            def core():
                nonlocal x
                x = layer(x, context, freqs, mask, attention)

            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, layer, x.dtype, core=core, malloc_scope="block")
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope="block")
        return self.norm(x)

    def draft(self, anchor, width, cache, start, target):
        masks = anchor.new_full((1, width - 1), self.config.mask_token_id)
        ids = torch.cat((anchor, masks), dim=1)
        embeddings = _lookup(target.embed_tokens, ids, cache.dtype)
        hidden = self(embeddings, cache, start)[:, 1:]
        return self.candidate_selector(hidden, target.lm_head(hidden), anchor)

    def verify_tail(self, cache, target, output, ids, predictions, taps, start, *, stop_tokens=(), accepted_out=None):
        """Capture accepted context update and the next proposal in the target verify graph."""
        matches = ids[0, 1:] == predictions[:-1]
        for token in stop_tokens:
            matches &= predictions[:-1] != token
        accepted = matches.long().cumprod(0).sum().reshape(1)
        if accepted_out is not None:
            accepted_out.copy_(accepted + 1)
        anchor = predictions.index_select(0, accepted).view(1, 1)
        self.append_context(cache, taps, start, keep=accepted + 1)
        output.copy_(self.draft(anchor, output.shape[1] + 1, cache, start + accepted + 1, target))


def _quantize_draft(state, device):
    for key in list(state):
        weight = state[key]
        if not key.endswith(".weight") or weight.ndim != 2 or weight.shape[1] % 32:
            continue
        prefix = key[:-6]
        if not weight.is_floating_point() or prefix + "weight_scale" in state or prefix + "comfy_quant" in state:
            continue
        # Selector tables only need per-row scales for indexed lookup.
        embedding = prefix.endswith("_codebook.")
        adapter = comfy.ops.Dp4aInt8LinearAdapter.from_float_weight(
            weight.to(device), group_size=None if embedding else 32,
        )
        scale = adapter.scale_1d[:, None] if embedding else adapter.w_amax_f16
        state[key] = adapter.qweight.cpu()
        state[prefix + "weight_scale"] = scale.cpu()
        metadata = b'{"format":"int8_tensorwise"}' if embedding else b'{"format":"w8a8_g32"}'
        state[prefix + "comfy_quant"] = torch.tensor(list(metadata), dtype=torch.uint8)


def load_dflash2_weights(path, *, config=DFlash2Config(), dtype=torch.bfloat16, dflash2_quant: str = "auto"):
    """Load upstream or ComfyUI mixed-precision safetensors on the offload device."""
    path = os.fspath(path)
    if not path.lower().endswith((".safetensors", ".sft")):
        raise ValueError("DFlash2 requires a safetensors file")
    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    state, _ = comfy.utils.convert_old_quants(state, metadata=metadata)
    for name in ("predecessor_codebook", "successor_codebook"):
        key = "candidate_selector." + name
        if key in state:
            state[key + ".weight"] = state.pop(key)
    if dflash2_quant not in ("auto", "bf16", "w8a8_g32"):
        raise ValueError("dflash2_quant must be auto, bf16 or w8a8_g32")
    device = comfy.model_management.get_torch_device()
    if dflash2_quant == "w8a8_g32" or (
        dflash2_quant == "auto" and device.type == "cuda"
        and comfy.ops.resolve_comfy_kitchen_nvrtc_op("w8a8_g32_dp4a_dense", device) is not None
    ):
        _quantize_draft(state, device)
    quant = comfy.utils.detect_layer_quantization(state, "")
    ops = comfy.ops.manual_cast
    if quant or any(k.endswith(".weight_scale") for k in state):
        ops = comfy.ops.mixed_precision_ops(quant or {}, compute_dtype=dtype, full_precision_mm=True)
    model = Qwen4DFlash2Drafter(config, device="cpu", dtype=dtype, ops=ops)
    for name, module in model.named_modules():
        if isinstance(module, ops.Linear) and name + ".weight" not in state:
            raise ValueError(f"Missing DFlash2 weight {name}.weight")
    model.load_state_dict(state, strict=True, assign=True)
    return model
