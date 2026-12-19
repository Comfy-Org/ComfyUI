"""Muse Glimmer text LM; checkpoint names follow the text-only HF model."""
import json
import logging
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from comfy import sd1_clip
import comfy.memory_management
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
from comfy.rmsnorm import rms_norm
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from comfy.text_encoders.llama import BaseLlama, BaseGenerate, FixedKV
from comfy.text_encoders.gemma4 import RingKV

_NVTX = os.environ.get("COMFY_MUSE_NVTX") == "1"


def _cuda_graph_enabled():
    return os.environ.get("COMFY_MUSE_CUDA_GRAPH") == "1"


def _annotate(name):
    def decorate(fn):
        if not _NVTX:
            return fn
        def wrapped(*args, **kwargs):
            with torch.cuda.nvtx.range(name):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


@dataclass
class MuseGlimmerConfig:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    vocab_size: int = 202048
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    rope_theta: float = 500000.0
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    max_position_embeddings: int = 1048576
    stop_tokens: list = field(default_factory=lambda: [200001, 200008])


@dataclass
class MuseGlimmer30BConfig(MuseGlimmerConfig):
    pass


class MuseNorm(torch.nn.Module):
    def __init__(self, size, eps, centered=False, device=None, dtype=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(size, device=device, dtype=dtype))
        self.eps = eps
        self.centered = centered
        self._w_cache = None

    def _apply(self, fn):
        self._w_cache = None
        return super()._apply(fn)

    def _load_from_state_dict(self, *args, **kwargs):
        self._w_cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def _effective_weight(self, x):
        w = self.weight
        if not self.centered:
            if w.device == x.device and w.dtype == x.dtype:
                return w
            return comfy.model_management.cast_to(w, dtype=x.dtype, device=x.device)
        # Centered RMSNorm (1 + w) keeps FP32 scale to preserve BF16 precision near 1.0 (HF PR #29402).
        can_cache = not w.is_inference()
        if can_cache:
            cache = self._w_cache
            if (cache is not None
                    and cache[0] is w
                    and cache[1] == w.data_ptr()
                    and cache[2] == w._version
                    and cache[3].device == x.device):
                return cache[3]
        w_eff = comfy.model_management.cast_to(w, dtype=torch.float32, device=x.device) + 1.0
        if can_cache and (x.device.type != "cuda" or not torch.cuda.is_current_stream_capturing()):
            self._w_cache = (w, w.data_ptr(), w._version, w_eff)
        return w_eff

    def forward(self, x):
        w_eff = self._effective_weight(x)
        if not self.centered or x.dtype == torch.float32:
            return rms_norm(x, w_eff, self.eps)
        return rms_norm(x.float(), w_eff, self.eps).to(x.dtype)


def _normed_embedding(ops, config, device, dtype):
    class NormedEmbedding(ops.Embedding):
        @_annotate("embed")
        def forward(self, input_ids, out_dtype=None):
            x = super().forward(input_ids, out_dtype=out_dtype)
            return rms_norm(x, eps=config.rms_norm_eps)

        @_annotate("embed")
        def host_rows(self, input_ids, out_dtype=None):
            x = super().host_rows(input_ids, out_dtype=out_dtype)
            return rms_norm(x, eps=config.rms_norm_eps)
    return NormedEmbedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)


class MuseGlimmerAttention(torch.nn.Module):
    def __init__(self, config, index, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.sliding_window = config.sliding_window if index % 4 != 3 else None
        self.comfy_attention = ComfyAttention()
        inner = config.num_attention_heads * config.head_dim
        kv = config.num_key_value_heads * config.head_dim
        for name, n, k in (("q_proj", inner, config.hidden_size), ("k_proj", kv, config.hidden_size),
                           ("v_proj", kv, config.hidden_size), ("gate_proj", inner, config.hidden_size),
                           ("o_proj", config.hidden_size, inner)):
            setattr(self, name, operations.Linear(k, n, bias=False, device=device, dtype=dtype))

    @_annotate("qkv_gate_proj")
    def project(self, x):
        c = self.config
        shape = (*x.shape[:2], -1, c.head_dim)
        return (self.q_proj(x).view(shape).transpose(1, 2),
                self.k_proj(x).view(shape).transpose(1, 2),
                self.v_proj(x).view(shape).transpose(1, 2), self.gate_proj(x))

    @_annotate("qk_norm_rope")
    def normalize(self, q, k, freqs):
        q = rms_norm(q, eps=self.config.rms_norm_eps) * self.config.qk_scale_factor
        k = rms_norm(k, eps=self.config.rms_norm_eps)
        if self.sliding_window is not None:
            cos, sin = freqs
            def rotate(x):
                a, b = x.chunk(2, dim=-1)
                return x * cos + torch.cat((-b, a), dim=-1) * sin
            q, k = rotate(q), rotate(k)
        return q, k

    @_annotate("sdpa")
    def attend(self, q, k, v, mask):
        attention = optimized_attention_for_device(q.device, mask=mask is not None, small_input=True)
        q, k, v = map(AttentionTensorContainer, (q, k, v))
        return attention(
            q, k, v, self.config.num_attention_heads, mask=mask, skip_reshape=True,
            scale=self.config.head_dim ** -0.5, enable_gqa=True, preferred_attention=self.comfy_attention)

    @_annotate("sdpa")
    def attend_static(self, q, cache, decode_bias):
        c = self.config
        batch_size = q.shape[0]
        groups = c.num_attention_heads // c.num_key_value_heads
        q_g = q.reshape(batch_size, c.num_key_value_heads, groups, c.head_dim)
        scale = c.head_dim ** -0.5
        if comfy.model_management.pytorch_attention_enabled():
            out = torch.nn.functional.scaled_dot_product_attention(
                q_g, cache.key, cache.value, attn_mask=decode_bias, dropout_p=0.0, is_causal=False, scale=scale)
            return out.reshape(batch_size, 1, c.num_attention_heads * c.head_dim)
        scores = torch.matmul(q_g, cache.key.transpose(-1, -2)) * scale + decode_bias
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, cache.value).reshape(batch_size, 1, c.num_attention_heads * c.head_dim)

    @_annotate("attn_gate_o_proj")
    def output(self, x, gate):
        return self.o_proj(x * gate.sigmoid())

    def forward_decode_static(self, x, freqs, cache, write_slot, decode_bias):
        q, k, v, gate = self.project(x)
        q, k = self.normalize(q, k, freqs)
        cache.key.index_copy_(2, write_slot, k)
        cache.value.index_copy_(2, write_slot, v)
        return self.output(self.attend_static(q, cache, decode_bias), gate)

    def forward(self, x, freqs, attention_mask=None, cache=None):
        q, k, v, gate = self.project(x)
        q, k = self.normalize(q, k, freqs)
        length = x.shape[1]
        past = cache.index if cache is not None else 0
        # Prefill/chunked prefill uses chronological keys. Decode can attend ring slots
        # directly: after eviction all slots are valid and their order is immaterial.
        if cache is not None:
            capacity = cache.key.shape[2]
            if length == 1:
                cache.key.index_copy_(2, cache.position, k)
                cache.value.index_copy_(2, cache.position, v)
                valid = min(past + 1, capacity)
                k, v = cache.key[:, :, :valid], cache.value[:, :, :valid]
                key_positions = torch.arange(valid, device=x.device)
                if isinstance(cache, RingKV) and past + 1 >= capacity:
                    key_positions = past - ((past - key_positions) % capacity)
            else:
                valid = min(past, capacity)
                old_positions = torch.arange(past - valid, past, device=x.device)
                slots = old_positions % capacity if isinstance(cache, RingKV) else old_positions
                old_k = cache.key.index_select(2, slots)
                old_v = cache.value.index_select(2, slots)
                current_k, current_v = k, v
                k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
                key_positions = torch.arange(past - valid, past + length, device=x.device)
                keep = min(length, capacity)
                slots = torch.arange(past + length - keep, past + length, device=x.device)
                if isinstance(cache, RingKV):
                    slots = slots % capacity
                cache.key.index_copy_(2, slots, current_k[:, :, -keep:])
                cache.value.index_copy_(2, slots, current_v[:, :, -keep:])
        else:
            key_positions = torch.arange(length, device=x.device)

        mask = None
        if length > 1 or attention_mask is not None:
            query_positions = torch.arange(past, past + length, device=x.device)
            allowed = key_positions[None, :] <= query_positions[:, None]
            if self.sliding_window is not None:
                allowed &= key_positions[None, :] > query_positions[:, None] - self.sliding_window
            mask = torch.zeros(allowed.shape, device=x.device, dtype=x.dtype).masked_fill_(~allowed, torch.finfo(x.dtype).min)
            if attention_mask is not None:
                padding = attention_mask.index_select(-1, key_positions).to(torch.bool)
                mask = mask[None, None].masked_fill(~padding[:, None, None, :], torch.finfo(x.dtype).min)
        return self.output(self.attend(q, k, v, mask), gate)


class MuseMLP(torch.nn.Module):
    def __init__(self, config, device, dtype, operations):
        super().__init__()
        self.gate_proj = operations.Linear(config.hidden_size, config.intermediate_size, bias=False, device=device, dtype=dtype)
        self.up_proj = operations.Linear(config.hidden_size, config.intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = operations.Linear(config.intermediate_size, config.hidden_size, bias=False, device=device, dtype=dtype)

    @_annotate("mlp_gate_up_swiglu")
    def activate(self, x):
        return torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)

    @_annotate("mlp_down")
    def down(self, x):
        return self.down_proj(x)

    def forward(self, x):
        return self.down(self.activate(x))


class MuseGlimmerLayer(torch.nn.Module):
    def __init__(self, config, index, device=None, dtype=None, operations=None):
        super().__init__()
        self.self_attn = MuseGlimmerAttention(config, index, device, dtype, operations)
        self.mlp = MuseMLP(config, device, dtype, operations)
        for name, eps in (("input_layernorm", config.rms_norm_eps), ("post_attention_layernorm", config.post_norm_eps),
                          ("pre_feedforward_layernorm", config.rms_norm_eps), ("post_feedforward_layernorm", config.post_norm_eps)):
            setattr(self, name, MuseNorm(config.hidden_size, eps, centered=True, device=device, dtype=dtype))

    @_annotate("layer_attn_norm")
    def attention_norm(self, x):
        return self.input_layernorm(x)

    @_annotate("mlp_norm")
    def mlp_norm(self, x):
        return self.pre_feedforward_layernorm(x)

    def forward(self, x, freqs, attention_mask=None, cache=None):
        x = x + self.post_attention_layernorm(self.self_attn(self.attention_norm(x), freqs, attention_mask, cache))
        return x + self.post_feedforward_layernorm(self.mlp(self.mlp_norm(x)))

    def forward_decode_static(self, x, freqs, cache, write_slot, decode_bias):
        x = x + self.post_attention_layernorm(
            self.self_attn.forward_decode_static(self.attention_norm(x), freqs, cache, write_slot, decode_bias)
        )
        return x + self.post_feedforward_layernorm(self.mlp(self.mlp_norm(x)))


class _StaticDecodeState:
    def __init__(self, model, past_key_values, batch, dtype, device):
        cfg = model.config
        self.cache_id = id(past_key_values)
        self.key_ptrs = tuple(kv.key.data_ptr() for kv in past_key_values)
        self.val_ptrs = tuple(kv.value.data_ptr() for kv in past_key_values)
        self.batch = batch
        self.dtype = dtype
        self.device = device
        self.max_cache_len = max(kv.key.shape[2] for kv in past_key_values)

        self.x_buf = torch.empty((batch, 1, cfg.hidden_size), device=device, dtype=dtype)
        self.out_buf = torch.empty((batch, 1, cfg.hidden_size), device=device, dtype=dtype)
        self.pos_gpu = torch.zeros((1,), device=device, dtype=torch.long)

        positions = torch.arange(self.max_cache_len, device=device, dtype=torch.float32)
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=device, dtype=torch.float32) / cfg.head_dim))
        angles = positions[:, None] * inv[None, :]
        angles = torch.cat((angles, angles), dim=-1)
        self.rope_cos = angles.cos().to(dtype)
        self.rope_sin = angles.sin().to(dtype)

        capacities = sorted({kv.key.shape[2] for kv in past_key_values})
        self.slot_ranges = {cap: torch.arange(cap, device=device, dtype=torch.long).view(1, 1, 1, cap) for cap in capacities}
        self.zero_bias = torch.zeros((), device=device, dtype=dtype)
        self.neg_inf_bias = torch.tensor(float("-inf"), device=device, dtype=dtype)

        self.layer_caps = tuple(kv.key.shape[2] for kv in past_key_values)
        self.layer_is_ring = tuple(isinstance(kv, RingKV) for kv in past_key_values)
        self.ring_caps = tuple(sorted({cap for cap, is_ring in zip(self.layer_caps, self.layer_is_ring) if is_ring}))

        self.stream = None
        self.graph = None
        self.warmed = False
        self.graph_failed = False
        self.used_static = False

    def matches(self, past_key_values, batch, dtype, device):
        return (
            self.cache_id == id(past_key_values)
            and self.batch == batch
            and self.dtype == dtype
            and self.device == device
            and len(past_key_values) == len(self.key_ptrs)
            and all(kv.key.data_ptr() == kp and kv.value.data_ptr() == vp
                    for kv, kp, vp in zip(past_key_values, self.key_ptrs, self.val_ptrs))
        )

    def reset(self):
        if self.graph is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.graph.reset()
            self.graph = None
        self.stream = None
        self.warmed = False


class MuseGlimmerModel(torch.nn.Module):
    fixed_kv = True
    graph_dynamic_vbar_blocks = False
    prefetch_dynamic_vbars = True

    def __init__(self, config, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.embed_tokens = _normed_embedding(operations, config, device, dtype)
        self.layers = torch.nn.ModuleList([MuseGlimmerLayer(config, i, device, dtype, operations) for i in range(config.num_hidden_layers)])
        self.norm = MuseNorm(config.hidden_size, config.rms_norm_eps, device=device, dtype=dtype)
        self.lm_head = operations.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)
        self._decode_state = None
        self._force_static_decode = False

    @property
    def cuda_graph_active(self):
        return self._decode_state is not None and self._decode_state.graph is not None

    def _reset_decode_state(self):
        if self._decode_state is not None:
            self._decode_state.reset()
            self._decode_state = None

    def _can_use_cuda_graph(self, device):
        if device.type != "cuda":
            return False
        if comfy.model_management.args.disable_cuda_graphs:
            return False
        if comfy.memory_management.aimdo_enabled:
            return False
        for root in (self.layers, self.norm):
            for m in root.modules():
                if hasattr(m, "_v") or getattr(m, "_v_block", None) is not None:
                    return False
                if getattr(m, "weight_lowvram_function", None) is not None or getattr(m, "bias_lowvram_function", None) is not None:
                    return False
                if getattr(m, "weight_function", None) or getattr(m, "bias_function", None):
                    return False
                w = getattr(m, "weight", None)
                if w is not None and w.device != device:
                    return False
                b = getattr(m, "bias", None)
                if b is not None and b.device != device:
                    return False
        return True

    def _get_static_decode_state(self, past_key_values, batch, dtype, device):
        state = self._decode_state
        if state is None or not state.matches(past_key_values, batch, dtype, device):
            self._reset_decode_state()
            state = _StaticDecodeState(self, past_key_values, batch, dtype, device)
            self._decode_state = state
        return state

    def _decode_step_static(self, x, pos_gpu, past_key_values, state):
        head_dim = self.config.head_dim
        freqs = (
            state.rope_cos.index_select(0, pos_gpu).view(1, 1, 1, head_dim),
            state.rope_sin.index_select(0, pos_gpu).view(1, 1, 1, head_dim),
        )
        biases = {
            cap: torch.where(slot_range <= pos_gpu, state.zero_bias, state.neg_inf_bias)
            for cap, slot_range in state.slot_ranges.items()
        }
        ring_slots = {cap: pos_gpu.remainder(cap) for cap in state.ring_caps}
        for i, layer in enumerate(self.layers):
            cap = state.layer_caps[i]
            write_slot = ring_slots[cap] if state.layer_is_ring[i] else pos_gpu
            x = layer.forward_decode_static(x, freqs, past_key_values[i], write_slot, biases[cap])
        return self.final_norm(x)

    def _forward_static_decode(self, x, past_key_values, past, capture_graph):
        state = self._get_static_decode_state(past_key_values, x.shape[0], x.dtype, x.device)
        if past >= state.max_cache_len:
            return None
        state.used_static = True
        state.x_buf.copy_(x)
        state.pos_gpu.fill_(past)

        if not capture_graph or state.graph_failed:
            out = self._decode_step_static(state.x_buf, state.pos_gpu, past_key_values, state)
            state.out_buf.copy_(out)
        elif state.graph is not None:
            state.graph.replay()
        elif not state.warmed:
            state.stream = torch.cuda.Stream(device=x.device)
            current = torch.cuda.current_stream(x.device)
            state.stream.wait_stream(current)
            with torch.cuda.stream(state.stream):
                out = self._decode_step_static(state.x_buf, state.pos_gpu, past_key_values, state)
                state.out_buf.copy_(out)
            current.wait_stream(state.stream)
            state.warmed = True
        else:
            try:
                current = torch.cuda.current_stream(x.device)
                torch.cuda.synchronize(x.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=state.stream, capture_error_mode="thread_local"):
                    out = self._decode_step_static(state.x_buf, state.pos_gpu, past_key_values, state)
                    state.out_buf.copy_(out)
                current.wait_stream(state.stream)
                graph.replay()
                state.graph = graph
            except Exception as e:
                logging.warning("Muse Glimmer CUDA graph capture failed; falling back to eager static decode: %s", e)
                state.graph_failed = True
                out = self._decode_step_static(state.x_buf, state.pos_gpu, past_key_values, state)
                state.out_buf.copy_(out)

        for kv in past_key_values:
            kv.advance(1)
        return state.out_buf.clone()

    def get_dynamic_vram__units(self):
        return list(self.layers), []

    def get_past_len(self, past_key_values):
        return past_key_values[0].index

    def init_kv_cache(self, batch, max_cache_len, device, execution_dtype):
        self._reset_decode_state()
        caches = []
        for layer in self.layers:
            window = layer.self_attn.sliding_window
            capacity = min(window, max_cache_len) if window else max_cache_len
            shape = (batch, self.config.num_key_value_heads, capacity, self.config.head_dim)
            cls = RingKV if window else FixedKV
            # Zero-init so masked tail slots in static full-capacity decode stay finite (0 * 0 = 0).
            caches.append(cls(torch.zeros(shape, device=device, dtype=execution_dtype),
                              torch.zeros(shape, device=device, dtype=execution_dtype), 0,
                              torch.zeros(1, device=device, dtype=torch.long), torch.zeros(1, device=device, dtype=torch.long)))
        return caches

    @_annotate("final_norm_lm_head_softcap")
    def final_norm(self, x):
        return self.norm(x)

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                final_layer_norm_intermediate=True, dtype=None, position_ids=None, embeds_info=None,
                past_key_values=None, input_ids=None):
        x = self.embed_tokens(x, out_dtype=dtype) if embeds is None else embeds
        length = x.shape[1]
        past = self.get_past_len(past_key_values) if past_key_values is not None else 0
        if (past_key_values is not None
                and length == 1
                and past > 0
                and attention_mask is None
                and intermediate_output is None
                and position_ids is None):
            want_graph = _cuda_graph_enabled() and self._can_use_cuda_graph(x.device)
            if want_graph or self._force_static_decode:
                out = self._forward_static_decode(x, past_key_values, past, capture_graph=want_graph)
                if out is not None:
                    return out, None, past_key_values
        if position_ids is None:
            position_ids = torch.arange(past, past + length, device=x.device)[None]
        inv = 1.0 / (self.config.rope_theta ** (torch.arange(0, self.config.head_dim, 2, device=x.device, dtype=torch.float32) / self.config.head_dim))
        angles = position_ids[..., None].float() * inv
        angles = torch.cat((angles, angles), -1)[:, None]
        freqs = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        if past_key_values is not None:
            if (self._decode_state is not None
                    and self._decode_state.cache_id == id(past_key_values)
                    and self._decode_state.used_static):
                for kv in past_key_values:
                    kv.seqlen.fill_(kv.index)
                self._decode_state.used_static = False
            for kv in past_key_values:
                kv.prepare(length)
        queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), x.device,
                    {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars and past_key_values is not None})
        intermediate = None
        collected = []
        selected = intermediate_output
        if isinstance(selected, int) and selected < 0:
            selected += len(self.layers)
        indices = {i % (len(self.layers) + 1) for i in selected} if isinstance(selected, list) else None
        for i, layer in enumerate(self.layers):
            if selected == "all" or indices is not None and i in indices:
                collected.append(x.unsqueeze(1).clone())
            cache = past_key_values[i] if past_key_values is not None else None
            def core():
                nonlocal x
                x = layer(x, freqs, attention_mask, cache)
            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, layer, x.dtype, core=core, malloc_scope="block")
            if i == selected:
                intermediate = x.clone()
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope="block")
        x = self.final_norm(x)
        if selected == "all" or indices is not None and len(self.layers) in indices:
            collected.append(x.unsqueeze(1).clone())
        if collected:
            intermediate = torch.cat(collected, 1)
        if intermediate is not None and final_layer_norm_intermediate:
            intermediate = self.norm(intermediate)
        if past_key_values is not None:
            for kv in past_key_values:
                kv.advance(length)
            return x, intermediate, past_key_values
        return x, intermediate


class MuseGlimmer30B(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = MuseGlimmer30BConfig(**config_dict)
        self.model = MuseGlimmerModel(config, device, dtype, operations)
        self.num_layers = config.num_hidden_layers
        self.dtype = dtype

    @_annotate("final_norm_lm_head_softcap")
    def logits(self, x):
        c = self.model.config
        logits = self.model.lm_head(x[:, -1:]) * c.output_multiplier
        return torch.tanh(logits / c.final_logit_softcapping) * c.final_logit_softcapping


class _MuseTokenizer:
    @classmethod
    def from_pretrained(cls, data, **kwargs):
        obj = cls()
        if isinstance(data, torch.Tensor):
            data = bytes(data.tolist())
        if isinstance(data, bytes):
            obj.tokenizer = Tokenizer.from_str(data.decode())
        elif Path(data).is_file():
            obj.tokenizer = Tokenizer.from_file(str(data))
        else:
            obj.tokenizer = AutoTokenizer.from_pretrained(data, local_files_only=True).backend_tokenizer
        return obj

    def __call__(self, text):
        return {"input_ids": self.tokenizer.encode(text, add_special_tokens=False).ids}

    def get_vocab(self):
        return self.tokenizer.get_vocab()

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(ids, skip_special_tokens=kwargs.get("skip_special_tokens", False))


class MuseGlimmerSDTokenizer(sd1_clip.SDTokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        data = tokenizer_data.get("tokenizer_json")
        if data is None:
            data = tokenizer_data.get("tokenizer_path")
        if data is None:
            raise ValueError("Muse Glimmer requires tokenizer_json in the checkpoint or a local tokenizer_path")
        self.tokenizer_json_data = data
        super().__init__(data, embedding_directory=embedding_directory, embedding_size=6656, embedding_key="muse_glimmer",
                         tokenizer_class=_MuseTokenizer, has_start_token=False, has_end_token=False, pad_with_end=False,
                         pad_to_max_length=False, max_length=99999999, min_length=1, pad_token=200018,
                         disable_weights=True, tokenizer_data=tokenizer_data)
        self.stop_token = self.tokenizer.get_vocab()["<|eot|>"]

    def state_dict(self):
        if isinstance(self.tokenizer_json_data, torch.Tensor):
            return {"tokenizer_json": self.tokenizer_json_data}
        return {}


class MuseGlimmerTokenizer(sd1_clip.SD1Tokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        super().__init__(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data, name="muse_glimmer", tokenizer=MuseGlimmerSDTokenizer)


class MuseGlimmerClipModel(sd1_clip.SDClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, layer="last", textmodel_json_config=model_options.get("muse_glimmer_config", {}),
                         special_tokens={"pad": 200018}, layer_norm_hidden_state=False, model_class=MuseGlimmer30B,
                         enable_attention_masks=True, return_attention_masks=True, model_options=model_options)
        self.dtypes = {dtype}

    def generate(self, tokens, do_sample, max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                 presence_penalty=0.0, mtp=True, **kwargs):
        if isinstance(tokens, dict):
            tokens = tokens["muse_glimmer"]
        ids = [[t[0] for t in row] for row in tokens]
        embeds, _, _, _ = self.process_tokens(ids, self.execution_device)
        return self.transformer.generate(embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
                                         repetition_penalty, seed, initial_tokens=ids[0], presence_penalty=presence_penalty, **kwargs)


def muse_glimmer_te(dtype_llama=None, llama_quantization_metadata=None, config=None):
    class MuseTE(sd1_clip.SD1ClipModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            options = dict(model_options)
            if llama_quantization_metadata is not None:
                options["quantization_metadata"] = llama_quantization_metadata
            if config is not None:
                options["muse_glimmer_config"] = config
            super().__init__(device=device, dtype=dtype_llama or dtype, name="muse_glimmer", clip_model=MuseGlimmerClipModel, model_options=options)
    return MuseTE


def is_muse_state_dict(sd):
    for prefix in ("model.", "model.language_model."):
        if all(prefix + key in sd for key in ("layers.0.self_attn.gate_proj.weight", "layers.0.post_feedforward_layernorm.weight", "norm.weight")):
            return True
    return False


def normalize_state_dict(sd):
    out = {}
    for key, value in sd.items():
        if key.startswith("model.language_model."):
            key = "model." + key[len("model.language_model."):]
        elif key.startswith("lm_head."):
            key = "model." + key
        out[key] = value
    return out


def checkpoint_config(sd):
    data = sd.pop("muse_glimmer_config", None)
    if data is None:
        return None
    cfg = json.loads(bytes(data.tolist()))
    stops = list(cfg.get("stop_tokens") or [200001])
    if 200008 not in stops:
        stops.append(200008)
    cfg["stop_tokens"] = stops
    return cfg
