"""Muse Glimmer text LM; checkpoint names follow the text-only HF model."""
from collections import OrderedDict
import json
import logging
import os
import time
import warnings
import weakref
from dataclasses import dataclass, field
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tqdm import tqdm
from transformers import AutoTokenizer

from comfy import sd1_clip
import comfy.memory_management
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.utils
from comfy.patcher_extension import CallbacksMP
from comfy.rmsnorm import rms_norm
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from comfy.text_encoders.llama import BaseLlama, BaseGenerate, FixedKV, generate_dtype, penalty_active
from comfy.text_encoders.token_stream import report_generated_tokens
from comfy.text_encoders.gemma4 import RingKV

_NVTX = os.environ.get("COMFY_MUSE_NVTX") == "1"
DEFAULT_PREFIX_CACHE_SLOTS = 8
DEFAULT_ROOT_PREFIX_SLOTS = 4


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        return default


def _cuda_graph_enabled():
    val = os.environ.get("COMFY_MUSE_CUDA_GRAPH", "auto").strip().lower()
    if val in ("0", "false", "no", "off"):
        return False
    return val in ("", "auto", "1", "true", "yes", "on")


def _tensor_version_safe(t):
    """Return tensor version counter, or -1 for inference-mode tensors (which do not track _version)."""
    if t.is_inference():
        return -1
    return int(t._version)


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

    def clear_cache(self):
        self._w_cache = None

    def _effective_weight(self, x):
        w = self.weight
        if not self.centered:
            if w.device == x.device and w.dtype == x.dtype:
                return w
            return comfy.model_management.cast_to(w, dtype=x.dtype, device=x.device)
        # Centered RMSNorm (1 + w) keeps FP32 scale to preserve BF16 precision near 1.0 (HF PR #29402).
        # Guard cached w_eff by (data_ptr, device, _version, dtype, tensor identity) and never cache off-device weights.
        can_cache = not w.is_inference() and w.device == x.device
        if can_cache:
            w_ver = int(w._version)
            cache = self._w_cache
            if (cache is not None
                    and cache[0] == w.data_ptr()
                    and cache[1] == w.device
                    and cache[2] == w_ver
                    and cache[3].device == x.device
                    and cache[4] == w.dtype
                    and cache[5] is w):
                return cache[3]
        elif self._w_cache is not None:
            self._w_cache = None
        w_eff = comfy.model_management.cast_to(w, dtype=torch.float32, device=x.device) + 1.0
        if can_cache and (x.device.type != "cuda" or not torch.cuda.is_current_stream_capturing()):
            self._w_cache = (w.data_ptr(), w.device, int(w._version), w_eff, w.dtype, w)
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
        self.inner = inner
        self.kv = kv
        for name, n, k in (("q_proj", inner, config.hidden_size), ("k_proj", kv, config.hidden_size),
                           ("v_proj", kv, config.hidden_size), ("gate_proj", inner, config.hidden_size),
                           ("o_proj", config.hidden_size, inner)):
            setattr(self, name, operations.Linear(k, n, bias=False, device=device, dtype=dtype))
        self.combined_qkvg = comfy.ops.CombinedLinear((self.q_proj, self.k_proj, self.v_proj, self.gate_proj))

    @_annotate("qkv_gate_proj")
    def project(self, x):
        c = self.config
        shape = (*x.shape[:2], -1, c.head_dim)
        qkvg = self.combined_qkvg.forward(x)
        if qkvg is not NotImplemented:
            q, k, v, gate = qkvg.split((self.inner, self.kv, self.kv, self.inner), dim=-1)
            return (q.view(shape).transpose(1, 2),
                    k.view(shape).transpose(1, 2),
                    v.view(shape).transpose(1, 2), gate)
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
                if attention_mask is not None:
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
        self.combined_gate_up = comfy.ops.CombinedLinear((self.gate_proj, self.up_proj))
        self.down_proj = operations.Linear(config.intermediate_size, config.hidden_size, bias=False, device=device, dtype=dtype)

    @_annotate("mlp_gate_up_swiglu")
    def activate(self, x):
        gate_up = self.combined_gate_up.forward(x)
        if gate_up is not NotImplemented:
            gate, up = gate_up.chunk(2, dim=-1)
            return torch.nn.functional.silu(gate) * up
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


@dataclass
class MusePrefixSnapshot:
    keys: tuple
    seq_len: int
    layer_states: list
    dtype: torch.dtype
    device_type: str
    is_root: bool = False
    created_at: float = 0.0
    nbytes: int = 0


def _clone_kv_tensor(t, *, to_cpu=False, pin_memory=False):
    if to_cpu:
        out = t.detach().to(device="cpu", copy=True)
        if pin_memory and torch.cuda.is_available():
            try:
                out = out.pin_memory()
            except Exception:
                pass
        return out
    return t.detach().clone()


class MusePrefixCache:
    """LRU prefix-KV cache for Muse-Glimmer hybrid FixedKV (global) + RingKV (sliding-window) layers.

    Maintains a pinned root pool (``max_root_slots``) for shared ``[system + tools]`` prefixes
    alongside a per-session LRU pool (``max_slots``) and optional CPU spill pool (``max_cpu_slots``).
    """

    def __init__(self, max_slots=None, max_root_slots=DEFAULT_ROOT_PREFIX_SLOTS, *,
                 offload_to_cpu=False, max_cpu_slots=None):
        if max_slots is None:
            max_slots = _env_int("COMFY_MUSE_PREFIX_CACHE_SLOTS", DEFAULT_PREFIX_CACHE_SLOTS)
        if max_cpu_slots is None:
            max_cpu_slots = _env_int("COMFY_MUSE_PREFIX_CACHE_CPU_SLOTS", 0)
        self.max_slots = max(0, int(max_slots))
        self.max_root_slots = max(1, int(max_root_slots)) if self.max_slots > 0 else 0
        self.max_cpu_slots = max(0, int(max_cpu_slots))
        self.offload_to_cpu = bool(offload_to_cpu)
        self._entries = OrderedDict()
        self._root_entries = OrderedDict()
        self._cpu_entries = OrderedDict()
        self.hits = 0
        self.root_hits = 0
        self.cpu_hits = 0
        self.misses = 0

    def clear(self):
        count = len(self._entries) + len(self._root_entries) + len(self._cpu_entries)
        self._entries.clear()
        self._root_entries.clear()
        self._cpu_entries.clear()
        return count

    @staticmethod
    def _snap_on_device(snap, device):
        if not snap.layer_states:
            return False
        t_dev = snap.layer_states[0][1].device
        if device is None:
            return t_dev.type != "cpu"
        return t_dev == torch.device(device)

    @staticmethod
    def _move_snapshot_to_cpu(snap, *, pin_memory=True):
        if snap.device_type == "cpu":
            return snap
        new_states = []
        for st in snap.layer_states:
            kind = st[0]
            k_cpu = _clone_kv_tensor(st[1], to_cpu=True, pin_memory=pin_memory)
            v_cpu = _clone_kv_tensor(st[2], to_cpu=True, pin_memory=pin_memory)
            if kind == "ring":
                new_states.append(("ring", k_cpu, v_cpu, st[3], st[4], st[5]))
            else:
                new_states.append(("fixed", k_cpu, v_cpu))
        return MusePrefixSnapshot(
            keys=snap.keys,
            seq_len=snap.seq_len,
            layer_states=new_states,
            dtype=snap.dtype,
            device_type="cpu",
            is_root=snap.is_root,
            created_at=snap.created_at,
            nbytes=snap.nbytes,
        )

    def spill_to_cpu(self, device=None, *, pin_memory=True):
        """Move GPU-resident snapshots to host RAM (pinned when CUDA is available) to free VRAM."""
        moved = 0
        for pool in (self._entries, self._root_entries):
            for k in list(pool.keys()):
                snap = pool[k]
                if self._snap_on_device(snap, device):
                    pool[k] = self._move_snapshot_to_cpu(snap, pin_memory=pin_memory)
                    moved += 1
        return moved

    def evict_vram(self, device=None, *, spill_to_cpu=False):
        """Drop (or optionally spill to CPU) all GPU-resident snapshots matching ``device``."""
        if spill_to_cpu:
            return self.spill_to_cpu(device=device)
        evicted = 0
        for pool in (self._entries, self._root_entries):
            for k in list(pool.keys()):
                if self._snap_on_device(pool[k], device):
                    del pool[k]
                    evicted += 1
        return evicted

    def lookup(self, req_keys, *, allow_exact=False):
        """Find longest exact prefix snapshot strictly shorter than ``len(req_keys)``."""
        if self.max_slots <= 0 and self.max_cpu_slots <= 0:
            self.misses += 1
            return None
        req_keys = tuple(req_keys)
        req_len = len(req_keys)
        if req_len == 0 or (not allow_exact and req_len <= 1):
            self.misses += 1
            return None
        best = None
        best_len = 0
        best_pool_kind = None
        for pool_kind, pool in (("session", self._entries), ("root", self._root_entries), ("cpu", self._cpu_entries)):
            for snap in pool.values():
                slen = snap.seq_len
                fits = (slen <= req_len) if allow_exact else (slen < req_len)
                if fits and slen > best_len and req_keys[:slen] == snap.keys:
                    best = snap
                    best_len = slen
                    best_pool_kind = pool_kind
        if best is not None:
            pool = {"session": self._entries, "root": self._root_entries, "cpu": self._cpu_entries}[best_pool_kind]
            pool.move_to_end(best.keys)
            self.hits += 1
            if best_pool_kind == "root":
                self.root_hits += 1
            elif best_pool_kind == "cpu":
                self.cpu_hits += 1
            return best
        self.misses += 1
        return None

    def save(self, keys, past_key_values, *, is_root=False, min_tokens=1, offload_to_cpu=None):
        """Snapshot FixedKV + RingKV (including exact ring wrap order & write position) for ``keys``."""
        if self.max_slots <= 0 or not past_key_values:
            return None
        keys = tuple(keys)
        seq_len = len(keys)
        if seq_len < int(min_tokens):
            return None
        if any(kv.index != seq_len for kv in past_key_values):
            return None
        pool = self._root_entries if is_root else self._entries
        cap = self.max_root_slots if is_root else self.max_slots
        if cap <= 0:
            return None
        if keys in pool:
            pool.move_to_end(keys)
            return pool[keys]

        to_cpu = self.offload_to_cpu if offload_to_cpu is None else bool(offload_to_cpu)
        layer_states = []
        nbytes = 0
        for kv in past_key_values:
            pin = to_cpu and kv.key.is_cuda
            if isinstance(kv, RingKV):
                ring_cap = int(kv.key.shape[2])
                valid = min(seq_len, ring_cap)
                write_pos = seq_len % ring_cap if ring_cap > 0 else 0
                if valid > 0:
                    start = seq_len - valid
                    src_slots = torch.arange(start, seq_len, device=kv.key.device, dtype=torch.long) % ring_cap
                    k_chrono = kv.key.index_select(2, src_slots)
                    v_chrono = kv.value.index_select(2, src_slots)
                    k_snap = _clone_kv_tensor(k_chrono, to_cpu=to_cpu, pin_memory=pin)
                    v_snap = _clone_kv_tensor(v_chrono, to_cpu=to_cpu, pin_memory=pin)
                else:
                    k_snap = _clone_kv_tensor(kv.key[:, :, :0], to_cpu=to_cpu, pin_memory=pin)
                    v_snap = _clone_kv_tensor(kv.value[:, :, :0], to_cpu=to_cpu, pin_memory=pin)
                layer_states.append(("ring", k_snap, v_snap, valid, ring_cap, write_pos))
            else:
                k_snap = _clone_kv_tensor(kv.key[:, :, :seq_len], to_cpu=to_cpu, pin_memory=pin)
                v_snap = _clone_kv_tensor(kv.value[:, :, :seq_len], to_cpu=to_cpu, pin_memory=pin)
                layer_states.append(("fixed", k_snap, v_snap))
            nbytes += k_snap.numel() * k_snap.element_size() + v_snap.numel() * v_snap.element_size()

        first_k = layer_states[0][1]
        snap = MusePrefixSnapshot(
            keys=keys,
            seq_len=seq_len,
            layer_states=layer_states,
            dtype=first_k.dtype,
            device_type=first_k.device.type,
            is_root=bool(is_root),
            created_at=time.time(),
            nbytes=nbytes,
        )
        pool[keys] = snap
        if not is_root and keys in self._cpu_entries:
            del self._cpu_entries[keys]
        while len(pool) > cap:
            ev_key, ev_snap = pool.popitem(last=False)
            if not is_root and self.max_cpu_slots > 0:
                spilled = self._move_snapshot_to_cpu(ev_snap, pin_memory=(ev_snap.device_type == "cuda"))
                self._cpu_entries[ev_key] = spilled
                self._cpu_entries.move_to_end(ev_key)
                while len(self._cpu_entries) > self.max_cpu_slots:
                    self._cpu_entries.popitem(last=False)
        return snap

    def restore_into(self, snap, past_key_values):
        """Restore ``snap`` into ``past_key_values`` (FixedKV + RingKV with exact ring slot placement)."""
        if snap is None or not past_key_values or len(past_key_values) != len(snap.layer_states):
            return 0
        slen = snap.seq_len
        for kv, st in zip(past_key_values, snap.layer_states):
            kind, k_s, v_s = st[0], st[1], st[2]
            if (kv.key.shape[0] != k_s.shape[0]
                    or kv.key.shape[1] != k_s.shape[1]
                    or kv.key.shape[3] != k_s.shape[3]):
                return 0
            dst_cap = int(kv.key.shape[2])
            if kind == "ring":
                valid = st[3]
                if not isinstance(kv, RingKV) or dst_cap < valid:
                    return 0
                if valid < slen and dst_cap > valid:
                    return 0
            else:
                if isinstance(kv, RingKV) or dst_cap < slen:
                    return 0

        for kv, st in zip(past_key_values, snap.layer_states):
            kind, k_s, v_s = st[0], st[1], st[2]
            dev = kv.key.device
            non_blocking = k_s.device.type == "cpu" and dev.type == "cuda" and k_s.is_pinned()
            dst_cap = int(kv.key.shape[2])
            if kind == "ring":
                valid = st[3]
                if valid < dst_cap:
                    kv.key.zero_()
                    kv.value.zero_()
                if valid > 0:
                    start = slen - valid
                    dst_slots = torch.arange(start, slen, device=dev, dtype=torch.long) % dst_cap
                    kv.key.index_copy_(2, dst_slots, k_s.to(device=dev, dtype=kv.key.dtype, non_blocking=non_blocking))
                    kv.value.index_copy_(2, dst_slots, v_s.to(device=dev, dtype=kv.value.dtype, non_blocking=non_blocking))
                kv.index = slen
                kv.position.fill_(slen % dst_cap if dst_cap > 0 else 0)
                kv.seqlen.fill_(min(slen, dst_cap))
                kv._static_dirty = False
            else:
                if slen < dst_cap:
                    kv.key[:, :, slen:].zero_()
                    kv.value[:, :, slen:].zero_()
                if slen > 0:
                    kv.key[:, :, :slen].copy_(k_s.to(device=dev, dtype=kv.key.dtype, non_blocking=non_blocking))
                    kv.value[:, :, :slen].copy_(v_s.to(device=dev, dtype=kv.value.dtype, non_blocking=non_blocking))
                kv.index = slen
                kv.position.fill_(slen)
                kv.seqlen.fill_(slen)
                kv._static_dirty = False
        return slen

    def stats(self):
        entries = list(self._entries.values())
        root_entries = list(self._root_entries.values())
        cpu_entries = list(self._cpu_entries.values())
        all_snaps = entries + root_entries + cpu_entries
        gpu_bytes = sum(s.nbytes for s in all_snaps if s.device_type != "cpu")
        cpu_bytes = sum(s.nbytes for s in all_snaps if s.device_type == "cpu")
        gpu_slots = sum(1 for s in entries + root_entries if s.device_type != "cpu")
        return {
            "slots_used": len(entries),
            "max_slots": self.max_slots,
            "root_slots_used": len(root_entries),
            "max_root_slots": self.max_root_slots,
            "cpu_slots_used": len(cpu_entries),
            "max_cpu_slots": self.max_cpu_slots,
            "gpu_slots_used": gpu_slots,
            "gpu_bytes": gpu_bytes,
            "cpu_bytes": cpu_bytes,
            "hits": self.hits,
            "root_hits": self.root_hits,
            "cpu_hits": self.cpu_hits,
            "misses": self.misses,
            "cached_lengths": [s.seq_len for s in entries],
            "root_cached_lengths": [s.seq_len for s in root_entries],
        }


class _StaticDecodeState:
    def __init__(self, model, past_key_values, batch, dtype, device, weight_sig=None):
        cfg = model.config
        self.cache_id = id(past_key_values)
        self.key_ptrs = tuple(kv.key.data_ptr() for kv in past_key_values)
        self.val_ptrs = tuple(kv.value.data_ptr() for kv in past_key_values)
        self.weight_sig = weight_sig
        self.batch = batch
        self.dtype = dtype
        self.device = device
        self.max_cache_len = max(kv.key.shape[2] for kv in past_key_values)

        self.x_buf = torch.empty((batch, 1, cfg.hidden_size), device=device, dtype=dtype)
        self.out_buf = torch.empty((batch, 1, cfg.hidden_size), device=device, dtype=dtype)
        self.pos_gpu = torch.zeros((1,), device=device, dtype=torch.long)

        positions = torch.arange(self.max_cache_len, device=device, dtype=torch.float32)
        inv = model._get_rope_inv_freq(device)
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

    def matches(self, past_key_values, batch, dtype, device, weight_sig):
        return (
            self.cache_id == id(past_key_values)
            and self.batch == batch
            and self.dtype == dtype
            and self.device == device
            and self.weight_sig == weight_sig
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
        self.weight_sig = None
        self.x_buf = None
        self.out_buf = None
        self.pos_gpu = None
        self.rope_cos = None
        self.rope_sin = None
        self.slot_ranges = {}
        self.zero_bias = None
        self.neg_inf_bias = None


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
        self._graph_generation = 0
        self._rope_inv_freq_cache = {}
        self._owner_patcher_ref = None
        self.prefix_cache = MusePrefixCache()
        self._memory_free_cb = None
        reg_cb = getattr(comfy.model_management, "register_memory_free_callback", None)
        if callable(reg_cb):
            model_ref = weakref.ref(self)

            def _on_memory_free(dev, memory_required, keep_loaded):
                m = model_ref()
                if m is None:
                    unreg = getattr(comfy.model_management, "unregister_memory_free_callback", None)
                    if callable(unreg):
                        unreg(_on_memory_free)
                    return 0
                if keep_loaded and m._owner_patcher_ref is not None:
                    owner = m._owner_patcher_ref()
                    if owner is not None:
                        for item in keep_loaded:
                            if item is owner or getattr(item, "model", None) is owner:
                                return 0
                return m.evict_vram_caches(device=dev)

            self._memory_free_cb = _on_memory_free
            reg_cb(_on_memory_free)

    @property
    def cuda_graph_active(self):
        return self._decode_state is not None and self._decode_state.graph is not None

    def free_decode_state(self):
        """Release captured decode CUDA graph and static decode buffers immediately."""
        freed = 0
        if self._decode_state is not None:
            self._decode_state.reset()
            self._decode_state = None
            freed = 1
        self._graph_generation += 1
        return freed

    def _reset_decode_state(self):
        return self.free_decode_state()

    def invalidate_cuda_graphs(self):
        """ComfyUI hook invoked on offload, reload, or memory pressure."""
        return self.free_decode_state()

    def evict_vram_caches(self, device=None, *, spill_to_cpu=False, keep_cpu=False):
        """Drop GPU-resident prefix KV cache slots, decode CUDA graphs, and cached FP32 norm scales."""
        evicted = self.free_decode_state()
        for m in self.modules():
            if isinstance(m, MuseNorm):
                m.clear_cache()
        if device is None and not keep_cpu:
            self._rope_inv_freq_cache.clear()
        else:
            for dev in list(self._rope_inv_freq_cache.keys()):
                if (device is None and dev.type != "cpu") or (device is not None and dev == torch.device(device)):
                    del self._rope_inv_freq_cache[dev]
        if spill_to_cpu:
            evicted += self.prefix_cache.evict_vram(device=device, spill_to_cpu=True)
        elif keep_cpu or device is not None:
            evicted += self.prefix_cache.evict_vram(device=device, spill_to_cpu=False)
        else:
            evicted += self.prefix_cache.clear()
        return evicted

    def _apply(self, fn):
        self.free_decode_state()
        self._rope_inv_freq_cache.clear()
        return super()._apply(fn)

    def _load_from_state_dict(self, *args, **kwargs):
        self.free_decode_state()
        self.prefix_cache.clear()
        return super()._load_from_state_dict(*args, **kwargs)

    def _get_rope_inv_freq(self, device):
        inv = self._rope_inv_freq_cache.get(device)
        if inv is None or inv.device != device:
            inv = 1.0 / (self.config.rope_theta ** (
                torch.arange(0, self.config.head_dim, 2, device=device, dtype=torch.float32) / self.config.head_dim
            ))
            self._rope_inv_freq_cache[device] = inv
        return inv

    def _resident_weight_signature(self, device=None, *, require_cuda=True):
        """Verify full residency on ``device`` (no DynamicVRAM/CPU/Aimdo offload or patches) and return weight ptr signature."""
        if device is None:
            w = getattr(self.norm, "weight", None)
            if w is None:
                return None
            device = w.device
        device = torch.device(device)
        if require_cuda and device.type != "cuda":
            return None
        sig = [str(device)]
        for root in (self.embed_tokens, self.layers, self.norm, self.lm_head):
            for m in root.modules():
                if getattr(m, "_v", None) is not None or getattr(m, "_v_block", None) is not None:
                    return None
                if getattr(m, "weight_lowvram_function", None) is not None or getattr(m, "bias_lowvram_function", None) is not None:
                    return None
                if getattr(m, "weight_function", None) or getattr(m, "bias_function", None):
                    return None
                if getattr(m, "comfy_patched_weights", True) is False:
                    return None
                for p in m._parameters.values():
                    if p is None:
                        continue
                    if isinstance(p, comfy.ops.QuantizedTensor):
                        raw = p._qdata
                        if raw.is_meta or raw.device != device:
                            return None
                        sig.append((int(raw.data_ptr()), tuple(raw.shape), raw.dtype, _tensor_version_safe(raw)))
                        params = getattr(p, "_params", None)
                        if params is not None:
                            for attr in getattr(params, "__dict__", {}).values():
                                if torch.is_tensor(attr):
                                    if attr.is_meta or attr.device != device:
                                        return None
                                    sig.append((int(attr.data_ptr()), tuple(attr.shape), attr.dtype, _tensor_version_safe(attr)))
                    else:
                        if p.is_meta or p.device != device:
                            return None
                        sig.append((int(p.data_ptr()), tuple(p.shape), p.dtype, _tensor_version_safe(p)))
                for b in m._buffers.values():
                    if b is None:
                        continue
                    if b.is_meta or b.device != device:
                        return None
                    sig.append((int(b.data_ptr()), tuple(b.shape), b.dtype, _tensor_version_safe(b)))
        return tuple(sig)

    def _can_use_cuda_graph(self, device):
        if device.type != "cuda":
            return False
        if comfy.model_management.args.disable_cuda_graphs:
            return False
        return self._resident_weight_signature(device, require_cuda=True) is not None

    def _get_static_decode_state(self, past_key_values, batch, dtype, device, weight_sig):
        state = self._decode_state
        if state is None or not state.matches(past_key_values, batch, dtype, device, weight_sig):
            if state is not None:
                self.free_decode_state()
            state = _StaticDecodeState(self, past_key_values, batch, dtype, device, weight_sig=weight_sig)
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

    def _forward_static_decode(self, x, past_key_values, past, capture_graph, weight_sig):
        if weight_sig is None:
            self.free_decode_state()
            return None
        state = self._get_static_decode_state(past_key_values, x.shape[0], x.dtype, x.device, weight_sig)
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
            kv._static_dirty = True
            kv.advance(1)
        return state.out_buf.clone()

    def get_dynamic_vram__units(self):
        return list(self.layers), []

    def get_past_len(self, past_key_values):
        return past_key_values[0].index

    def init_kv_cache(self, batch, max_cache_len, device, execution_dtype):
        self.free_decode_state()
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

    def prefill_with_prefix_cache(self, embeds, prompt_keys, past_key_values, *,
                                  root_prefix_len=None, save_to_prefix_cache=True, prefix_cache=None):
        """Prefill ``embeds`` into ``past_key_values`` reusing the longest matching prefix KV snapshot."""
        cache_obj = self.prefix_cache if prefix_cache is None else prefix_cache
        keys = tuple(prompt_keys)
        prompt_len = embeds.shape[1]
        cached_len = 0
        if cache_obj is not None and len(keys) == prompt_len and embeds.shape[0] == 1:
            snap = cache_obj.lookup(keys)
            if snap is not None:
                cached_len = cache_obj.restore_into(snap, past_key_values)

        pos = cached_len
        if (root_prefix_len is not None
                and 0 < int(root_prefix_len) < prompt_len
                and pos < int(root_prefix_len)):
            rlen = int(root_prefix_len)
            _, _, past_key_values = self.forward(
                None, embeds=embeds[:, pos:rlen], attention_mask=None, past_key_values=past_key_values
            )
            if save_to_prefix_cache and cache_obj is not None and embeds.shape[0] == 1 and len(keys) == prompt_len:
                cache_obj.save(keys[:rlen], past_key_values, is_root=True)
            pos = rlen

        x, _, past_key_values = self.forward(
            None, embeds=embeds[:, pos:], attention_mask=None, past_key_values=past_key_values
        )
        if save_to_prefix_cache and cache_obj is not None and embeds.shape[0] == 1 and len(keys) == prompt_len:
            cache_obj.save(keys, past_key_values)
        return x, past_key_values, cached_len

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
            graph_allowed = _cuda_graph_enabled() and not comfy.model_management.args.disable_cuda_graphs
            want_graph = graph_allowed and x.device.type == "cuda"
            if want_graph or self._force_static_decode:
                weight_sig = self._resident_weight_signature(x.device, require_cuda=not self._force_static_decode)
                if weight_sig is not None:
                    out = self._forward_static_decode(x, past_key_values, past, capture_graph=want_graph, weight_sig=weight_sig)
                    if out is not None:
                        return out, None, past_key_values
                elif self._decode_state is not None:
                    # Weight moved, was evicted, or became non-resident: release graph & fall back to eager cleanly.
                    self.free_decode_state()
            elif self._decode_state is not None:
                self.free_decode_state()
        if position_ids is None:
            position_ids = torch.arange(past, past + length, device=x.device)[None]
        inv = self._get_rope_inv_freq(x.device)
        angles = position_ids[..., None].float() * inv
        angles = torch.cat((angles, angles), -1)[:, None]
        freqs = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        if past_key_values is not None:
            if (self._decode_state is not None
                    and self._decode_state.cache_id == id(past_key_values)
                    and self._decode_state.used_static):
                self._decode_state.used_static = False
            for kv in past_key_values:
                if getattr(kv, "_static_dirty", False):
                    kv.seqlen.fill_(kv.index)
                    kv._static_dirty = False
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
        for unit in (self.model.layers, self.model.lm_head):
            for m in unit.modules():
                if isinstance(m, comfy.ops.MixedPrecisionOp):
                    m.comfy_gemv_optimized = True
                    if getattr(m, "_combined_linear", None) is not None:
                        m._combined_linear.comfy_gemv_optimized = True

    @property
    def prefix_cache(self):
        return self.model.prefix_cache

    @prefix_cache.setter
    def prefix_cache(self, cache):
        self.model.prefix_cache = cache

    def get_dynamic_vram__units(self):
        units, last_units = self.model.get_dynamic_vram__units()
        # lm_head runs every decode step: fault it resident ahead of the body.
        # Untied embed_tokens goes last: if evicted, BaseGenerate gathers single rows via host_rows().
        return [self.model.lm_head, *units], [*last_units, self.model.embed_tokens]

    def free_decode_state(self):
        return self.model.free_decode_state()

    def invalidate_cuda_graphs(self):
        return self.model.invalidate_cuda_graphs()

    def evict_vram_caches(self, device=None, *, spill_to_cpu=False, keep_cpu=False):
        return self.model.evict_vram_caches(device=device, spill_to_cpu=spill_to_cpu, keep_cpu=keep_cpu)

    def _apply(self, fn):
        self.free_decode_state()
        return super()._apply(fn)

    @_annotate("final_norm_lm_head_softcap")
    def logits(self, x):
        c = self.model.config
        logits = self.model.lm_head(x[:, -1:]) * c.output_multiplier
        return torch.tanh(logits / c.final_logit_softcapping) * c.final_logit_softcapping

    def generate(self, embeds=None, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.9,
                 min_p=0.0, repetition_penalty=1.0, seed=42, stop_tokens=None, initial_tokens=[],
                 execution_dtype=None, min_tokens=0, presence_penalty=0.0, initial_input_ids=None,
                 position_ids=None, deepstack_embeds=None, visual_pos_masks=None, embeds_info=None,
                 model_state=None, *, use_prefix_cache=True, prefix_keys=None, root_prefix_len=None,
                 save_to_prefix_cache=True, prefix_cache=None):
        cache_obj = self.model.prefix_cache if prefix_cache is None else prefix_cache
        embeds_3d = embeds.unsqueeze(0) if embeds.ndim == 2 else embeds
        prompt_keys = None
        if prefix_keys is not None:
            prompt_keys = tuple(prefix_keys)
        elif (initial_tokens
              and len(initial_tokens) == embeds_3d.shape[1]
              and all(isinstance(t, int) for t in initial_tokens)):
            prompt_keys = tuple(initial_tokens)

        can_prefix_cache = (
            use_prefix_cache
            and cache_obj is not None
            and (cache_obj.max_slots > 0 or cache_obj.max_cpu_slots > 0)
            and prompt_keys is not None
            and len(prompt_keys) == embeds_3d.shape[1]
            and embeds_3d.shape[0] == 1
            and model_state is None
            and position_ids is None
        )
        if not can_prefix_cache:
            return super().generate(
                embeds=embeds, do_sample=do_sample, max_length=max_length, temperature=temperature,
                top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty,
                seed=seed, stop_tokens=stop_tokens, initial_tokens=initial_tokens,
                execution_dtype=execution_dtype, min_tokens=min_tokens,
                presence_penalty=presence_penalty, initial_input_ids=initial_input_ids,
                position_ids=position_ids, deepstack_embeds=deepstack_embeds,
                visual_pos_masks=visual_pos_masks, embeds_info=embeds_info, model_state=model_state,
            )

        device = embeds_3d.device
        if stop_tokens is None:
            stop_tokens = self.model.config.stop_tokens
        if execution_dtype is None:
            execution_dtype = generate_dtype(device)
        embeds_3d = embeds_3d.to(execution_dtype)
        if max_length <= 0:
            return []

        max_cache_len = self.cache_capacity(embeds_3d.shape[1] + max_length, {})
        generator = None
        if do_sample:
            generator = torch.Generator(device=device)
            if seed is not None:
                generator.manual_seed(seed)

        past_key_values = self.init_kv_cache(1, max_cache_len, device, execution_dtype)
        generated_token_ids = []
        pbar = comfy.utils.ProgressBar(max_length)
        decode_tokens = torch.empty((1, 1), dtype=torch.long, device=device)
        penalize = penalty_active(repetition_penalty, presence_penalty)
        penalty_mask = None

        try:
            for step in tqdm(range(max_length), desc="Generating tokens"):
                if step == 0:
                    x, past_key_values, _ = self.model.prefill_with_prefix_cache(
                        embeds_3d,
                        prompt_keys,
                        past_key_values,
                        root_prefix_len=root_prefix_len,
                        save_to_prefix_cache=save_to_prefix_cache,
                        prefix_cache=cache_obj,
                    )
                else:
                    embed = self.model.embed_tokens
                    if (hasattr(embed, "_v")
                            and embed.weight_lowvram_function is None
                            and len(embed.weight_function) == 0
                            and comfy.ops.vbar_above_watermark(embed)):
                        step_embeds = embed.host_rows(decode_tokens, out_dtype=execution_dtype)
                    else:
                        step_embeds = embed(decode_tokens).to(execution_dtype)
                    x, _, past_key_values = self.model.forward(
                        None, embeds=step_embeds, attention_mask=None, past_key_values=past_key_values, embeds_info=None
                    )

                logits = self.logits(x)[:, -1]
                if penalty_mask is None and penalize:
                    penalty_mask = torch.zeros((logits.shape[-1],), dtype=torch.bool, device=device)
                    if len(initial_tokens) > 0:
                        penalty_mask.index_fill_(0, torch.tensor(initial_tokens, device=device), True)
                next_token = self.sample_token(
                    logits, temperature, top_k, top_p, min_p, repetition_penalty, [], generator,
                    do_sample=do_sample, presence_penalty=presence_penalty, penalty_mask=penalty_mask,
                )
                decode_tokens.copy_(next_token)
                if penalty_mask is not None:
                    penalty_mask.index_fill_(0, decode_tokens[0], True)
                del next_token, logits, x

                token_id = decode_tokens[0].item()
                generated_token_ids.append(token_id)
                report_generated_tokens(generated_token_ids)

                if step == 0 and hasattr(self.model.embed_tokens, "_v"):
                    vbar = self.model.embed_tokens._v[0]
                    comfy.model_management.reset_cast_buffers()
                    vbar.set_watermark(vbar.max_size)

                pbar.update(1)
                if token_id in stop_tokens:
                    break
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()

        if save_to_prefix_cache and len(generated_token_ids) > 1:
            full_keys = prompt_keys + tuple(generated_token_ids[:-1])
            cache_obj.save(full_keys, past_key_values)
        return generated_token_ids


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

    def free_decode_state(self):
        return self.transformer.free_decode_state()

    def invalidate_cuda_graphs(self):
        return self.transformer.invalidate_cuda_graphs()

    def evict_vram_caches(self, device=None, *, spill_to_cpu=False, keep_cpu=False):
        return self.transformer.evict_vram_caches(device=device, spill_to_cpu=spill_to_cpu, keep_cpu=keep_cpu)

    def generate(self, tokens, do_sample, max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                 presence_penalty=0.0, mtp=True, **kwargs):
        if isinstance(tokens, dict):
            tokens = tokens["muse_glimmer"]
        ids = [[t[0] for t in row] for row in tokens]
        embeds, _, _, _ = self.process_tokens(ids, self.execution_device)
        if (len(ids) == 1
                and "prefix_keys" not in kwargs
                and len(ids[0]) == embeds.shape[1]
                and all(isinstance(t, int) for t in ids[0])):
            kwargs["prefix_keys"] = tuple(ids[0])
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

        def free_decode_state(self):
            return self.muse_glimmer.free_decode_state()

        def invalidate_cuda_graphs(self):
            return self.muse_glimmer.invalidate_cuda_graphs()

        def evict_vram_caches(self, device=None, *, spill_to_cpu=False, keep_cpu=False):
            return self.muse_glimmer.evict_vram_caches(device=device, spill_to_cpu=spill_to_cpu, keep_cpu=keep_cpu)

        def register_patcher_callbacks(self, patcher):
            self.muse_glimmer.transformer.model._owner_patcher_ref = weakref.ref(patcher)

            def _evict_on_detach(mp, unpatch_all=True, *args):
                # load_models_gpu() calls detach(unpatch_all=False) when re-using an already-loaded model;
                # only drop CUDA graphs / VRAM prefix caches when weights are actually being unpatched.
                if unpatch_all and hasattr(mp.model, "evict_vram_caches"):
                    mp.model.evict_vram_caches()

            def _evict_on_unload(mp, *args):
                if hasattr(mp.model, "evict_vram_caches"):
                    mp.model.evict_vram_caches()

            patcher.add_callback_with_key(CallbacksMP.ON_DETACH, "muse_glimmer_vram_cache", _evict_on_detach)
            for cb_type in (CallbacksMP.ON_UNLOAD_RAM, CallbacksMP.ON_CLEANUP):
                patcher.add_callback_with_key(cb_type, "muse_glimmer_vram_cache", _evict_on_unload)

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
