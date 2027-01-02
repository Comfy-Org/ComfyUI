import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional, Any, Tuple
import contextlib
import math
from tqdm import tqdm
import comfy.utils
import comfy_kitchen
from comfy_kitchen.int8_decode import Int8DecodeCache

from comfy.ldm.modules.attention import optimized_attention_for_device
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.ldm.common_dit
import comfy.clip_model

from . import qwen_vl
from .token_stream import report_generated_tokens

# widest speculative verify (draft chain or tree rows) the decode caches serve in one step
SPEC_ROWS = comfy_kitchen.gated_delta_slot_max


def get_graph_owner(module, graph_owners):
    if graph_owners is None:
        return module
    if module not in graph_owners:
        graph_owners[module] = nn.Module()
    owner = graph_owners[module]
    owner._v_block = getattr(module, "_v_block", None)
    return owner


class VerifyTree:
    """Verification rows and their root-to-row attention paths."""

    def __init__(self, spec, capacity, device):
        self.device = device
        self.rows = capacity
        self.mask = self.positions = None
        self.update(spec)

    def update(self, spec):
        # Equal-row topology changes retain the addresses captured by CUDA graphs.
        self.parent, self.children, self.depth = [], [], []

        def add(node, parent):
            r = len(self.parent)
            self.parent.append(parent)
            self.children.append([])
            self.depth.append(0 if parent < 0 else self.depth[parent] + 1)
            if parent >= 0:
                self.children[parent].append(r)
            for child in node:
                add(child, r)

        add(spec, -1)
        count = len(self.parent)
        self.chain = 0
        while self.children[self.chain]:
            self.chain = self.children[self.chain][0]
        self.fanout = max(len(c) for c in self.children)
        self.parent.extend([-1] * (self.rows - count))
        self.children.extend([] for _ in range(self.rows - count))
        self.depth.extend([0] * (self.rows - count))
        # Bit t of row r's mask lets it attend row t.
        mask = []
        for r in range(self.rows):
            bits, a = 0, r
            while a >= 0:
                bits |= 1 << a
                a = self.parent[a]
            mask.append(bits)
        mask = torch.tensor(mask, dtype=torch.int32, device=self.device)
        if self.mask is None:
            self.mask = mask
        else:
            self.mask.copy_(mask)
        # Deferred DeltaNet commits a chain row (bit 5) after its child leaves.
        prog = []
        for r in range(self.chain + 1):
            prog.append(r | (32 if self.children[r] else 0))
            prog.extend(self.children[r][1:])
        sm = comfy_kitchen.gated_delta_slot_max
        self.ctl = torch.tensor(self.parent + [-1] * (sm - self.rows) + prog + list(range(count, sm)), dtype=torch.int32)
        positions = torch.tensor([self.depth], dtype=torch.long, device=self.device)
        if self.positions is None:
            self.positions = positions
        else:
            self.positions.copy_(positions)


@dataclass
class FixedKV:
    key: torch.Tensor
    value: torch.Tensor
    index: int
    position: torch.Tensor
    seqlen: torch.Tensor
    storage: Any = field(default=None, init=False)
    # [B, capacity, kv heads, D] interleaves the heads its decode kernel reads: not ring-listed
    prefetch_credit = None

    def _live_tensor(self, name, device=None):
        """Return the resident tensor backing `name` on `device` (handles DynamicVRAM KVCacheModel).

        For VBAR/cast-backed `WritableWeight` slots, requires non-None `_v_weight`, valid VBAR
        residency (`_v_signature is not None`), non-meta storage, and matching execution `device`
        when provided. Returns `None` if paged out, uninitialized, or on the wrong device.
        """
        expected = device if isinstance(device, torch.device) else (None if device is None else torch.device(device))
        if expected is not None and expected.type == "cuda" and expected.index is None:
            expected = torch.device("cuda", torch.cuda.current_device())
        if self.storage is not None and name in self.storage:
            slot = self.storage[name]
            tensor = getattr(slot, "_v_weight", None)
            if tensor is not None:
                # Writable VBAR pageout / set_dirty clears _v_signature while retaining _v_weight.
                if (hasattr(slot, "_v") or getattr(slot, "comfy_cast_weights", False)) and getattr(slot, "_v_signature", None) is None:
                    return None
            elif not getattr(slot, "comfy_cast_weights", False):
                tensor = getattr(slot, "weight", None)
            else:
                return None
        else:
            tensor = getattr(self, name, None)
        if tensor is None or tensor.device.type == "meta":
            return None
        if expected is not None:
            tdev = tensor.device
            if tdev.type == "cuda" and tdev.index is None:
                tdev = torch.device("cuda", torch.cuda.current_device())
            if tdev != expected:
                return None
        return tensor

    def state_tensors(self):
        return {"key": (self, "key"), "value": (self, "value")}

    def checkpoint_state(self):
        return {"index": self.index}

    def restore_state(self, state):
        self.index = state["index"]

    @contextlib.contextmanager
    def cast(self, device):
        if self.storage is None:
            yield
            return
        fields = self.state_tensors()
        originals = {key: getattr(owner, name) for key, (owner, name) in fields.items()}
        with contextlib.ExitStack() as stack:
            try:
                for key, (owner, name) in fields.items():
                    value, _ = stack.enter_context(self.storage[key].access(device))
                    setattr(owner, name, value)
                yield
            finally:
                for key, (owner, name) in fields.items():
                    setattr(owner, name, originals[key])

    def prepare(self, num_tokens):
        self.position.copy_(self.seqlen)
        self.seqlen.add_(num_tokens)

    def advance(self, num_tokens):
        self.index += num_tokens

    def rollback(self, discard=1):
        # drop the rejected verify tail; stale slots and bias are overwritten by the next write/prepare
        self.index -= discard

def _kv_tensor_layout_supported(t, rows):
    """Return True iff `t` is a 4D KV tensor with packed per-(batch, head) `rows` storage."""
    return (
        t.ndim == 4
        and rows >= 0
        and t.shape[2] >= rows
        and t.stride(0) >= 0
        and t.stride(1) >= 0
        and t.stride(3) == 1
        and (rows <= 1 or t.stride(2) == t.shape[3])
    )


def _kv_pair_layout_supported(key, value, rows):
    return (
        _kv_tensor_layout_supported(key, rows)
        and _kv_tensor_layout_supported(value, rows)
        and key.shape[3] * key.element_size() == value.shape[3] * value.element_size()
    )


def _kv_head_regions(key, value, row_bytes, rows=None):
    """Compute per-(batch, head) KV byte addresses via integer strides (0 tensor view allocations)."""
    if key.ndim != 4 or value.ndim != 4:
        return None
    row_count = key.shape[2] if rows is None else rows
    if not _kv_pair_layout_supported(key, value, row_count):
        return None
    if row_bytes < 0 or row_bytes > row_count * key.shape[3] * key.element_size():
        return None
    regions = []
    for t in (key, value):
        base = t.data_ptr()
        elem = t.element_size()
        s0 = t.stride(0) * elem
        s1 = t.stride(1) * elem
        n0, n1 = t.shape[0], t.shape[1]
        for b in range(n0):
            b_off = base + b * s0
            for h in range(n1):
                regions.append((b_off + h * s1, row_bytes))
    return regions


@dataclass
class FixedKVState(FixedKV):
    tracker: dict = None

    def set_verification_tree(self, tree):
        self.tracker["tree"] = tree

    def restore_state(self, state):
        super().restore_state(state)
        self.tracker["step"] = None

    def prepare(self, num_tokens):
        tree = self.tracker["tree"]
        if self.tracker["step"] == (self.index, num_tokens, tree):
            return
        self.tracker["step"] = (self.index, num_tokens, tree)
        torch.arange(self.index, self.index + self.position.shape[0], out=self.position)
        # A tree verify attends the committed prefix, then folds in its own rows.
        self.seqlen.fill_(self.index if tree is not None else self._attention_length(num_tokens))

    def _attention_length(self, num_tokens):
        return self.index + num_tokens

    def commit_path(self, base, path):
        # the accepted tree rows path[1:] become tokens base + 1, ...; a row never sits above its
        # depth, so ascending copies never clobber a later source. Modulo for a circular window.
        for k, r in enumerate(path[1:], 1):
            if r != k:
                dst, src = (base + k) % self.key.shape[2], (base + r) % self.key.shape[2]
                self.key[:, :, dst] = self.key[:, :, src]
                self.value[:, :, dst] = self.value[:, :, src]

    @staticmethod
    def shared(batch, device):
        # all layers advance in lockstep, so the caches share one position/seqlen/tracker
        position = torch.empty((SPEC_ROWS,), device=device, dtype=torch.int64)
        seqlen = torch.empty((batch,), device=device, dtype=torch.int32)
        return position, seqlen, {"step": -1, "tree": None}


class FixedKVCache(FixedKVState):
    # [B, kv heads, capacity, D] storage with shared decode position state.
    # the GQA decode kernel credits the prefetch ring for the live rows of each (batch, kv head)
    prefetch_credit = "kv"

    def prefetch_region_state(self, seq_len, device=None):
        """O(1) KV descriptor metadata `(key_ptr, val_ptr, num_regions, row_bytes, strides, meta)`."""
        key = self._live_tensor("key", device=device)
        value = self._live_tensor("value", device=device)
        if key is None or value is None or key.ndim != 4 or value.ndim != 4:
            return None
        tree = self.tracker["tree"]
        rows = self.index if tree is not None and seq_len == tree.rows else self.index + seq_len
        rows = min(rows, key.shape[2])
        if not _kv_pair_layout_supported(key, value, rows):
            return None
        row_bytes = rows * key.shape[-1] * key.element_size()
        nreg = key.shape[0] * key.shape[1] + value.shape[0] * value.shape[1]
        return (
            key.data_ptr(), value.data_ptr(), nreg, row_bytes,
            (key.stride(), value.stride()),
            (key.shape, value.shape, key.dtype, value.dtype),
        )

    def prefetch_regions(self, seq_len, device=None):
        key = self._live_tensor("key", device=device)
        value = self._live_tensor("value", device=device)
        if key is None or value is None or key.ndim != 4 or value.ndim != 4:
            return None
        tree = self.tracker["tree"]
        rows = self.index if tree is not None and seq_len == tree.rows else self.index + seq_len
        rows = min(rows, key.shape[2])
        row_bytes = rows * key.shape[-1] * key.element_size()
        return _kv_head_regions(key, value, row_bytes, rows=rows)

    @classmethod
    def zeros(cls, batch, kv_heads, capacity, head_dim, device, dtype, shared):
        # zero-init: decode attends full capacity with masked tails, 0*0 stays finite
        key = torch.zeros((batch, kv_heads, capacity, head_dim), device=device, dtype=dtype)
        return cls(key, torch.zeros_like(key), 0, *shared)

    def append(self, xk, xv):
        seq = xk.shape[2]
        self.key[:, :, self.index:self.index + seq] = xk
        self.value[:, :, self.index:self.index + seq] = xv
        return self.key[:, :, :self.index + seq], self.value[:, :, :self.index + seq]

    def write(self, xk, xv):
        # CUDA-graphable: device-side write position
        position = self.position[:xk.shape[2]]
        self.key.index_copy_(2, position, xk)
        self.value.index_copy_(2, position, xv)

    def can_write_in_place(self, seq_len):
        return self.index + seq_len <= self.key.shape[2]

    def attend(self, xq, xk, xv):
        tree = self.tracker["tree"]
        if tree is not None:
            # every row attends the committed prefix, then its ancestors and itself through the log-sum-exp
            out, lse = comfy_kitchen.flash_attention_decode_gqa(xq, self.key, self.value, self.seqlen, return_lse=True, causal=False)
            return comfy_kitchen.flash_attention_decode_tree_merge(out, lse, xq, xk, xv, tree.mask, torch.empty_like(out))
        return comfy_kitchen.flash_attention_decode_gqa(xq, self.key, self.value, self.seqlen)

    def _mask_visible(self, seq):
        # [B, 1, seq, capacity] visibility for generic attention over the
        # whole cache: a chain row sees slots up to its own, a tree row the prefix plus its ancestors and itself
        slots = self.tracker.get("slots")
        if slots is None:
            slots = torch.arange(self.key.shape[2], device=self.position.device)
        rel = slots - self.seqlen.view(-1, 1, 1, 1)
        tree = self.tracker["tree"]
        if tree is not None:
            visible = (rel < 0) | ((rel < seq) & ((tree.mask.view(seq, 1) >> rel.clamp(0, seq - 1)) & 1).bool())
        else:
            visible = rel < torch.arange(1 - seq, 1, device=self.position.device).view(seq, 1)
        return visible

    def mask(self, seq, out=None):
        visible = self._mask_visible(seq)
        if out is None:
            out = torch.empty(visible.shape, device=self.position.device, dtype=self.key.dtype)
        return out.zero_().masked_fill_(~visible, float("-inf"))

    def prepare_mask(self, seq, dtype):
        # Eager preparation keeps one stable mask per geometry/width for graphed layers.
        t = self.tracker
        previous = t.get("mask_step")
        if previous is not None and previous[0] is t["step"] and previous[1] == dtype:
            return
        masks = t.setdefault("masks", {})
        key = (seq, dtype)
        if "slots" not in t or key not in masks:
            with comfy.model_prefetch.pause_malloc_graph():
                if "slots" not in t:
                    t["slots"] = torch.arange(self.key.shape[2], device=self.position.device)
                if key not in masks:
                    masks[key] = torch.empty((self.seqlen.shape[0], 1, seq, self.key.shape[2]), device=self.position.device, dtype=dtype)
        self.mask(seq, out=masks[key])
        t["mask_step"] = (t["step"], dtype)

    def get_mask(self, seq, dtype):
        return self.tracker["masks"][(seq, dtype)]


class Int8FixedKVCache(FixedKVState):
    # INT8 prefix with a bounded BF16 window for page updates and speculative commits.
    def state_tensors(self):
        return {**super().state_tensors(), **{"packed_" + name: (self.packed, name) for name in ("key", "value", "key_scale", "value_scale")}}

    @classmethod
    def zeros(cls, batch, kv_heads, capacity, head_dim, device, dtype, shared):
        packed = Int8DecodeCache(batch, kv_heads, capacity, device)
        # Two pages may be refreshed after a rollback while new rows enter the next page.
        window = min(capacity, 3 * packed.key.shape[3])
        key = torch.zeros((batch, kv_heads, window, head_dim), device=device, dtype=dtype)
        cache = cls(key, torch.zeros_like(key), 0, *shared)
        cache.packed = packed
        cache.chain_mask = torch.tensor([(1 << (r + 1)) - 1 for r in range(SPEC_ROWS)], dtype=torch.int32, device=cache.position.device)
        return cache

    def append(self, xk, xv):
        # Prefill attends its original tensors; only the quantized prefix survives it.
        seq = xk.shape[2]
        length = torch.full_like(self.position[:1], seq)
        self.packed.update(xk.contiguous(), xv.contiguous(), length, initialize=True)
        start = max(0, seq - self.key.shape[2])
        slots = torch.arange(start, seq, device=xk.device).remainder(self.key.shape[2])
        self.key.index_copy_(2, slots, xk[:, :, start:])
        self.value.index_copy_(2, slots, xv[:, :, start:])
        return xk, xv

    def write(self, xk, xv):
        position = self.position[:xk.shape[2]].remainder(self.key.shape[2])
        self.key.index_copy_(2, position, xk)
        self.value.index_copy_(2, position, xv)

    def attend(self, xq, xk, xv):
        seq = xq.shape[2]
        length = self.position[:1]
        self.packed.update(self.key, self.value, length)
        out, lse = self.packed.attend(xq, length)
        tree = self.tracker["tree"]
        mask = tree.mask if tree is not None else self.chain_mask[:seq]
        return comfy_kitchen.flash_attention_decode_tree_merge(out, lse, xq, xk, xv, mask, torch.empty_like(out))

class KVCacheModel(nn.Module):
    comfy_writable = True

    def __init__(self, caches, extra_caches=()):
        super().__init__()
        self.caches = caches
        self.extra_caches = list(extra_caches)
        self.layers = nn.ModuleList()
        for cache in self.caches + self.extra_caches:
            layer = nn.ModuleDict({key: comfy.ops.WritableWeight(getattr(owner, name).shape, getattr(owner, name).dtype)
                                  for key, (owner, name) in cache.state_tensors().items()})
            self.layers.append(layer)
            cache.storage = layer

    def get_dynamic_vram__units(self):
        return self.layers, []

    def load(self, state, device):
        model = state.load(self, device)
        model.caches, model.extra_caches = self.caches, self.extra_caches
        for cache, layer in zip(model.caches + model.extra_caches, model.layers, strict=True):
            cache.storage = layer
        return model

    def checkpoint_state(self):
        return [cache.checkpoint_state() for cache in self.caches + self.extra_caches]

    def restore_state(self, state):
        for cache, saved in zip(self.caches + self.extra_caches, state, strict=True):
            cache.restore_state(saved)

    def set_verification_tree(self, tree):
        for cache in self.caches:
            cache.set_verification_tree(tree)

@dataclass
class Llama2Config:
    vocab_size: int = 128320
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = None
    k_norm = None
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False

@dataclass
class Mistral3Small24BConfig:
    vocab_size: int = 131072
    hidden_size: int = 5120
    intermediate_size: int = 32768
    num_hidden_layers: int = 40
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = None
    k_norm = None
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False

@dataclass
class Ministral3_3BConfig:
    vocab_size: int = 131072
    hidden_size: int = 3072
    intermediate_size: int = 9216
    num_hidden_layers: int = 26
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = None
    k_norm = None
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [2]

@dataclass
class Qwen25_3BConfig:
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 11008
    num_hidden_layers: int = 36
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    max_position_embeddings: int = 128000
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = True
    rope_dims = None
    q_norm = None
    k_norm = None
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False

@dataclass
class Qwen3_06BConfig:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [151643, 151645]

@dataclass
class Qwen3_06B_ACE15_Config:
    vocab_size: int = 151669
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [151643, 151645]

@dataclass
class Qwen3_2B_ACE15_lm_Config:
    vocab_size: int = 217204
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [151643, 151645]

@dataclass
class Qwen3_4B_ACE15_lm_Config:
    vocab_size: int = 217204
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [151643, 151645]

@dataclass
class Qwen3_4BConfig:
    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [151643, 151645]

@dataclass
class Qwen3_8BConfig:
    vocab_size: int = 151936
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = True
    fixed_kv: bool = False
    merged_qkv: bool = False
    merged_mlp: bool = False
    stop_tokens = [151643, 151645]

@dataclass
class Qwen3VL_8BConfig(Qwen3_8BConfig):
    max_position_embeddings: int = 262144
    rope_theta: float = 5000000.0
    rope_dims = [24, 20, 20]
    interleaved_mrope = True
    fixed_kv: bool = True
    graph_dynamic_vbar_blocks = True
    prefetch_dynamic_vbars = True

@dataclass
class Qwen3VL_4BConfig(Qwen3VL_8BConfig):
    hidden_size: int = 2560
    intermediate_size: int = 9728
    lm_head: bool = False  # 4B ties word embeddings

@dataclass
class Qwen3VL_2BConfig(Qwen3VL_8BConfig):
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    lm_head: bool = False  # 2B ties word embeddings

@dataclass
class Qwen3VL_32BConfig(Qwen3VL_8BConfig):
    # MiniMax H3 conditioning checkpoint: truncated to the first 50 of 64 layers,
    # consumed as the unnormalized hidden state after layer 50 (no final norm, no lm_head)
    hidden_size: int = 5120
    intermediate_size: int = 25600
    num_hidden_layers: int = 50
    num_attention_heads: int = 64
    lm_head: bool = False
    final_norm: bool = False

@dataclass
class Ovis25_2BConfig:
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [151643, 151645]

@dataclass
class Qwen25_7BVLI_Config:
    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    max_position_embeddings: int = 128000
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = True
    rope_dims = [16, 24, 24]
    q_norm = None
    k_norm = None
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False

@dataclass
class Gemma2_2B_Config:
    vocab_size: int = 256000
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 26
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    transformer_type: str = "gemma2"
    head_dim = 256
    rms_norm_add = True
    mlp_activation = "gelu_pytorch_tanh"
    qkv_bias = False
    rope_dims = None
    q_norm = None
    k_norm = None
    sliding_attention = None
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [1]

@dataclass
class Gemma3_4B_Config:
    vocab_size: int = 262208
    hidden_size: int = 2560
    intermediate_size: int = 10240
    num_hidden_layers: int = 34
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    rope_theta = [1000000.0, 10000.0]
    transformer_type: str = "gemma3"
    head_dim = 256
    rms_norm_add = True
    mlp_activation = "gelu_pytorch_tanh"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    sliding_attention = [1024, 1024, 1024, 1024, 1024, False]
    rope_scale = [8.0, 1.0]
    final_norm: bool = True
    lm_head: bool = False
    stop_tokens = [1, 106]

GEMMA3_VISION_CONFIG = {"num_channels": 3, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "image_size": 896, "intermediate_size": 4304, "model_type": "siglip_vision_model", "num_attention_heads": 16, "num_hidden_layers": 27, "patch_size": 14}

@dataclass
class Gemma3_4B_Vision_Config(Gemma3_4B_Config):
    vision_config = GEMMA3_VISION_CONFIG
    mm_tokens_per_image = 256

@dataclass
class Gemma3_12B_Config:
    vocab_size: int = 262208
    hidden_size: int = 3840
    intermediate_size: int = 15360
    num_hidden_layers: int = 48
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    rope_theta = [1000000.0, 10000.0]
    transformer_type: str = "gemma3"
    head_dim = 256
    rms_norm_add = True
    mlp_activation = "gelu_pytorch_tanh"
    qkv_bias = False
    rope_dims = None
    q_norm = "gemma3"
    k_norm = "gemma3"
    sliding_attention = [1024, 1024, 1024, 1024, 1024, False]
    rope_scale = [8.0, 1.0]
    final_norm: bool = True
    lm_head: bool = False
    vision_config = GEMMA3_VISION_CONFIG
    mm_tokens_per_image = 256
    stop_tokens = [1, 106]

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, add=False, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim, device=device, dtype=dtype))
        self.add = add

    def scale(self):
        return self.weight + 1.0 if self.add else self.weight

    def forward(self, x: torch.Tensor):
        return comfy.ldm.common_dit.rms_norm(x, self.scale(), self.eps)



def precompute_freqs_cis(head_dim, position_ids, theta, rope_scale=None, rope_dims=None, device=None, interleaved_mrope=False):
    if not isinstance(theta, list):
        theta = [theta]

    out = []
    for index, t in enumerate(theta):
        theta_numerator = torch.arange(0, head_dim, 2, device=device).float()
        inv_freq = 1.0 / (t ** (theta_numerator / head_dim))

        if rope_scale is not None:
            if isinstance(rope_scale, list):
                inv_freq /= rope_scale[index]
            else:
                inv_freq /= rope_scale

        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        if rope_dims is not None and position_ids.shape[0] > 1 and interleaved_mrope:
            # Qwen3-VL interleaved MRoPE: T-freqs by default, H/W replace every 3rd dim.
            freqs_inter = freqs[0].clone()
            for axis_idx, offset in ((1, 1), (2, 2)):
                length = rope_dims[axis_idx] * 3
                idx = slice(offset, length, 3)
                freqs_inter[..., idx] = freqs[axis_idx, ..., idx]
            emb = torch.cat((freqs_inter, freqs_inter), dim=-1)
            cos = emb.cos().unsqueeze(0)
            sin = emb.sin().unsqueeze(0)
        else:
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
            if rope_dims is not None and position_ids.shape[0] > 1:
                mrope_section = rope_dims * 2
                cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(0)
                sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(0)
            else:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
        sin_split = sin.shape[-1] // 2
        out.append((cos, sin[..., : sin_split], -sin[..., sin_split :]))

    if len(out) == 1:
        return out[0]

    return out

def moe_experts_forward(x, topk_idx, topk_weight, num_experts, gate_up_proj, down_proj, activation):
    num_tokens, top_k = topk_idx.shape
    # group the (token, slot) assignments by expert: one host sync per call instead of two per expert
    order = torch.argsort(topk_idx.reshape(-1))
    counts = torch.bincount(topk_idx.reshape(-1), minlength=num_experts).tolist()
    sorted_x = x[order // top_k]
    weight = topk_weight.reshape(-1)[order].unsqueeze(1)
    sorted_out = torch.empty_like(sorted_x)

    start = 0
    with gate_up_proj.bank_resident(x) as gate_up_bank, down_proj.bank_resident(x) as down_bank:
        for expert_idx, n in enumerate(counts):
            if n == 0:
                continue
            gated = activation(gate_up_bank.expert_linear(sorted_x[start:start + n], expert_idx))
            sorted_out[start:start + n] = (down_bank.expert_linear(gated, expert_idx) * weight[start:start + n]).to(sorted_out.dtype)
            start += n

    out = torch.empty_like(sorted_out)
    out[order] = sorted_out
    return out.view(num_tokens, top_k, -1).sum(dim=1)


def rope_matrix(freqs_cis):
    if torch.is_tensor(freqs_cis):
        return freqs_cis
    cos, sin, neg_sin = freqs_cis
    half = sin.shape[-1]
    matrix = torch.stack((cos[..., :half], neg_sin, sin, cos[..., half:]), dim=-1)
    return matrix.reshape(*matrix.shape[:-1], 2, 2)


def apply_rope(xq, xk, freqs_cis):
    matrix = rope_matrix(freqs_cis)
    if matrix.ndim == 5:
        matrix = matrix.unsqueeze(0)

    q_ndim, k_ndim = xq.ndim, xk.ndim
    if q_ndim == 3:
        xq = xq.unsqueeze(0)
    if k_ndim == 3:
        xk = xk.unsqueeze(0)

    xq, xk = comfy_kitchen.apply_rope_split_half(xq, xk, matrix)
    if q_ndim == 3:
        xq = xq.squeeze(0)
    if k_ndim == 3:
        xk = xk.squeeze(0)
    return xq, xk


class Attention(nn.Module):
    def __init__(self, config: Llama2Config, device=None, dtype=None, ops: Any = None):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.head_dim = config.head_dim
        self.inner_size = self.num_heads * self.head_dim

        ops = ops or nn
        self.kv_size = self.num_kv_heads * self.head_dim
        self.merged_qkv = getattr(config, "merged_qkv", False)
        if self.merged_qkv:
            self.qkv_proj = ops.Linear(config.hidden_size, self.inner_size + self.kv_size * 2, bias=config.qkv_bias, device=device, dtype=dtype)
        else:
            self.q_proj = ops.Linear(config.hidden_size, self.inner_size, bias=config.qkv_bias, device=device, dtype=dtype)
            self.k_proj = ops.Linear(config.hidden_size, self.kv_size, bias=config.qkv_bias, device=device, dtype=dtype)
            self.v_proj = ops.Linear(config.hidden_size, self.kv_size, bias=config.qkv_bias, device=device, dtype=dtype)
            self.combined_qkv = comfy.ops.CombinedLinear((self.q_proj, self.k_proj, self.v_proj))
        self.o_proj = ops.Linear(self.inner_size, config.hidden_size, bias=False, device=device, dtype=dtype)

        self.q_norm = None
        self.k_norm = None

        if config.q_norm == "gemma3":
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)
        if config.k_norm == "gemma3":
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
        optimized_attention=None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sliding_window: Optional[int] = None,
    ):
        batch_size, seq_length, _ = hidden_states.shape

        if self.merged_qkv:
            xq, xk, xv = self.qkv_proj(hidden_states).split((self.inner_size, self.kv_size, self.kv_size), dim=-1)
        else:
            qkv = self.combined_qkv.forward(hidden_states)
            if qkv is NotImplemented:
                xq = self.q_proj(hidden_states)
                xk = self.k_proj(hidden_states)
                xv = self.v_proj(hidden_states)
            else:
                xq, xk, xv = qkv.split((self.inner_size, self.kv_size, self.kv_size), dim=-1)

        xq = xq.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        xk = xk.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        xv = xv.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            xq = self.q_norm(xq)
        if self.k_norm is not None:
            xk = self.k_norm(xk)

        xq, xk = apply_rope(xq, xk, freqs_cis=freqs_cis)

        fixed_cache = past_key_value if isinstance(past_key_value, FixedKV) else None
        if fixed_cache is not None:
            xq = xq.transpose(1, 2)
            xk = xk.transpose(1, 2)
            xv = xv.transpose(1, 2)
            if seq_length == 1 and fixed_cache.index > 0:
                # CUDA-graphable decode path.
                position = fixed_cache.position.view(batch_size, 1, 1, 1).expand_as(xk)
                fixed_cache.key.scatter_(1, position, xk)
                fixed_cache.value.scatter_(1, position, xv)
                output = comfy_kitchen.flash_attention_decode(xq, fixed_cache.key, fixed_cache.value, fixed_cache.seqlen)
                return self.o_proj(output.view(batch_size, seq_length, self.inner_size)), fixed_cache

            if attention_mask is None or attention_mask.ndim < 4:
                fixed_cache.key[:, :seq_length].copy_(xk)
                fixed_cache.value[:, :seq_length].copy_(xv)
            else:
                valid = attention_mask[:, 0, -1, -seq_length:] == 0
                indices = torch.arange(seq_length, device=xk.device).expand(batch_size, -1)
                indices = indices.masked_fill(~valid, seq_length).sort(dim=1).values.clamp_max_(seq_length - 1)
                indices = indices.view(batch_size, seq_length, 1, 1).expand_as(xk)
                fixed_cache.key[:, :seq_length].copy_(xk.gather(1, indices))
                fixed_cache.value[:, :seq_length].copy_(xv.gather(1, indices))
                fixed_cache.seqlen.copy_(valid.sum(dim=1))

            xq = xq.transpose(1, 2)
            xk = xk.transpose(1, 2)
            xv = xv.transpose(1, 2)

        present_key_value = fixed_cache
        if fixed_cache is None and past_key_value is not None:
            index = 0
            num_tokens = xk.shape[2]
            if len(past_key_value) > 0:
                past_key, past_value, index = past_key_value
                if past_key.shape[2] >= (index + num_tokens):
                    past_key[:, :, index:index + xk.shape[2]] = xk
                    past_value[:, :, index:index + xv.shape[2]] = xv
                    xk = past_key[:, :, :index + xk.shape[2]]
                    xv = past_value[:, :, :index + xv.shape[2]]
                    present_key_value = (past_key, past_value, index + num_tokens)
                else:
                    xk = torch.cat((past_key[:, :, :index], xk), dim=2)
                    xv = torch.cat((past_value[:, :, :index], xv), dim=2)
                    present_key_value = (xk, xv, index + num_tokens)
            else:
                present_key_value = (xk, xv, index + num_tokens)

            if sliding_window is not None and xk.shape[2] > sliding_window and seq_length == 1:
                xk = xk[:, :, -sliding_window:]
                xv = xv[:, :, -sliding_window:]
                attention_mask = attention_mask[..., -sliding_window:] if attention_mask is not None else None

        gqa_kwargs = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
        output = optimized_attention(xq, xk, xv, self.num_heads, mask=attention_mask, skip_reshape=True, **gqa_kwargs)
        return self.o_proj(output), present_key_value

class MLP(nn.Module):
    def __init__(self, config: Llama2Config, device=None, dtype=None, ops: Any = None, intermediate_size=None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.merged_mlp = getattr(config, "merged_mlp", False)
        if self.merged_mlp:
            self.gate_up_proj = ops.Linear(config.hidden_size, intermediate_size * 2, bias=False, device=device, dtype=dtype)
        else:
            self.gate_proj = ops.Linear(config.hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
            self.up_proj = ops.Linear(config.hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
            self.combined_gate_up = comfy.ops.CombinedLinear((self.gate_proj, self.up_proj))
        self.down_proj = ops.Linear(intermediate_size, config.hidden_size, bias=False, device=device, dtype=dtype)
        if config.mlp_activation == "silu":
            self.activation = torch.nn.functional.silu
            self.merged_input_act = "swiglu"
        elif config.mlp_activation == "gelu_pytorch_tanh":
            self.activation = lambda a: torch.nn.functional.gelu(a, approximate="tanh")
            self.merged_input_act = None

    def forward(self, x, norm=None):
        if not self.merged_mlp and norm is None:
            shared_gu = comfy.ops.g32_linear_group_forward(x, (self.gate_proj, self.up_proj))
            if shared_gu is not None:
                gate_out, up_out = shared_gu
                return self.down_proj(self.activation(gate_out) * up_out)
        # norm: the block's pre-norm, folded into the merged projection's input quantizer where supported
        gate_up = self.gate_up_proj if self.merged_mlp else self.combined_gate_up
        if norm is not None:
            combined = comfy.ops.linear_input_act(gate_up, x, "rms_norm", norm.scale(), norm.eps)
        else:
            combined = comfy.ops.linear_input_act(gate_up, x, None)
        if combined is not NotImplemented:
            if self.merged_input_act is not None:
                return comfy.ops.linear_input_act(self.down_proj, combined, self.merged_input_act)
            gate, up = combined.chunk(2, dim=-1)
            return self.down_proj(self.activation(gate) * up)
        if norm is not None:
            x = norm(x)
        return self.down_proj(self.activation(self.gate_proj(x)) * self.up_proj(x))

class TransformerBlock(nn.Module):
    def __init__(self, config: Llama2Config, index, device=None, dtype=None, ops: Any = None):
        super().__init__()
        self.self_attn = Attention(config, device=device, dtype=dtype, ops=ops)
        self.mlp = MLP(config, device=device, dtype=dtype, ops=ops)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
        optimized_attention=None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        output = x
        # Self Attention
        residual = x
        x = self.input_layernorm(x)
        x, present_key_value = self.self_attn(
            hidden_states=x,
            attention_mask=attention_mask,
            freqs_cis=freqs_cis,
            optimized_attention=optimized_attention,
            past_key_value=past_key_value,
        )
        x = residual + x

        # MLP
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = torch.add(residual, x, out=output)

        return x, present_key_value

class TransformerBlockGemma2(nn.Module):
    def __init__(self, config: Llama2Config, index, device=None, dtype=None, ops: Any = None):
        super().__init__()
        self.self_attn = Attention(config, device=device, dtype=dtype, ops=ops)
        self.mlp = MLP(config, device=device, dtype=dtype, ops=ops)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)

        if config.sliding_attention is not None:
            self.sliding_attention = config.sliding_attention[index % len(config.sliding_attention)]
        else:
            self.sliding_attention = False

        self.transformer_type = config.transformer_type

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
        optimized_attention=None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        output = x
        sliding_window = None
        if self.transformer_type == 'gemma3':
            if self.sliding_attention:
                sliding_window = self.sliding_attention
                if x.shape[1] > self.sliding_attention:
                    sliding_mask = torch.full((x.shape[1], x.shape[1]), torch.finfo(x.dtype).min, device=x.device, dtype=x.dtype)
                    sliding_mask.tril_(diagonal=-self.sliding_attention)
                    if attention_mask is not None:
                        attention_mask = attention_mask + sliding_mask
                    else:
                        attention_mask = sliding_mask
                freqs_cis = freqs_cis[1]
            else:
                freqs_cis = freqs_cis[0]

        # Self Attention
        residual = x
        x = self.input_layernorm(x)
        x, present_key_value = self.self_attn(
            hidden_states=x,
            attention_mask=attention_mask,
            freqs_cis=freqs_cis,
            optimized_attention=optimized_attention,
            past_key_value=past_key_value,
            sliding_window=sliding_window,
        )

        x = self.post_attention_layernorm(x)
        x = residual + x

        # MLP
        residual = x
        x = self.pre_feedforward_layernorm(x)
        x = self.mlp(x)
        x = self.post_feedforward_layernorm(x)
        x = torch.add(residual, x, out=output)

        return x, present_key_value

def _make_scaled_embedding(ops, vocab_size, hidden_size, scale, device, dtype):
    class ScaledEmbedding(ops.Embedding):
        def forward(self, input_ids, out_dtype=None):
            return super().forward(input_ids, out_dtype=out_dtype) * scale

        def host_rows(self, input_ids, out_dtype=None):
            return super().host_rows(input_ids, out_dtype=out_dtype) * scale
    return ScaledEmbedding(vocab_size, hidden_size, device=device, dtype=dtype)


class Llama2_(nn.Module):
    fixed_kv = False
    graph_dynamic_vbar_blocks = False

    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.config = config
        self.fixed_kv = getattr(config, "fixed_kv", False)
        self.graph_dynamic_vbar_blocks = getattr(config, "graph_dynamic_vbar_blocks", False)
        self.prefetch_dynamic_vbars = getattr(config, "prefetch_dynamic_vbars", False)
        self.vocab_size = config.vocab_size

        if self.config.transformer_type == "gemma2" or self.config.transformer_type == "gemma3":
            transformer = TransformerBlockGemma2
            self.embed_tokens = _make_scaled_embedding(ops, config.vocab_size, config.hidden_size, config.hidden_size ** 0.5, device, dtype)
        else:
            transformer = TransformerBlock
            self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)

        self.layers = nn.ModuleList([
            transformer(config, index=i, device=device, dtype=dtype, ops=ops)
            for i in range(config.num_hidden_layers)
        ])

        if config.final_norm:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)
        else:
            self.norm = None

        if config.lm_head:
            self.lm_head = ops.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

    def get_dynamic_vram__units(self):
        return (list(self.layers), []) if self.graph_dynamic_vbar_blocks else ([], [])

    def get_past_len(self, past_key_values):
        first = past_key_values[0]
        return first.index if isinstance(first, FixedKV) else first[2]

    def init_kv_cache(self, batch, capacity, device, dtype):
        caches = []
        flash = getattr(comfy_kitchen, "flash_attention_decode_is_available", None)
        flash_kv = self.fixed_kv and flash is not None and flash(device)
        if flash_kv:
            pos = torch.empty((batch,), device=device, dtype=torch.int64)
            seqlen = torch.zeros((batch,), device=device, dtype=torch.int32)
        for _ in range(self.config.num_hidden_layers):
            if flash_kv:
                key = torch.empty((batch, capacity, self.config.num_key_value_heads, self.config.head_dim), device=device, dtype=dtype)
                value = torch.empty_like(key)
                caches.append(FixedKV(key, value, 0, pos, seqlen))
            else:
                key = torch.empty((batch, self.config.num_key_value_heads, capacity, self.config.head_dim), device=device, dtype=dtype)
                caches.append((key, torch.empty_like(key), 0))
        return caches

    def init_decode_buffers(self, batch, device, dtype):
        hidden = torch.empty((batch, 1, self.config.hidden_size), device=device, dtype=dtype)
        positions = torch.zeros((1, 1), device=device, dtype=torch.int64)
        return hidden, rope_matrix(self.compute_freqs_cis(positions, device))

    def compute_freqs_cis(self, position_ids, device):
        return precompute_freqs_cis(self.config.head_dim,
                                    position_ids,
                                    self.config.rope_theta,
                                    self.config.rope_scale,
                                    self.config.rope_dims,
                                    interleaved_mrope=getattr(self.config, "interleaved_mrope", False),
                                    device=device)

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None, final_layer_norm_intermediate=True,
                dtype=None, position_ids=None, embeds_info=[], past_key_values=None, input_ids=None,deepstack_embeds=None, visual_pos_masks=None, decode_buffers=None, freqs_cis=None, graph_owners=None):
        if embeds is not None:
            x = embeds
        else:
            x = self.embed_tokens(x, out_dtype=dtype)

        seq_len = x.shape[1]
        past_len = 0
        if past_key_values is not None and len(past_key_values) > 0:
            past_len = self.get_past_len(past_key_values)
        fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)
        fixed_kv_decode = fixed_kv and past_len > 0 and seq_len == 1
        if fixed_kv_decode:
            attention_mask = None

        if freqs_cis is None:
            if position_ids is None:
                position_ids = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(0)
            freqs_cis = self.compute_freqs_cis(position_ids, x.device)

        mask = None
        if attention_mask is not None:
            mask = 1.0 - attention_mask.to(x.dtype).reshape((attention_mask.shape[0], 1, -1, attention_mask.shape[-1])).expand(attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1])
            mask = mask.masked_fill(mask.to(torch.bool), torch.finfo(x.dtype).min / 4)

        spec_decode = fixed_kv and any(isinstance(kv, FixedKVState) for kv in past_key_values) and 2 <= seq_len <= SPEC_ROWS and past_len > 0 and attention_mask is None
        if seq_len > 1 and not spec_decode:  # spec verify: the staircase decode bias is causal
            causal_mask = torch.empty(past_len + seq_len, past_len + seq_len, dtype=x.dtype, device=x.device).fill_(torch.finfo(x.dtype).min / 4).triu_(1)
            if mask is not None:
                mask += causal_mask
            else:
                mask = causal_mask

        optimized_attention = optimized_attention_for_device(x.device, mask=mask is not None, small_input=True)

        enable_graph = self.graph_dynamic_vbar_blocks and (fixed_kv_decode or spec_decode)
        if enable_graph:
            comfy.model_prefetch.prefetch_ring_begin(self.layers, x.device, seq_len, past_key_values)
            if decode_buffers is None:
                x = x.clone()
            else:
                hidden_buffer, rotary_buffer = decode_buffers
                hidden_buffer.copy_(x)
                x = hidden_buffer
                rotary_buffer.copy_(rope_matrix(freqs_cis))
                freqs_cis = rotary_buffer

        intermediate = None
        all_intermediate = None
        only_layers = None
        if intermediate_output is not None:
            if isinstance(intermediate_output, list):
                all_intermediate = []
                only_layers = set(intermediate_output)
            elif intermediate_output == "all":
                all_intermediate = []
                intermediate_output = None
            elif intermediate_output < 0:
                intermediate_output = len(self.layers) + intermediate_output

        prefetch_modules = [(layer, kv.storage) if kv.storage is not None else layer for layer, kv in zip(self.layers, past_key_values)] if fixed_kv else list(self.layers)
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(prefetch_modules, x.device, {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars and past_key_values is not None})
        next_key_values = list(past_key_values) if past_key_values is not None else []
        for i, layer in enumerate(self.layers):
            if all_intermediate is not None:
                if only_layers is None or (i in only_layers):
                    # Snapshots outlive the current block's allocation scope.
                    with comfy.model_prefetch.pause_malloc_graph():
                        all_intermediate.append(x.unsqueeze(1).clone())

            past_kv = None
            if past_key_values is not None:
                past_kv = past_key_values[i] if len(past_key_values) > 0 else []

            if fixed_kv and type(past_kv) is not FixedKV:
                past_kv.prepare(seq_len)

            def core():
                nonlocal x
                # Plain FixedKV shares GPU counters; prepare once, eager or graph-replayed.
                if i == 0 and type(past_kv) is FixedKV:
                    past_kv.prepare(seq_len)
                with past_kv.cast(x.device) if fixed_kv else contextlib.nullcontext():
                    output, current_kv = layer(
                        x=x,
                        attention_mask=mask,
                        freqs_cis=freqs_cis,
                        optimized_attention=optimized_attention,
                        past_key_value=past_kv,
                    )
                if enable_graph:
                    x.copy_(output)
                else:
                    x = output
                if next_key_values:
                    next_key_values[i] = current_kv

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, x.device, get_graph_owner(layer, graph_owners), x.dtype, core=core, enable_graph=enable_graph,
                malloc_scope="block"
            )
            if fixed_kv:
                next_key_values[i].advance(seq_len)

            # DeepStack: add per-layer visual features into the first len() decoder layers at image positions (Qwen3-VL)
            if deepstack_embeds is not None and i < len(deepstack_embeds):
                x[visual_pos_masks] = x[visual_pos_masks] + deepstack_embeds[i].to(x)

            if i == intermediate_output:
                intermediate = x.clone()

        comfy.model_prefetch.prefetch_queue_pop(
            prefetch_queue, x.device, None,
            malloc_scope="block"
        )
        if enable_graph:
            comfy.model_prefetch.prefetch_ring_end(x.device)

        if only_layers is not None and (i + 1) in only_layers:  # explicit layer taps read the raw last layer output
            all_intermediate.append(x.unsqueeze(1).clone())

        if self.norm is not None:
            x = self.norm(x)

        if all_intermediate is not None and only_layers is None:  # "all" follows transformers' hidden_states: the last one is normalized
            all_intermediate.append(x.unsqueeze(1).clone())

        if all_intermediate is not None:
            intermediate = torch.cat(all_intermediate, dim=1)

        if intermediate is not None and final_layer_norm_intermediate and self.norm is not None:
            intermediate = self.norm(intermediate)

        if next_key_values:
            return x, intermediate, next_key_values
        else:
            return x, intermediate


class Gemma3MultiModalProjector(torch.nn.Module):
    def __init__(self, config, dtype, device, operations):
        super().__init__()

        self.mm_input_projection_weight = nn.Parameter(
            torch.empty(config.vision_config["hidden_size"], config.hidden_size, device=device, dtype=dtype)
        )

        self.mm_soft_emb_norm = RMSNorm(config.vision_config["hidden_size"], eps=config.rms_norm_eps, add=config.rms_norm_add, device=device, dtype=dtype)

        self.patches_per_image = int(config.vision_config["image_size"] // config.vision_config["patch_size"])
        self.tokens_per_side = int(config.mm_tokens_per_image**0.5)
        self.kernel_size = self.patches_per_image // self.tokens_per_side
        self.avg_pool = nn.AvgPool2d(kernel_size=self.kernel_size, stride=self.kernel_size)

    def forward(self, vision_outputs: torch.Tensor):
        batch_size, _, seq_length = vision_outputs.shape

        reshaped_vision_outputs = vision_outputs.transpose(1, 2)
        reshaped_vision_outputs = reshaped_vision_outputs.reshape(
            batch_size, seq_length, self.patches_per_image, self.patches_per_image
        )
        reshaped_vision_outputs = reshaped_vision_outputs.contiguous()

        pooled_vision_outputs = self.avg_pool(reshaped_vision_outputs)
        pooled_vision_outputs = pooled_vision_outputs.flatten(2)
        pooled_vision_outputs = pooled_vision_outputs.transpose(1, 2)

        normed_vision_outputs = self.mm_soft_emb_norm(pooled_vision_outputs)

        projected_vision_outputs = torch.matmul(normed_vision_outputs, comfy.model_management.cast_to_device(self.mm_input_projection_weight, device=normed_vision_outputs.device, dtype=normed_vision_outputs.dtype))
        return projected_vision_outputs.type_as(vision_outputs)


class BaseLlama:
    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, embeddings):
        self.model.embed_tokens = embeddings

    def forward(self, input_ids, *args, **kwargs):
        return self.model(input_ids, *args, **kwargs)

def penalty_active(repetition_penalty, presence_penalty):
    return repetition_penalty != 1.0 or (presence_penalty is not None and presence_penalty != 0.0)


def validate_repetition_penalty(repetition_penalty):
    if isinstance(repetition_penalty, bool) or not math.isfinite(float(repetition_penalty)) or float(repetition_penalty) <= 0.0:
        raise ValueError(
            f"repetition_penalty must be a finite number > 0 (use 1.0 to disable), got {repetition_penalty!r}"
        )
    return float(repetition_penalty)


def apply_penalty(logits, repetition_penalty, presence_penalty):
    repetition_penalty = validate_repetition_penalty(repetition_penalty)
    if repetition_penalty != 1.0:
        logits = torch.where(logits < 0, logits * repetition_penalty, logits / repetition_penalty)
    if presence_penalty is not None and presence_penalty != 0.0:
        logits = logits - presence_penalty
    return logits


def generate_dtype(device):
    # the dtype generation and its multimodal preprocessing run in
    return torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32


class BaseGenerate:
    def logits(self, x):
        return self._logits(x[:, -1:])

    def _logits(self, input):
        if hasattr(self.model, "lm_head"):
            module = self.model.lm_head
        else:
            module = self.model.embed_tokens

        if not module.comfy_cast_weights:
            return torch.nn.functional.linear(input, module.weight.to(input), None)
        with comfy.ops.CastBiasWeightContext(module, input, offloadable=True) as (weight, _bias):
            return torch.nn.functional.linear(input, weight, None)

    def init_kv_cache(self, batch, max_cache_len, device, execution_dtype):
        return self.model.init_kv_cache(batch, max_cache_len, device, execution_dtype)

    def prefill(self, embeds, past_key_values, position_ids=None, intermediate_tail=None, **kwargs):
        x, intermediate, caches = self.model.forward(None, embeds=embeds, attention_mask=None, past_key_values=past_key_values, position_ids=position_ids, **kwargs)
        if intermediate is not None and intermediate_tail is not None and intermediate.shape[2] > intermediate_tail:
            intermediate = intermediate[:, :, -intermediate_tail:].clone()
        return x, intermediate, caches

    def cache_capacity(self, needed, state):
        """The cache length for a generation that needs this many tokens on top of the state's."""
        return needed

    def restore_generation_state(self, state, cache, generator):
        if "caches" in state:
            cache.restore_state(state["caches"])
        if generator is not None and "rng" in state:
            generator.set_state(torch.tensor(state["rng"], dtype=torch.uint8))

    def save_generation_state(self, state, cache, ids, generator, capacity, position):
        # pending is the last sampled token, fed at position on the next turn
        state.update(length=cache.caches[0].index, capacity=capacity, pending=ids[-1:], position=position, caches=cache.checkpoint_state(),
                     penalty_tokens=sorted(set(state.get("penalty_tokens", []) + ids)))
        if generator is not None:
            state["rng"] = generator.get_state().tolist()

    def generate(self, embeds=None, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.9, min_p=0.0, repetition_penalty=1.0, seed=42, stop_tokens=None, initial_tokens=[], execution_dtype=None, min_tokens=0, presence_penalty=0.0, initial_input_ids=None, position_ids=None, deepstack_embeds=None, visual_pos_masks=None, embeds_info=None, model_state=None):
        device = embeds.device

        if stop_tokens is None:
            stop_tokens = self.model.config.stop_tokens

        if execution_dtype is None:
            execution_dtype = generate_dtype(device)
        embeds = embeds.to(execution_dtype)

        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)

        repetition_penalty = validate_repetition_penalty(repetition_penalty)
        state = {} if model_state is None else model_state.metadata
        validate_state_fn = getattr(self, "validate_model_state_compatibility", None)
        if callable(validate_state_fn) and state:
            validate_state_fn(state, execution_dtype=execution_dtype)
        max_cache_len = self.cache_capacity(state.get("length", 0) + embeds.shape[1] + max_length, state)
        initial_tokens = state.get("penalty_tokens", initial_tokens)
        if do_sample:
            generator = torch.Generator(device=device)
            if seed is not None:
                generator.manual_seed(int(seed))
        else:
            generator = None
        cache = past_key_values = self.init_kv_cache(embeds.shape[0], max_cache_len, device, execution_dtype)
        if isinstance(cache, KVCacheModel):
            cache = cache.load(model_state, device)
            self.restore_generation_state(state, cache, generator)
            past_key_values = cache.caches

        generated_token_ids = []
        pbar = comfy.utils.ProgressBar(max_length)

        # MRoPE: prefill uses explicit 3D position_ids, decode continues from the last position
        next_pos = int(position_ids[:, -1].max()) + 1 if position_ids is not None else None

        compile_allocations = self.model.graph_dynamic_vbar_blocks and comfy.model_prefetch.malloc_graph_enabled(device)
        decode_buffers = None
        if compile_allocations and not comfy.model_management.args.disable_cuda_graphs:
            init_decode_buffers = getattr(self.model, "init_decode_buffers", None)
            if init_decode_buffers is not None:
                decode_buffers = init_decode_buffers(embeds.shape[0], device, execution_dtype)
        decode_tokens = torch.empty((embeds.shape[0], 1), dtype=torch.long, device=device)
        # Precompute decode RoPE once; MRoPE decode positions (t = h = w) index it from next_pos.
        rope = None
        if decode_buffers is not None:
            rope = rope_matrix(self.model.compute_freqs_cis(torch.arange(max_cache_len, device=device, dtype=torch.float).unsqueeze(0), device))
        penalize = penalty_active(repetition_penalty, presence_penalty)
        penalty_mask = None

        current_input_ids = initial_input_ids
        last_host_token_id = None
        accepts_host_token_id = bool(getattr(self.model, "_accepts_host_token_id", False))
        try:
            for step in tqdm(range(max_length), desc="Generating tokens"):
                if step > 0:
                    if compile_allocations:
                        comfy.model_prefetch.malloc_graph_begin(device)
                    embed = self.model.embed_tokens
                    if hasattr(embed, "_v") and embed.weight_lowvram_function is None and len(embed.weight_function) == 0 and comfy.ops.vbar_above_watermark(embed):
                        embeds = embed.host_rows(decode_tokens, out_dtype=execution_dtype)
                    else:
                        embeds = embed(decode_tokens).to(execution_dtype)
                    current_input_ids = decode_tokens if initial_input_ids is not None else None
                    position_ids = torch.tensor([[next_pos]], device=device) if next_pos is not None and rope is None else None

                # DeepStack visual features are injected on the prefill only; gemma4's forward lacks these kwargs.
                extra = {}
                if step > 0 and accepts_host_token_id and last_host_token_id is not None:
                    extra["host_token_ids"] = [last_host_token_id]
                if decode_buffers is not None:
                    extra["decode_buffers"] = decode_buffers
                    if rope is not None and step > 0:
                        pos = next_pos if next_pos is not None else self.model.get_past_len(past_key_values)
                        extra["freqs_cis"] = rope[:, :, pos:pos + 1]
                if step == 0 and deepstack_embeds is not None:
                    extra["deepstack_embeds"] = deepstack_embeds
                    extra["visual_pos_masks"] = visual_pos_masks
                if step == 0:
                    x, _, past_key_values = self.prefill(embeds, past_key_values, position_ids=position_ids, input_ids=current_input_ids, **extra, embeds_info=embeds_info)
                else:
                    x, _, past_key_values = self.model.forward(None, embeds=embeds, attention_mask=None, past_key_values=past_key_values, input_ids=current_input_ids, position_ids=position_ids, **extra, embeds_info=None)
                logits = self.logits(x)[:, -1]
                if penalty_mask is None and penalize:
                    # allocated on the (unbracketed) first step; later steps only index_fill_ it
                    penalty_mask = torch.zeros((logits.shape[-1],), dtype=torch.bool, device=device)
                    if len(initial_tokens) > 0:
                        penalty_mask.index_fill_(0, torch.tensor(initial_tokens, device=device), True)
                next_token = self.sample_token(logits, temperature, top_k, top_p, min_p, repetition_penalty, [], generator, do_sample=do_sample, presence_penalty=presence_penalty, penalty_mask=penalty_mask)

                decode_tokens.copy_(next_token)
                if penalty_mask is not None:
                    penalty_mask.index_fill_(0, decode_tokens[0], True)
                del next_token, logits, x, embeds, position_ids
                if step > 0 and compile_allocations:
                    comfy.model_prefetch.malloc_graph_end()

                token_id = decode_tokens[0].item()
                last_host_token_id = token_id
                generated_token_ids.append(token_id)
                report_generated_tokens(generated_token_ids)

                if step == 0 and hasattr(self.model.embed_tokens, "_v"):
                    # prefill's transients can evict body pages and lower the VBAR watermark: let the decode fault them back
                    vbar = self.model.embed_tokens._v[0]
                    comfy.model_management.reset_cast_buffers()
                    vbar.set_watermark(vbar.max_size)

                if step > 0 and next_pos is not None:
                    next_pos += 1
                pbar.update(1)

                if token_id in stop_tokens:
                    break
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()

        if isinstance(cache, KVCacheModel):
            self.save_generation_state(state, cache, generated_token_ids, generator, max_cache_len, cache.caches[0].index if next_pos is None else next_pos)
        return generated_token_ids

    def processed_probs(self, logits, temperature, top_k, top_p, min_p):
        # returns (probs, indices)
        if temperature != 1.0:
            logits = logits / temperature

        top_indices = None
        if top_k > 0:
            top_k = min(top_k, logits.shape[-1])
            logits, top_indices = torch.topk(logits, top_k)

        if min_p > 0.0:
            probs_before_filter = torch.nn.functional.softmax(logits, dim=-1)
            top_probs, _ = probs_before_filter.max(dim=-1, keepdim=True)
            min_threshold = min_p * top_probs
            indices_to_remove = probs_before_filter < min_threshold
            logits[indices_to_remove] = torch.finfo(logits.dtype).min

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs >= top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
            indices_to_remove.scatter_(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = torch.finfo(logits.dtype).min

        return torch.nn.functional.softmax(logits, dim=-1), top_indices

    def sample_token(self, logits, temperature, top_k, top_p, min_p, repetition_penalty, token_history, generator, do_sample=True, presence_penalty=0.0, penalty_mask=None):
        # penalty_mask [vocab] bool stands in for token_history
        if penalty_active(repetition_penalty, presence_penalty):
            if penalty_mask is not None:
                logits = torch.where(penalty_mask.unsqueeze(0), apply_penalty(logits, repetition_penalty, presence_penalty), logits)
            elif len(token_history) > 0:
                token_ids = torch.tensor(list(set(token_history)), device=logits.device)
                logits[:, token_ids] = apply_penalty(logits[:, token_ids], repetition_penalty, presence_penalty)

        if not do_sample or temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        probs, top_indices = self.processed_probs(logits, temperature, top_k, top_p, min_p)
        next_token = torch.multinomial(probs, num_samples=1, generator=generator)
        if top_indices is not None:
            return top_indices.gather(1, next_token)
        return next_token

class BaseQwen3:
    def logits(self, x):
        input = x[:, -1:]
        if self.model.config.lm_head:
            return self.model.lm_head(input)

        module = self.model.embed_tokens

        offload_stream = None
        if module.comfy_cast_weights:
            weight, _, offload_stream = comfy.ops.cast_bias_weight(module, input, offloadable=True)
        else:
            weight = self.model.embed_tokens.weight.to(x)

        x = torch.nn.functional.linear(input, weight, None)

        comfy.ops.uncast_bias_weight(module, weight, None, offload_stream)
        return x

class Llama2(BaseLlama, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Llama2Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Mistral3Small24B(BaseLlama, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Mistral3Small24BConfig(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Ministral3_3B(BaseLlama, BaseQwen3, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Ministral3_3BConfig(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen25_3B(BaseLlama, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen25_3BConfig(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen3_06B(BaseLlama, BaseQwen3, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen3_06BConfig(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen3_06B_ACE15(BaseLlama, BaseQwen3, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen3_06B_ACE15_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen3_2B_ACE15_lm(BaseLlama, BaseQwen3, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen3_2B_ACE15_lm_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen3_4B(BaseLlama, BaseQwen3, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen3_4BConfig(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen3_4B_ACE15_lm(BaseLlama, BaseQwen3, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen3_4B_ACE15_lm_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen3_8B(BaseLlama, BaseQwen3, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen3_8BConfig(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Ovis25_2B(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Ovis25_2BConfig(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Qwen25_7BVLI(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen25_7BVLI_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.visual = qwen_vl.Qwen2VLVisionTransformer(hidden_size=1280, output_hidden_size=config.hidden_size, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

        # todo: should this be tied or not?
        #self.lm_head = operations.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

    def preprocess_embed(self, embed, device):
        if embed["type"] == "image":
            image, grid = qwen_vl.process_qwen2vl_images(embed["data"])
            return self.visual(image.to(device, dtype=torch.float32), grid), grid
        return None, None

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None, final_layer_norm_intermediate=True, dtype=None, embeds_info=[]):
        grid = None
        position_ids = None
        offset = 0
        for e in embeds_info:
            if e.get("type") == "image":
                grid = e.get("extra", None)
                start = e.get("index")
                if position_ids is None:
                    position_ids = torch.ones((3, embeds.shape[1]), device=embeds.device, dtype=torch.long)
                    position_ids[:, :start] = torch.arange(0, start, device=embeds.device)
                end = e.get("size") + start
                len_max = int(grid.max()) // 2
                start_next = len_max + start
                if attention_mask is not None:
                    # Assign compact sequential positions to attended tokens only,
                    # skipping over padding so post-padding tokens aren't inflated.
                    after_mask = attention_mask[0, end:]
                    text_positions = after_mask.cumsum(0) - 1 + start_next + offset
                    position_ids[:, end:] = torch.where(after_mask.bool(), text_positions, position_ids[0, end:])
                else:
                    position_ids[:, end:] = torch.arange(start_next + offset, start_next + (embeds.shape[1] - end) + offset, device=embeds.device)
                position_ids[0, start:end] = start + offset
                max_d = int(grid[0][1]) // 2
                position_ids[1, start:end] = torch.arange(start + offset, start + max_d + offset, device=embeds.device).unsqueeze(1).repeat(1, math.ceil((end - start) / max_d)).flatten(0)[:end - start]
                max_d = int(grid[0][2]) // 2
                position_ids[2, start:end] = torch.arange(start + offset, start + max_d + offset, device=embeds.device).unsqueeze(0).repeat(math.ceil((end - start) / max_d), 1).flatten(0)[:end - start]
                offset += len_max - (end - start)

        if grid is None:
            position_ids = None

        return super().forward(x, attention_mask=attention_mask, embeds=embeds, num_tokens=num_tokens, intermediate_output=intermediate_output, final_layer_norm_intermediate=final_layer_norm_intermediate, dtype=dtype, position_ids=position_ids)

class Gemma2_2B(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Gemma2_2B_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Gemma3_4B(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Gemma3_4B_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype

class Gemma3_4B_Vision(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Gemma3_4B_Vision_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype
        self.multi_modal_projector = Gemma3MultiModalProjector(config, dtype, device, operations)
        self.vision_model = comfy.clip_model.CLIPVision(config.vision_config, dtype, device, operations)
        self.image_size = config.vision_config["image_size"]

    def preprocess_embed(self, embed, device):
        if embed["type"] == "image":
            image = comfy.clip_model.clip_preprocess(embed["data"], size=self.image_size, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], crop=True)
            return self.multi_modal_projector(self.vision_model(image.to(device, dtype=torch.float32))[0]), None
        return None, None

class Gemma3_12B(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Gemma3_12B_Config(**config_dict)
        self.num_layers = config.num_hidden_layers

        self.model = Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.multi_modal_projector = Gemma3MultiModalProjector(config, dtype, device, operations)
        self.vision_model = comfy.clip_model.CLIPVision(config.vision_config, dtype, device, operations)
        self.dtype = dtype
        self.image_size = config.vision_config["image_size"]

    def preprocess_embed(self, embed, device):
        if embed["type"] == "image":
            image = comfy.clip_model.clip_preprocess(embed["data"], size=self.image_size, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], crop=True)
            return self.multi_modal_projector(self.vision_model(image.to(device, dtype=torch.float32))[0]), None
        return None, None
