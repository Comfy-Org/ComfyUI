"""Muse Glimmer text LM with bundled DFlash2 speculative decoding."""
import contextlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy import sd1_clip
import comfy.model_prefetch
import comfy.ops
import comfy.utils
import comfy_kitchen
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from comfy.rmsnorm import rms_norm
import comfy.text_encoders.qwen_vl as qwen_vl
from comfy.text_encoders.dflash import DFLASH_MODES, DFlash, generate_dflash, resolve_generation_mode
from comfy.text_encoders.llama import (
    MLP,
    SPEC_ROWS,
    BaseGenerate,
    BaseLlama,
    FixedKV,
    FixedKVCache,
    KVCacheModel,
    apply_rope,
    generate_dtype,
    get_graph_owner,
    precompute_freqs_cis,
    rope_matrix,
)
from comfy.text_encoders.tokenizer import FastTokenizer


PREFILL_CHUNK_SIZE = 2048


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
    mlp_activation: str = "silu"
    stop_tokens: list = field(default_factory=lambda: [200001, 200008])
    pad_token_id: int = 200018


@dataclass
class MuseRingKV(FixedKVCache):
    """Sliding-window ring KV cache with exact rollback across wrap-around.

    When allocated with capacity >= window + max_verify_tokens, writing up to
    max_verify_tokens speculative positions never overwrites any valid
    historical key in [past - window + 1 .. past - 1], so rolling back any
    rejected tail preserves 100% exact KV state.
    """
    window: int = 0

    def can_write_in_place(self, seq_len):
        cap = self.key.shape[2]
        return cap >= min(self.window, cap) + seq_len - 1

    def append(self, xk, xv):
        cap = self.key.shape[2]
        seq = xk.shape[2]
        valid = min(self.index, self.window, cap)
        slots = torch.arange(self.index - valid, self.index, device=xk.device).remainder(cap)
        k = torch.cat((self.key.index_select(2, slots), xk), 2)
        v = torch.cat((self.value.index_select(2, slots), xv), 2)
        keep = min(seq, cap)
        slots = torch.arange(self.index + seq - keep, self.index + seq, device=xk.device).remainder(cap)
        self.key.index_copy_(2, slots, xk[:, :, -keep:])
        self.value.index_copy_(2, slots, xv[:, :, -keep:])
        return k, v

    def attend(self, xq, xk, xv):
        return comfy_kitchen.flash_attention_decode_gqa(
            xq, self.key, self.value, self.seqlen, window=min(self.window, self.key.shape[2]))

    def _mask_visible(self, seq):
        t = self.tracker
        cap = self.key.shape[2]
        device = self.position.device
        slots = t.get("slots")
        if slots is None:
            slots = torch.arange(cap, device=device)
        last = self.seqlen[:1] - 1
        query_pos = last - torch.arange(seq - 1, -1, -1, device=device)
        slot_pos = last - (last - slots).remainder(cap)
        visible = (
            (slot_pos[None, :] >= 0)
            & (slot_pos[None, :] <= query_pos[:, None])
            & (slot_pos[None, :] > query_pos[:, None] - self.window)
        )
        return visible.view(1, 1, seq, cap)

    def prepare(self, num_tokens):
        t = self.tracker
        previous = t["step"]
        super().prepare(num_tokens)
        if t["step"] is previous:
            return
        cap = self.key.shape[2]
        self.position.remainder_(cap)
        # DFlash's verification chain still needs the absolute ring end.
        self.seqlen.fill_(self.index + num_tokens)


def _normed_embedding(ops, config, device, dtype):
    class NormedEmbedding(ops.Embedding):
        def forward(self, input_ids, out_dtype=None):
            x = super().forward(input_ids, out_dtype=out_dtype)
            return rms_norm(x, eps=config.rms_norm_eps)

        def host_rows(self, input_ids, out_dtype=None):
            x = super().host_rows(input_ids, out_dtype=out_dtype)
            return rms_norm(x, eps=config.rms_norm_eps)
    return NormedEmbedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)


class MuseGlimmerAttention(nn.Module):
    def __init__(self, config, index, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.sliding_window = config.sliding_window if index % 4 != 3 else None
        self.comfy_attention = ComfyAttention()
        inner = config.num_attention_heads * config.head_dim
        kv = config.num_key_value_heads * config.head_dim
        self.inner = inner
        self.kv = kv
        self.q_proj = operations.Linear(config.hidden_size, inner, bias=False, device=device, dtype=dtype)
        self.k_proj = operations.Linear(config.hidden_size, kv, bias=False, device=device, dtype=dtype)
        self.v_proj = operations.Linear(config.hidden_size, kv, bias=False, device=device, dtype=dtype)
        self.gate_proj = operations.Linear(config.hidden_size, inner, bias=False, device=device, dtype=dtype)
        self.o_proj = operations.Linear(inner, config.hidden_size, bias=False, device=device, dtype=dtype)
        self.combined_qkvg = comfy.ops.CombinedLinear((self.q_proj, self.k_proj, self.v_proj, self.gate_proj))

    def normalize(self, q, k, freqs_cis):
        q = rms_norm(q, eps=self.config.rms_norm_eps) * self.config.qk_scale_factor
        k = rms_norm(k, eps=self.config.rms_norm_eps)
        if self.sliding_window is not None:
            q, k = apply_rope(q, k, freqs_cis)
        return q, k

    def attend(self, q, k, v, mask):
        attention = optimized_attention_for_device(q.device, mask=mask is not None, small_input=q.shape[2] <= SPEC_ROWS)
        q, k, v = map(AttentionTensorContainer, (q, k, v))
        return attention(
            q, k, v, self.config.num_attention_heads, mask=mask, skip_reshape=True,
            scale=self.config.head_dim ** -0.5, enable_gqa=True, preferred_attention=self.comfy_attention)

    def output(self, x, gate):
        return self.o_proj(x * gate.sigmoid())

    def forward(self, x, freqs_cis, attention_mask=None, cache=None, spec_decode=False):
        batch_size, length, _ = x.shape
        qkvg = self.combined_qkvg.forward(x)
        q, k, v, gate = (
            qkvg.split((self.inner, self.kv, self.kv, self.inner), dim=-1)
            if qkvg is not NotImplemented
            else (self.q_proj(x), self.k_proj(x), self.v_proj(x), self.gate_proj(x))
        )
        shape = (batch_size, length, -1, self.config.head_dim)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        q, k = self.normalize(q, k, freqs_cis)
        past = cache.index if cache is not None else 0

        if cache is not None and past > 0 and attention_mask is None and (length == 1 or spec_decode):
            cache.write(k, v)
            out = (cache.attend(q, k, v) if self.comfy_attention.method is None
                   else self.attend(q, cache.key, cache.value, cache.get_mask(length, x.dtype)))
            return self.output(out, gate), cache

        if cache is not None:
            k, v = cache.append(k, v)
        key_positions = torch.arange(past + length - k.shape[2], past + length, device=x.device)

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
        return self.output(self.attend(q, k, v, mask), gate), cache


class MuseGlimmerLayer(nn.Module):
    def __init__(self, config, index, device=None, dtype=None, operations=None):
        super().__init__()
        self.self_attn = MuseGlimmerAttention(config, index, device, dtype, operations)
        self.mlp = MLP(config, device=device, dtype=dtype, ops=operations)
        for name, eps in (("input_layernorm", config.rms_norm_eps), ("post_attention_layernorm", config.post_norm_eps),
                          ("pre_feedforward_layernorm", config.rms_norm_eps), ("post_feedforward_layernorm", config.post_norm_eps)):
            setattr(self, name, operations.CenteredRMSNorm(config.hidden_size, eps=eps, device=device, dtype=dtype))

    def forward(self, x, freqs_cis, attention_mask=None, cache=None, spec_decode=False):
        h, present_kv = self.self_attn(self.input_layernorm(x), freqs_cis, attention_mask, cache, spec_decode=spec_decode)
        h = self.post_attention_layernorm(h)
        x = torch.add(x, h, out=x)
        x = torch.add(x, self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x))), out=x)
        return x, present_kv


class MuseGlimmerModel(nn.Module):
    fixed_kv = True
    prefetch_dynamic_vbars = True
    graph_dynamic_vbar_blocks = True

    def __init__(self, config, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = _normed_embedding(operations, config, device, dtype)
        self.layers = nn.ModuleList([MuseGlimmerLayer(config, i, device, dtype, operations) for i in range(config.num_hidden_layers)])
        self.norm = operations.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.lm_head = operations.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

    def get_dynamic_vram__units(self):
        return (list(self.layers), []) if self.graph_dynamic_vbar_blocks else ([], [])

    def get_past_len(self, past_key_values):
        return past_key_values[0].index

    def compute_freqs_cis(self, position_ids, device):
        return precompute_freqs_cis(self.config.head_dim, position_ids, self.config.rope_theta, device=device)

    def init_decode_buffers(self, batch, device, dtype):
        hidden = torch.empty((batch, 1, self.config.hidden_size), device=device, dtype=dtype)
        positions = torch.zeros((1, 1), device=device, dtype=torch.int64)
        return hidden, rope_matrix(self.compute_freqs_cis(positions, device))

    @staticmethod
    def init_layer_caches(config, layers, batch, max_cache_len, device, execution_dtype, *, ring_extra=0):
        caches = []
        shared = {}
        for layer in layers:
            window = layer.self_attn.sliding_window
            if window:
                capacity = min(window + ring_extra, max_cache_len)
                cls = MuseRingKV
                geom = ("ring", capacity, window)
            else:
                capacity = max_cache_len
                cls = FixedKVCache
                geom = ("fixed", capacity, 0)
            if geom not in shared:
                shared[geom] = cls.shared(batch, device)
            cache = cls.zeros(batch, config.num_key_value_heads, capacity, config.head_dim, "meta", execution_dtype, shared[geom])
            if window:
                cache.window = window
            caches.append(cache)
        return caches

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                final_layer_norm_intermediate=True, dtype=None, position_ids=None, embeds_info=None,
                past_key_values=None, input_ids=None, decode_buffers=None, freqs_cis=None, graph_owners=None):
        x = self.embed_tokens(x, out_dtype=dtype) if embeds is None else embeds
        seq_len = x.shape[1]
        past_len = self.get_past_len(past_key_values) if past_key_values is not None and len(past_key_values) > 0 else 0
        fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)
        fixed_kv_decode = fixed_kv and past_len > 0 and seq_len == 1 and attention_mask is None
        spec_decode = (
            fixed_kv
            and past_len > 0
            and 2 <= seq_len <= SPEC_ROWS
            and attention_mask is None
            and all(kv.can_write_in_place(seq_len) for kv in past_key_values)
        )

        if freqs_cis is None:
            if position_ids is None:
                position_ids = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(0)
            freqs_cis = self.compute_freqs_cis(position_ids, x.device)

        enable_graph = self.graph_dynamic_vbar_blocks and (fixed_kv_decode or spec_decode)
        if enable_graph:
            if decode_buffers is None:
                x = x.clone()
                freqs_cis = rope_matrix(freqs_cis)
            else:
                hidden_buffer, rotary_buffer = decode_buffers
                hidden_buffer.copy_(x)
                x = hidden_buffer
                rotary_buffer.copy_(rope_matrix(freqs_cis))
                freqs_cis = rotary_buffer
        elif embeds is not None:
            x = x.clone()

        intermediate = None
        all_intermediate = None
        only_layers = None
        if intermediate_output is not None:
            if isinstance(intermediate_output, list):
                all_intermediate = []
                only_layers = {i % (len(self.layers) + 1) for i in intermediate_output}
            elif intermediate_output == "all":
                all_intermediate = []
                intermediate_output = None
            elif intermediate_output < 0:
                intermediate_output = len(self.layers) + intermediate_output

        prefetch_modules = (
            [(layer, kv.storage) for layer, kv in zip(self.layers, past_key_values)]
            if fixed_kv else list(self.layers)
        )
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
            prefetch_modules, x.device, {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars and past_key_values is not None}
        )

        for i, layer in enumerate(self.layers):
            if all_intermediate is not None and (only_layers is None or i in only_layers):
                with comfy.model_prefetch.pause_malloc_graph():
                    all_intermediate.append(x.unsqueeze(1).clone())

            past_kv = past_key_values[i] if past_key_values is not None else None
            if fixed_kv:
                past_kv.prepare(seq_len)
                if (spec_decode or fixed_kv_decode) and layer.self_attn.comfy_attention.method is not None:
                    past_kv.prepare_mask(seq_len, x.dtype)

            def core():
                with past_kv.cast(x.device) if fixed_kv else contextlib.nullcontext():
                    output, _ = layer(x, freqs_cis, attention_mask, past_kv, spec_decode=spec_decode)
                if output is not x:
                    x.copy_(output)

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, x.device, get_graph_owner(layer, graph_owners), x.dtype,
                core=core, enable_graph=enable_graph, malloc_scope="block",
            )
            if fixed_kv:
                past_kv.advance(seq_len)
            if i == intermediate_output:
                intermediate = x.clone()

        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")

        if all_intermediate is not None and only_layers is not None and len(self.layers) in only_layers:
            with comfy.model_prefetch.pause_malloc_graph():
                all_intermediate.append(x.unsqueeze(1).clone())

        x = self.norm(x)

        if all_intermediate is not None and only_layers is None:
            all_intermediate.append(x.unsqueeze(1).clone())
        if all_intermediate is not None:
            intermediate = torch.cat(all_intermediate, dim=1)
        if intermediate is not None and final_layer_norm_intermediate:
            intermediate = self.norm(intermediate)
        if past_key_values is not None:
            return x, intermediate, past_key_values
        return x, intermediate


# Vision


@dataclass
class MuseGlimmerVisionConfig:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 50
    num_attention_heads: int = 16
    patch_size: int = 14
    patch_temporal: int = 2
    merge_size: int = 2
    pos_emb_height: int = 32
    pos_emb_width: int = 32
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    out_hidden_size: int = 6144
    projector_hidden_size: int = 4096
    text_hidden_size: int = 6656
    rms_norm_eps: float = 1e-5
    image_token_id: int = 200092
    max_image_tokens: int = 4096
    layer_types: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = [
                "full_attention" if ((i + 1) % 4 == 0 or i == self.num_hidden_layers - 1) else "window_attention"
                for i in range(self.num_hidden_layers)
            ]


def smart_resize_muse_glimmer(height: int, width: int, patch_size: int = 28, max_tokens: int = 4096) -> tuple[int, int]:
    """Pick the integer patch grid closest to the input aspect ratio under the token cap."""
    ideal_patches_height = height / patch_size
    ideal_patches_width = width / patch_size
    ratio = ideal_patches_width / ideal_patches_height if ideal_patches_height > 0 else 1.0
    if ideal_patches_height * ideal_patches_width > max_tokens:
        ideal_patches_height = (max_tokens / ratio) ** 0.5
        ideal_patches_width = ideal_patches_height * ratio
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_patches_height), math.ceil(ideal_patches_height)],
                [math.floor(ideal_patches_width), math.ceil(ideal_patches_width)],
            )
        )
    )
    candidates = [
        (patches_height, patches_width)
        for patches_height, patches_width in candidates
        if patches_height >= 1 and patches_width >= 1 and patches_height * patches_width <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_patches_height)), max(1, round(ideal_patches_width)))]
    patches_height, patches_width = min(candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return patches_height * patch_size, patches_width * patch_size


def _resize_lanczos_uint8(chw_u8: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    if chw_u8.shape[1] == target_h and chw_u8.shape[2] == target_w:
        return chw_u8
    try:
        from torchvision.transforms.v2 import functional as tvf
        return tvf.resize(chw_u8, [target_h, target_w], interpolation=tvf.InterpolationMode.LANCZOS, antialias=True)
    except Exception:
        f = chw_u8.unsqueeze(0).float().div_(255.0)
        return (comfy.utils.lanczos(f, target_w, target_h)[0] * 255.0).round().clamp_(0, 255).to(torch.uint8)


def process_muse_glimmer_image(image: torch.Tensor, patch_size: int = 14, merge_size: int = 2,
                               patch_temporal: int = 2, max_tokens: int = 4096):
    """Preprocess a ComfyUI [B, H, W, C] or [H, W, C] image into Muse-Glimmer vision patches and grid_thw."""
    if image.ndim == 4:
        image = image[0]
    img = image[..., :3].detach().cpu()
    if img.dtype == torch.uint8:
        chw_u8 = img.permute(2, 0, 1).contiguous()
    else:
        chw_u8 = (img.float() * 255.0).round().clamp_(0, 255).to(torch.uint8).permute(2, 0, 1).contiguous()
    h, w = chw_u8.shape[1], chw_u8.shape[2]
    factor = patch_size * merge_size
    target_h, target_w = smart_resize_muse_glimmer(h, w, factor, max_tokens)
    resized = _resize_lanczos_uint8(chw_u8, target_h, target_w)
    normed = (resized.float() / 255.0 - 0.5) / 0.5
    grid_h, grid_w = target_h // patch_size, target_w // patch_size
    patches = (
        normed.view(3, grid_h, patch_size, grid_w, patch_size)
        .permute(1, 3, 0, 2, 4)
        .reshape(grid_h * grid_w, 3 * patch_size * patch_size)
    )
    if patch_temporal > 1:
        patches = patches.unsqueeze(1).expand(-1, patch_temporal, -1).reshape(grid_h * grid_w, -1).contiguous()
    else:
        patches = patches.contiguous()
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return patches, grid_thw


def _vision_rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def _bilinear_axis_taps_weights(index: torch.Tensor, size: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    src = (index.to(torch.float32) + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1.0 - distance).clamp(min=0.0) * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights


class MuseGlimmerVisionPatchEmbedder(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        in_features = config.patch_temporal * 3 * config.patch_size * config.patch_size
        self.patch_embedding = operations.Linear(in_features, config.hidden_size, bias=False, device=device, dtype=dtype)
        self.position_embedding_table = operations.Embedding(
            config.pos_emb_height * config.pos_emb_width, config.hidden_size, device=device, dtype=dtype
        )

    def _interpolated_pos_embed(self, grid_thw: torch.Tensor, device, dtype) -> torch.Tensor:
        # Match HF transformers' vectorized bilinear tap interpolation on swapped (t, w, h) grid order
        # (mode="bilinear", align_corners=False, padding="zeros", spatial_merge_size=1).
        h_t, w_t = self.config.pos_emb_height, self.config.pos_emb_width
        swapped = grid_thw[:, [0, 2, 1]].to(device=device)
        counts = swapped[:, 0] * swapped[:, 1] * swapped[:, 2]
        heights = torch.repeat_interleave(swapped[:, 1], counts)
        widths = torch.repeat_interleave(swapped[:, 2], counts)
        starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
        within = (torch.arange(counts.sum(), device=device) - starts) % (heights * widths)
        row = within // widths
        col = within % widths
        h_taps, h_weights = _bilinear_axis_taps_weights(row, heights, h_t)
        w_taps, w_weights = _bilinear_axis_taps_weights(col, widths, w_t)
        indices = (h_taps[:, :, None] * w_t + w_taps[:, None, :]).reshape(-1, 4)
        weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
        pos = (self.position_embedding_table(indices) * weights[:, :, None]).sum(dim=1)
        return pos.to(dtype=dtype)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        x = self.patch_embedding(pixel_values)
        return x + self._interpolated_pos_embed(grid_thw, x.device, x.dtype)


class MuseGlimmerVisionAttention(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.q_proj = operations.Linear(config.hidden_size, config.hidden_size, bias=True, device=device, dtype=dtype)
        self.k_proj = operations.Linear(config.hidden_size, config.hidden_size, bias=True, device=device, dtype=dtype)
        self.v_proj = operations.Linear(config.hidden_size, config.hidden_size, bias=True, device=device, dtype=dtype)
        self.proj = operations.Linear(config.hidden_size, config.hidden_size, bias=True, device=device, dtype=dtype)
        self.comfy_attention = ComfyAttention()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cu_seqlens: torch.Tensor,
                attention) -> torch.Tensor:
        seq_len, dim = x.shape
        q = self.q_proj(x).view(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(seq_len, self.num_heads, self.head_dim)

        cos_f, sin_f = cos.float(), sin.float()
        qf, kf = q.float(), k.float()
        q = (qf * cos_f + _vision_rotate_half(qf) * sin_f).to(x.dtype)
        k = (kf * cos_f + _vision_rotate_half(kf) * sin_f).to(x.dtype)

        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        if isinstance(cu_seqlens, torch.Tensor):
            starts = cu_seqlens[:-1].tolist()
            ends = cu_seqlens[1:].tolist()
            spans = zip(starts, ends)
        else:
            spans = cu_seqlens
        outs = [
            attention(
                AttentionTensorContainer(q[:, :, s:e]),
                AttentionTensorContainer(k[:, :, s:e]),
                AttentionTensorContainer(v[:, :, s:e]),
                self.num_heads, skip_reshape=True, preferred_attention=self.comfy_attention,
            )
            for s, e in spans
        ]
        out = torch.cat(outs, dim=1).reshape(seq_len, dim)
        return self.proj(out)


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.fc1 = operations.Linear(config.hidden_size, config.intermediate_size, bias=True, device=device, dtype=dtype)
        self.fc2 = operations.Linear(config.intermediate_size, config.hidden_size, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class MuseGlimmerVisionLayer(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.norm1 = operations.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, device=device, dtype=dtype)
        self.attn = MuseGlimmerVisionAttention(config, device=device, dtype=dtype, operations=operations)
        self.norm2 = operations.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, device=device, dtype=dtype)
        self.mlp = MuseGlimmerVisionMLP(config, device=device, dtype=dtype, operations=operations)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cu_seqlens: torch.Tensor,
                attention) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, cu_seqlens, attention)
        x = x + self.mlp(self.norm2(x))
        return x


class MuseGlimmerVisionAdapter(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.fc1 = operations.Linear(config.out_hidden_size, config.projector_hidden_size, bias=False, device=device, dtype=dtype)
        self.fc2 = operations.Linear(config.projector_hidden_size, config.projector_hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.fc2(F.gelu(self.fc1(x))))


class MuseGlimmerVision(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(config, device=device, dtype=dtype, operations=operations)
        self.ln_pre = operations.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            MuseGlimmerVisionLayer(config, device=device, dtype=dtype, operations=operations)
            for _ in range(config.num_hidden_layers)
        ])
        self.ln_post = operations.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, device=device, dtype=dtype)
        self.adapter = MuseGlimmerVisionAdapter(config, device=device, dtype=dtype, operations=operations)
        self.projection = operations.Linear(config.projector_hidden_size, config.text_hidden_size, bias=False, device=device, dtype=dtype)

    def _rotary_pos_emb(self, grid_thw: torch.Tensor, window_index: torch.Tensor, device, dtype):
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        inv_freq = 1.0 / (self.config.rope_theta ** (torch.arange(0, head_dim // 2, 2, device=device, dtype=torch.float32) / (head_dim // 2)))
        pos_list = []
        for grid_t, grid_h, grid_w in grid_thw.tolist():
            hh, ww = torch.meshgrid(
                torch.arange(grid_h, device=device), torch.arange(grid_w, device=device), indexing="ij"
            )
            # Axial RoPE uses 1-indexed (w+1, h+1) coordinates.
            pos_wh = torch.stack((ww.flatten() + 1, hh.flatten() + 1), dim=-1)
            if grid_t > 1:
                pos_wh = pos_wh.repeat(grid_t, 1)
            pos_list.append(pos_wh)
        pos_wh = torch.cat(pos_list, dim=0)[window_index].float()
        freqs = (pos_wh.unsqueeze(-1) * inv_freq).flatten(1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=dtype).unsqueeze(1), emb.sin().to(dtype=dtype).unsqueeze(1)

    def _merge_patches(self, x: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        m = self.config.merge_size
        dim = self.config.hidden_size
        parts = []
        offset = 0
        for grid_t, grid_h, grid_w in grid_thw.tolist():
            n = grid_t * grid_h * grid_w
            chunk = x[offset:offset + n].view(grid_t, grid_h // m, m, grid_w // m, m, dim)
            # Dim-major 2x2 merge: out[..., c * (m*m) + k].
            merged = chunk.permute(0, 1, 3, 5, 2, 4).reshape(-1, dim * m * m)
            parts.append(merged)
            offset += n
        return torch.cat(parts, dim=0)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        device = pixel_values.device
        x = self.patch_embedder(pixel_values, grid_thw)
        x = self.ln_pre(x)

        window_size = self.config.pos_emb_height * self.config.patch_size
        window_index, cu_window_list = qwen_vl.vision_window_index(
            grid_thw, window_size=window_size, spatial_merge_size=1, patch_size=self.config.patch_size
        )
        window_index = window_index.to(device=device)
        dedup_window = [cu_window_list[0]]
        for val in cu_window_list[1:]:
            if val != dedup_window[-1]:
                dedup_window.append(val)
        cu_window_spans = tuple(zip(dedup_window[:-1], dedup_window[1:]))
        full_offsets = [0]
        for t, h, w in grid_thw.tolist():
            hw = int(h) * int(w)
            for _ in range(int(t)):
                full_offsets.append(full_offsets[-1] + hw)
        cu_full_spans = tuple(zip(full_offsets[:-1], full_offsets[1:]))

        x = x[window_index]
        cos, sin = self._rotary_pos_emb(grid_thw, window_index, device, x.dtype)
        attention = optimized_attention_for_device(device, mask=False, small_input=False)

        for layer, layer_type in zip(self.layers, self.config.layer_types):
            spans = cu_full_spans if layer_type == "full_attention" else cu_window_spans
            x = layer(x, cos, sin, spans, attention)

        x = x[torch.argsort(window_index)]
        x = self.ln_post(x)
        x = self._merge_patches(x, grid_thw)
        x = self.projection(self.adapter(x))
        return rms_norm(x, eps=self.config.rms_norm_eps)


class MuseGlimmer(BaseLlama, BaseGenerate, nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config_dict = config_dict.copy()
        dflash_config = config_dict.pop("dflash", None)
        vision_config = config_dict.pop("vision", None)
        config = MuseGlimmerConfig(**config_dict)
        self.model = MuseGlimmerModel(config, device, dtype, operations)
        self.num_layers = config.num_hidden_layers
        self.dtype = dtype
        self.dflash = None
        self.visual = None
        self.generation_mode = False
        self._ring_extra = 0
        if vision_config is not None:
            vc = dict(vision_config)
            vc.setdefault("text_hidden_size", config.hidden_size)
            vc.setdefault("rms_norm_eps", config.rms_norm_eps)
            valid_fields = set(MuseGlimmerVisionConfig.__dataclass_fields__)
            vc = {k: v for k, v in vc.items() if k in valid_fields}
            self.visual = MuseGlimmerVision(MuseGlimmerVisionConfig(**vc), device=device, dtype=dtype, operations=operations)
        if dflash_config is not None:
            dflash_config = dict(dflash_config)
            dflash_config.setdefault("mlp_activation", dflash_config.get("hidden_act", "silu"))
            if (dflash_config["hidden_size"] != config.hidden_size
                    or dflash_config["num_target_layers"] != config.num_hidden_layers
                    or dflash_config["vocab_size"] != config.vocab_size):
                raise ValueError("DFlash configuration does not match the target's hidden size, layers, and vocabulary")
            self.dflash = DFlash(SimpleNamespace(**dflash_config), device, dtype, operations)
        decode_units = [self.model.layers, self.model.lm_head] + ([self.dflash] if self.dflash is not None else [])
        for unit in decode_units:
            for m in unit.modules():
                if isinstance(m, comfy.ops.MixedPrecisionOp):
                    m.comfy_gemv_optimized = True
                    if getattr(m, "_combined_linear", None) is not None:
                        m._combined_linear.comfy_gemv_optimized = True

    def get_dynamic_vram__units(self):
        units, last_units = self.model.get_dynamic_vram__units()
        head = self.model.lm_head
        mode = resolve_generation_mode(self.generation_mode, False, self.dflash is not None)
        dflash = mode in DFLASH_MODES
        hot = [head]
        if dflash and self.dflash is not None:
            hot.extend((self.dflash.norm, self.dflash.candidate_selector))
            units = [[self.dflash.fc, self.dflash.hidden_norm], *self.dflash.layers, *units]
        last = [*last_units, self.model.embed_tokens]
        if self.visual is not None:
            v = self.visual
            last.extend(([v.patch_embedder, v.ln_pre], *v.layers, [v.ln_post, v.adapter, v.projection]))
        return [hot, *units], last

    def get_dynamic_vram__modules(self):
        modules = [self.model]
        if self.visual is not None:
            modules.append(self.visual)
        mode = resolve_generation_mode(self.generation_mode, False, self.dflash is not None)
        if mode in DFLASH_MODES and self.dflash is not None:
            modules.append(self.dflash)
        return modules

    def preprocess_embed(self, embed, device):
        if embed.get("type") == "image":
            if self.visual is None:
                raise ValueError("This Muse Glimmer checkpoint does not include a vision encoder")
            vc = self.visual.config
            max_tokens = embed.get("max_image_tokens", vc.max_image_tokens)
            patches, grid = process_muse_glimmer_image(
                embed["data"], patch_size=vc.patch_size, merge_size=vc.merge_size,
                patch_temporal=vc.patch_temporal, max_tokens=max_tokens,
            )
            if device is None:
                device = self.model.embed_tokens.weight.device
            dt = generate_dtype(device) if device.type == "cuda" else (self.dtype or torch.float32)
            return self.visual(patches.to(device=device, dtype=dt), grid.to(device=device)), grid
        return None, None

    def _logits(self, input):
        c = self.model.config
        logits = super()._logits(input) * c.output_multiplier
        return torch.tanh(logits / c.final_logit_softcapping) * c.final_logit_softcapping

    def cache_capacity(self, needed, state):
        capacity = state.get("capacity", (needed + 4095) // 4096 * 4096)
        if needed > capacity:
            raise ValueError(f"The saved cache holds {capacity} tokens but this generation needs {needed}")
        return capacity

    def init_kv_cache(self, batch, max_cache_len, device, execution_dtype, *, ring_extra=None):
        extra = self._ring_extra if ring_extra is None else ring_extra
        caches = self.model.init_layer_caches(
            self.model.config, self.model.layers, batch, max_cache_len, device, execution_dtype,
            ring_extra=extra,
        )
        return KVCacheModel(caches)

    def save_generation_state(self, state, cache, ids, generator, capacity, position):
        super().save_generation_state(state, cache, ids, generator, capacity, position)
        state["ring_extra"] = self._ring_extra

    def prefill(self, embeds, past_key_values, position_ids=None, intermediate_tail=None, **kwargs):
        seq_len = embeds.shape[1]
        if seq_len <= PREFILL_CHUNK_SIZE:
            return super().prefill(embeds, past_key_values, position_ids=position_ids, intermediate_tail=intermediate_tail, **kwargs)
        kwargs.pop("decode_buffers", None)
        collected = [] if kwargs.get("intermediate_output") is not None else None
        result = None
        for start in range(0, seq_len, PREFILL_CHUNK_SIZE):
            end = min(start + PREFILL_CHUNK_SIZE, seq_len)
            chunk_pos = position_ids[..., start:end] if position_ids is not None else None
            chunk_kwargs = kwargs
            if collected is not None and intermediate_tail is not None and end <= seq_len - intermediate_tail:
                chunk_kwargs = {
                    k: v for k, v in kwargs.items()
                    if k not in ("intermediate_output", "final_layer_norm_intermediate")
                }
            x_chunk, inter_chunk, past_key_values = super().prefill(
                embeds[:, start:end], past_key_values, position_ids=chunk_pos, **chunk_kwargs
            )
            if collected is not None and inter_chunk is not None:
                collected.append(inter_chunk)
            result = (x_chunk, inter_chunk, past_key_values)
        if collected is not None:
            inter = torch.cat(collected, dim=2)
            if intermediate_tail is not None and inter.shape[2] > intermediate_tail:
                inter = inter[:, :, -intermediate_tail:].clone()
            return result[0], inter, result[2]
        return result

    @staticmethod
    def _dflash_dtype_compatible(drafter, dt):
        selector = getattr(drafter, "candidate_selector", None)
        if selector is None:
            return True
        for attr in ("predecessor_codebook", "successor_codebook"):
            mod = getattr(selector, attr, None)
            weight = getattr(mod, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.dtype.is_floating_point and weight.dtype != dt:
                return False
        return True

    def generate(self, embeds=None, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.9,
                 min_p=0.0, repetition_penalty=1.0, seed=42, stop_tokens=None, **kwargs):
        mtp = resolve_generation_mode(kwargs.pop("mtp", True), False, self.dflash is not None)
        drafter = self.dflash if mtp in DFLASH_MODES else None
        if mtp in DFLASH_MODES and drafter is None:
            raise ValueError("This checkpoint has no DFlash drafter")
        if mtp == "dflash16" and SPEC_ROWS < 16:
            raise ValueError("DFlash M16 requires a backend with sixteen-row verification support")
        if max_length <= 0:
            return []
        model_state = kwargs["model_state"]
        state = model_state.metadata
        initial_tokens = kwargs.get("initial_tokens", [])
        had_penalty = "penalty_tokens" in state
        prev_penalty = state.get("penalty_tokens")
        merged_penalty = sorted(set(prev_penalty or ()) | set(initial_tokens or ()))
        if merged_penalty:
            state["penalty_tokens"] = merged_penalty
        batch_size = embeds.shape[0] if embeds is not None and embeds.ndim == 3 else 1
        execution_dtype = kwargs.get("execution_dtype")
        dt = execution_dtype if execution_dtype is not None else (generate_dtype(embeds.device) if embeds is not None else None)
        dflash_ok = (
            drafter is not None
            and kwargs.get("initial_input_ids") is None
            and batch_size == 1
            and (dt is None or self._dflash_dtype_compatible(drafter, dt))
        )
        try:
            if not dflash_ok:
                self._ring_extra = state.get("ring_extra", 0)
                return super().generate(
                    embeds=embeds, do_sample=do_sample, max_length=max_length, temperature=temperature,
                    top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty,
                    seed=seed, stop_tokens=stop_tokens, **kwargs,
                )
            cfg = self.model.config
            max_rows = 16 if mtp == "dflash16" or mtp == "dflash auto" and SPEC_ROWS >= 16 else 8
            ring_extra = state.get("ring_extra", 0 if "caches" in state else SPEC_ROWS)
            if ring_extra < max_rows and state.get("length", 0) + embeds.shape[-2] + max_length + max_rows - 1 > cfg.sliding_window:
                raise ValueError(
                    f"The saved cache was created without speculative ring headroom (ring_extra={ring_extra}); "
                    f"start a fresh state or disable DFlash for sequences exceeding sliding_window={cfg.sliding_window}"
                )
            self._ring_extra = ring_extra
            sampling = None
            if do_sample and temperature != 0.0:
                sampling = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": min_p,
                            "seed": seed if seed is not None else 42}
            return generate_dflash(
                self, drafter, embeds, max_length, stop_tokens, mtp, sampling=sampling,
                position_ids=kwargs.get("position_ids"),
                initial_tokens=merged_penalty,
                execution_dtype=execution_dtype,
                repetition_penalty=repetition_penalty,
                presence_penalty=kwargs.get("presence_penalty", 0.0) or 0.0,
                model_state=model_state, enable_graph=self.model.graph_dynamic_vbar_blocks,
            )
        except Exception:
            if had_penalty:
                state["penalty_tokens"] = prev_penalty
            else:
                state.pop("penalty_tokens", None)
            raise
        finally:
            self._ring_extra = 0


class _MuseTokenizer(FastTokenizer):
    @classmethod
    def from_pretrained(cls, data, **kwargs):
        if isinstance(data, torch.Tensor):
            raw = bytes(data.tolist()).decode("utf-8")
        elif isinstance(data, bytes):
            raw = data.decode("utf-8")
        else:
            path = Path(data)
            if path.is_dir():
                path = path / "tokenizer.json"
            raw = path.read_text(encoding="utf-8")
        return cls.from_str(raw)

    def __call__(self, text, add_special_tokens=False):
        return super().__call__(text, add_special_tokens=add_special_tokens)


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
        pad = self.tokenizer.convert_tokens_to_ids("<|finetune_right_pad|>")
        if pad is not None:
            self.pad_token = pad
        patch_id = self.tokenizer.convert_tokens_to_ids("<|patch|>")
        self.image_token_id = patch_id if patch_id is not None else 200092

    def tokenize_with_weights(self, text, return_word_ids=False, skip_template=True, system_prompt="",
                              is_continuation=False, images=None, image=None, **kwargs):
        img_list = list(images) if images else []
        if image is not None and not img_list:
            if torch.is_tensor(image) and image.ndim == 4:
                img_list = [image[i:i + 1] for i in range(image.shape[0])]
            else:
                img_list = [image]

        if not skip_template and not text.startswith(("<|begin_of_text|>", "<|start|>")):
            text = text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
            prompt = ""
            if not is_continuation:
                system = (
                    "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                    f"Knowledge cutoff: 2026-02-28.\n\nCurrent date: {date.today().isoformat()}."
                )
                if system_prompt:
                    system += "\n\n" + system_prompt.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
                system += (
                    "\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n"
                    '- "self": private reasoning and tool planning.\n'
                    '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
                    '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n'
                    '\n# Valid recipients: "self", "commentary", "user".'
                )
                prompt = "<|begin_of_text|><|start|>system<|message|>" + system + "<|eot|>"
            image_prefix = "<|image_start|><|patch|><|image_end|>" * len(img_list)
            text = prompt + "<|start|>user<|message|>" + image_prefix + text + "<|eot|><|start|>assistant to=user<|message|>"

        tokens = super().tokenize_with_weights(text, return_word_ids=return_word_ids, **kwargs)
        if img_list:
            embed_count = 0
            for row in tokens:
                for i in range(len(row)):
                    if isinstance(row[i][0], (int, float)) and row[i][0] == self.image_token_id and embed_count < len(img_list):
                        row[i] = ({"type": "image", "data": img_list[embed_count], "original_type": "image"},) + row[i][1:]
                        embed_count += 1
        return tokens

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
                         special_tokens={"pad": 200018}, layer_norm_hidden_state=False, model_class=MuseGlimmer,
                         enable_attention_masks=True, return_attention_masks=True, model_options=model_options)
        self.special_tokens = {"pad": self.transformer.model.config.pad_token_id}
        self.dtypes = {dtype}

    def set_clip_options(self, options):
        super().set_clip_options(options)
        self.transformer.generation_mode = options.get("mtp", self.transformer.generation_mode)

    def reset_clip_options(self):
        super().reset_clip_options()
        self.transformer.generation_mode = False

    def generate(self, tokens, do_sample, max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                 presence_penalty=0.0, mtp=True):
        if isinstance(tokens, dict):
            tokens = tokens["muse_glimmer"]
        ids = [[t[0] for t in row] for row in tokens]
        state = self.model_state.metadata
        resume = "pending" in state
        if resume:
            if len(ids) != 1:
                raise ValueError("Continuing a saved generation supports one sequence")
            ids[0] = state["pending"] + ids[0]
        embeds, _, _, _ = self.process_tokens(ids, self.execution_device)
        position_ids = None
        if resume:
            position_ids = torch.arange(state["position"], state["position"] + embeds.shape[1], device=embeds.device).unsqueeze(0)
        initial_tokens = [t for t in ids[0] if isinstance(t, int)]
        return self.transformer.generate(
            embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
            repetition_penalty, seed, initial_tokens=initial_tokens, presence_penalty=presence_penalty,
            position_ids=position_ids, mtp=mtp, model_state=self.model_state,
        )


def muse_glimmer_te(dtype_llama=None, llama_quantization_metadata=None, config=None, dflash_config=None):
    merged_config = dict(config) if config is not None else {}
    if dflash_config is not None:
        merged_config["dflash"] = json.loads(bytes(dflash_config.tolist())) if isinstance(dflash_config, torch.Tensor) else dict(dflash_config)

    class MuseTE(sd1_clip.SD1ClipModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            options = dict(model_options)
            if llama_quantization_metadata is not None:
                options["quantization_metadata"] = llama_quantization_metadata
            if merged_config or "muse_glimmer_config" in options:
                options["muse_glimmer_config"] = {**merged_config, **options.get("muse_glimmer_config", {})}
            super().__init__(device=device, dtype=dtype_llama or dtype, name="muse_glimmer", clip_model=MuseGlimmerClipModel, model_options=options)

        def get_dynamic_vram__modules(self):
            return self.muse_glimmer.transformer.get_dynamic_vram__modules()

        def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
            state_dict.pop(prefix + "muse_glimmer_config", None)
            super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

        def _save_to_state_dict(self, destination, prefix, keep_vars):
            super()._save_to_state_dict(destination, prefix, keep_vars)
            transformer = self.muse_glimmer.transformer
            cfg = asdict(transformer.model.config)
            if transformer.visual is not None:
                cfg["vision"] = asdict(transformer.visual.config)
            destination[prefix + "muse_glimmer_config"] = torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)

    return MuseTE


def is_muse_state_dict(sd):
    for prefix in ("model.", "model.language_model.", "muse_glimmer.transformer.model."):
        if all(prefix + key in sd for key in ("layers.0.self_attn.gate_proj.weight", "layers.0.post_feedforward_layernorm.weight", "norm.weight")):
            return True
    return False


def normalize_state_dict(sd):
    out = {}
    for key, value in sd.items():
        if key.startswith("muse_glimmer.transformer."):
            key = key[len("muse_glimmer.transformer."):]
        if key.startswith("model.language_model."):
            key = "model." + key[len("model.language_model."):]
        elif key.startswith("model.vision_tower."):
            key = "visual." + key[len("model.vision_tower."):]
        elif key.startswith("model.vision_adapter."):
            key = "visual.adapter." + key[len("model.vision_adapter."):]
        elif key.startswith("model.vision_projection."):
            key = "visual.projection." + key[len("model.vision_projection."):]
        elif key.startswith("vision_tower."):
            key = "visual." + key[len("vision_tower."):]
        elif key.startswith("vision_adapter."):
            key = "visual.adapter." + key[len("vision_adapter."):]
        elif key.startswith("vision_projection."):
            key = "visual.projection." + key[len("vision_projection."):]
        out[key] = value
    return out


def _infer_vision_config(sd):
    if "visual.layers.0.attn.q_proj.weight" not in sd:
        return None
    layer_indices = []
    for k in sd:
        if k.startswith("visual.layers.") and k.endswith(".attn.q_proj.weight"):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_indices.append(int(parts[2]))
    vc = {}
    if layer_indices:
        vc["num_hidden_layers"] = max(layer_indices) + 1
    if "visual.ln_pre.weight" in sd:
        vc["hidden_size"] = int(sd["visual.ln_pre.weight"].shape[0])
    if "visual.layers.0.mlp.fc1.weight" in sd:
        vc["intermediate_size"] = int(sd["visual.layers.0.mlp.fc1.weight"].shape[0])
    if "visual.adapter.fc1.weight" in sd:
        if "hidden_size" in vc:
            merge_size = MuseGlimmerVisionConfig.merge_size
            vc["out_hidden_size"] = vc["hidden_size"] * merge_size * merge_size
        vc["projector_hidden_size"] = int(sd["visual.adapter.fc1.weight"].shape[0])
    if "visual.projection.weight" in sd:
        vc["text_hidden_size"] = int(sd["visual.projection.weight"].shape[0])
    if "visual.patch_embedder.position_embedding_table.weight" in sd:
        side = int(round(sd["visual.patch_embedder.position_embedding_table.weight"].shape[0] ** 0.5))
        if side * side == sd["visual.patch_embedder.position_embedding_table.weight"].shape[0]:
            vc["pos_emb_height"] = side
            vc["pos_emb_width"] = side
    return vc


def checkpoint_config(sd):
    data = sd.pop("muse_glimmer_config", None)
    cfg = json.loads(bytes(data.tolist())) if data is not None else None
    if cfg is not None and cfg.get("vocab_size", MuseGlimmerConfig.vocab_size) == MuseGlimmerConfig.vocab_size:
        stops = list(cfg.get("stop_tokens") or [200001])
        if 200008 not in stops:
            stops.append(200008)
        cfg["stop_tokens"] = stops
    if cfg is None or "vision" not in cfg:
        inferred_vision = _infer_vision_config(sd)
        if inferred_vision is not None:
            cfg = {} if cfg is None else dict(cfg)
            cfg["vision"] = inferred_vision
    return cfg
