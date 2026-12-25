import bisect
import contextlib
import copy
import gc
import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from functools import partial, wraps
from time import perf_counter
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

try:
    import comfy_kitchen
except Exception:
    comfy_kitchen = None

try:
    import comfy_aimdo.control as aimdo_control
    import comfy_aimdo.model_vbar as comfy_aimdo_vbar
except Exception:
    aimdo_control = None
    comfy_aimdo_vbar = None

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.utils
from comfy import sd1_clip
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from comfy.text_encoders import qwen_vl

from .llama import (
    BaseGenerate,
    BaseLlama,
    FixedKV,
    FixedKVCache,
    KVCacheModel,
    MLP,
    RMSNorm,
    apply_penalty,
    generate_dtype,
    moe_experts_forward,
    penalty_active,
    precompute_freqs_cis,
    validate_repetition_penalty,
)
from .qwen35 import Qwen35VisionModel, QWEN35_VISION_DEFAULTS, apply_partial_rope
from .qwen4_dflash2 import Qwen4DFlash2Drafter, load_dflash2_weights

_VALID_MOE_PREFETCH_MODES = ("off", "tail", "spine_tail", "ring")


def resolve_moe_prefetch_mode() -> str:
    """Resolve `COMFY_MOE_PREFETCH_MODE` (`off` | `tail` | `spine_tail` | `ring`, default `off`)."""
    raw = os.environ.get("COMFY_MOE_PREFETCH_MODE", "off").strip().lower()
    if raw not in _VALID_MOE_PREFETCH_MODES:
        raise ValueError(
            f"Invalid COMFY_MOE_PREFETCH_MODE={raw!r}; expected one of {_VALID_MOE_PREFETCH_MODES}"
        )
    return raw


def device_route_compact_general(
    topk_vals: torch.Tensor,
    topk_idx: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int,
    cap_w4: int,
    cap_st: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """General PyTorch compact routing for arbitrary `(num_experts, top_k)` (e.g. E=256/k=8 or E=512/k=10)."""
    device = topk_vals.device
    m, top_k = topk_vals.shape
    probs = F.softmax(topk_vals.float(), dim=-1)
    topk_weights = probs / probs.sum(dim=-1, keepdim=True)

    flat_eids = topk_idx.reshape(-1).long()
    flat_toks = torch.arange(m, device=device, dtype=torch.int32).repeat_interleave(top_k)
    flat_slots = tier_slot.index_select(0, flat_eids).long()
    is_w4 = flat_slots < n_w4

    w4_buckets: dict[int, list[int]] = {}
    st_buckets: dict[int, list[int]] = {}
    for pos_idx in range(flat_eids.numel()):
        slot = int(flat_slots[pos_idx].item())
        if bool(is_w4[pos_idx].item()):
            w4_buckets.setdefault(slot, []).append(pos_idx)
        else:
            st_buckets.setdefault(slot - n_w4, []).append(pos_idx)

    total_caps = cap_w4 + cap_st
    expert_offsets = [0] * (total_caps + 1)
    expert_ids = [0] * total_caps
    gather_list: list[int] = []
    tok_row_list = [0] * (m * top_k)

    cursor = 0
    for b_idx, (slot, positions) in enumerate(sorted(w4_buckets.items())[:cap_w4]):
        expert_ids[b_idx] = slot
        expert_offsets[b_idx] = cursor
        for pos_idx in positions:
            tok_row_list[pos_idx] = cursor
            gather_list.append(int(flat_toks[pos_idx].item()))
            cursor += 1
    for b_idx in range(len(w4_buckets), cap_w4):
        expert_offsets[b_idx] = cursor
    for b_idx, (slot, positions) in enumerate(sorted(st_buckets.items())[:cap_st]):
        idx_out = cap_w4 + b_idx
        expert_ids[idx_out] = slot
        expert_offsets[idx_out] = cursor
        for pos_idx in positions:
            tok_row_list[pos_idx] = cursor
            gather_list.append(int(flat_toks[pos_idx].item()))
            cursor += 1
    for b_idx in range(cap_w4 + len(st_buckets), total_caps + 1):
        expert_offsets[b_idx] = cursor

    return (
        topk_weights,
        torch.tensor(expert_offsets, dtype=torch.int32, device=device),
        torch.tensor(expert_ids, dtype=torch.int32, device=device),
        torch.tensor(gather_list, dtype=torch.int32, device=device),
        torch.tensor(tok_row_list, dtype=torch.int32, device=device).view(m, top_k),
    )

from .qwen4_ple_cache import DEFAULT_CACHE_BYTES, GPUPLECache, HostPLEStagingCache, advise_random_rows
from .token_stream import report_generated_tokens


QWEN4_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _qwen4_layer_types(n: int, interval: int = 4) -> list[str]:
    return [("full_attention" if (i + 1) % interval == 0 else "linear_attention") for i in range(n)]


def _tensor_version_safe(t: torch.Tensor) -> int:
    """Return tensor version counter, or -1 for inference-mode tensors (which do not track _version)."""
    if t.is_inference():
        return -1
    return int(t._version)


def _packed_graph_safe(module, device, signature):
    if not isinstance(module, comfy.ops.MixedPrecisionOp) or module.quant_format not in ("mxfp6", "fp8_hc"):
        return True
    weight = _resolve_vbar_module_weight(module) if hasattr(module, "_v") and module.comfy_cast_weights else module.weight
    if not isinstance(weight, comfy.ops.QuantizedTensor):
        return False
    params = weight.params
    scale = params.scale
    if scale.is_meta or scale.device != device:
        return False
    signature.append((module.quant_format, getattr(params, "mode", None), module._full_precision_mm,
                      scale.data_ptr(), scale.shape, scale.dtype, _tensor_version_safe(scale)))
    return True


@dataclass
class Qwen4Config:
    vocab_size: int = 248320
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 40
    # Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 128
    # Full attention params
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    # QSA K-Pool sparse attention params
    indexer_n_heads: int = 4
    indexer_head_dim: int = 64
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048
    kv_cache_mode: str = "bf16"
    # Linear attention (GatedDeltaNet) params
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    conv_kernel_size: int = 4
    # MoE params (num_experts == 0 => dense SwiGLU FFN)
    num_experts: int = 0
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    moe_mma_min_rows: Optional[int] = None
    expert_slab_budget_bytes: Optional[int] = None
    expert_slab_max_slots: Optional[int] = None
    # Optional PLE n-gram table (ple_layer_idx < 0 => disabled)
    ple_layer_idx: int = -1
    ngram_size: int = 3
    ple_n_heads: int = 0
    ple_head_dim: int = 0
    ple_conv_kernel_size: int = 4
    ple_shard_sizes: list = field(default_factory=list)
    ple_fp8: bool = False
    ple_cache_bytes: int = DEFAULT_CACHE_BYTES
    gpu_ple_cache_tokens: int = 4096
    ple_eos_token_id: int = 248046
    ple_image_token_id: int = 248056
    # Shared params
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    mrope_section: list = field(default_factory=lambda: [11, 11, 10])
    layer_types: list = field(default_factory=lambda: _qwen4_layer_types(40))
    rms_norm_add: bool = True
    mlp_activation: str = "silu"
    qkv_bias: bool = False
    final_norm: bool = True
    lm_head: bool = True
    stop_tokens: list = field(default_factory=lambda: [248044, 248046])
    # Vision & MTP
    has_vision: bool = False
    vision_config: dict = field(default_factory=dict)
    mtp: bool = False
    # Compatibility fields
    transformer_type: str = "qwen4"
    rope_dims: list = None
    rope_scale: float = None
    allow_pdl: bool = False

    overlap_shared_expert: bool = False

    def __post_init__(self):
        if (self.expert_slab_budget_bytes or 0) < 0 or (self.expert_slab_max_slots or 0) < 0:
            raise ValueError("Expert slab budget and slot count must be non-negative")


def qwen4_detect(state_dict: dict, prefix: str = "") -> dict:
    """Detect weight dtype and quantization metadata for Qwen 4 checkpoints.

    Unlike Llama/Qwen3.5, Qwen 4 replaces ``model.norm`` and ``input_layernorm``
    with Hyper-Connections, so ``hunyuan_video.llama_detect`` cannot find its
    expected norm keys.
    """
    out = {}
    dtype_keys = (
        f"{prefix}model.hyper_connection_mixer.hc_norm.weight",
        f"{prefix}model.layers.0.attn_hyper_connection.hc_norm.weight",
        f"{prefix}model.embed_tokens.weight",
        f"{prefix}model.layers.0.linear_attn.in_proj_a.weight",
    )
    for key in dtype_keys:
        if key in state_dict:
            dt = state_dict[key].dtype
            if dt in (torch.float16, torch.bfloat16, torch.float32):
                out["dtype_llama"] = dt
                break

    quant = comfy.utils.detect_layer_quantization(state_dict, prefix)
    if quant is not None:
        out["llama_quantization_metadata"] = quant
    return out


def normalize_state_dict(sd: dict) -> dict:
    """Normalize HF Qwen 4 safetensors keys to ComfyUI module names.

    - Appends ``.weight`` to fused 3D MoE tensors when omitted in HF checkpoints.
    - Stacks split 2D per-expert weights into 3D ``MoEExperts`` banks if present.
    - Ensures unified FP8 PLE tables carry a ``.comfy_quant`` descriptor for
      ``MixedPrecisionOps.Embedding``.
    """
    out = dict(sd)

    # 1. Fused 3D MoE weights without `.weight` suffix (trunk + MTP)
    for k in list(out.keys()):
        if k.endswith(".mlp.experts.gate_up_proj") or k.endswith(".mlp.experts.down_proj"):
            out[f"{k}.weight"] = out.pop(k)

    # 2. Split 2D per-expert weights -> fused 3D MoEExperts banks
    expert_prefixes = set()
    for k in out.keys():
        m = re.match(r"^(.*\.mlp\.experts)\.0\.gate_proj\.weight$", k)
        if m:
            expert_prefixes.add(m.group(1))
    for ep in expert_prefixes:
        if f"{ep}.gate_up_proj.weight" in out:
            continue
        e_idx = 0
        gate_up_list = []
        down_list = []
        while f"{ep}.{e_idx}.gate_proj.weight" in out:
            g = out.pop(f"{ep}.{e_idx}.gate_proj.weight")
            u = out.pop(f"{ep}.{e_idx}.up_proj.weight")
            d = out.pop(f"{ep}.{e_idx}.down_proj.weight")
            gate_up_list.append(torch.cat([g, u], dim=0))
            down_list.append(d)
            e_idx += 1
        if gate_up_list:
            out[f"{ep}.gate_up_proj.weight"] = torch.stack(gate_up_list, dim=0)
            out[f"{ep}.down_proj.weight"] = torch.stack(down_list, dim=0)

    # 3. Unified FP8 PLE table without comfy_quant descriptor (also handles single-shard shard_0.weight)
    for k in list(out.keys()):
        is_unified = k.endswith(".ple.ple_embedding.ngram_embedding.weight")
        is_single_shard0 = (
            k.endswith(".ple.ple_embedding.ngram_embedding.shard_0.weight")
            and k.replace(".shard_0.weight", ".shard_1.weight") not in out
        )
        if is_unified or is_single_shard0:
            w = out[k]
            prefix = k[:-len("weight")]
            if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and f"{prefix}comfy_quant" not in out:
                fmt = "float8_e4m3fn" if w.dtype == torch.float8_e4m3fn else "float8_e5m2"
                out[f"{prefix}comfy_quant"] = torch.tensor(
                    list(json.dumps({"format": fmt}).encode("utf-8")), dtype=torch.uint8
                )

    return out


def detect_qwen4_config(sd: dict, config_json: Optional[Any] = None) -> dict:
    """Infer Qwen4Config dictionary from normalized state_dict shapes + optional metadata JSON."""
    cfg: dict[str, Any] = {}

    if "model.embed_tokens.weight" in sd:
        vocab_size, hidden_size = sd["model.embed_tokens.weight"].shape[:2]
        cfg["vocab_size"] = int(vocab_size)
        cfg["hidden_size"] = int(hidden_size)

    # Count trunk layers
    num_layers = 0
    while f"model.layers.{num_layers}.attn_hyper_connection.hc_norm.weight" in sd:
        num_layers += 1
    if num_layers > 0:
        cfg["num_hidden_layers"] = num_layers
        cfg["layer_types"] = [
            "linear_attention" if f"model.layers.{i}.linear_attn.A_log" in sd else "full_attention"
            for i in range(num_layers)
        ]

    # Hyper-Connections
    if "model.layers.0.attn_hyper_connection.block_inject_weight.weight" in sd:
        cfg["hc_count"] = int(sd["model.layers.0.attn_hyper_connection.block_inject_weight.weight"].shape[0])
    if "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight" in sd:
        cfg["hc_lowrank"] = int(sd["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"].shape[0])

    # Linear attention (GatedDeltaNet)
    lin_idx = next((i for i, t in enumerate(cfg.get("layer_types", [])) if t == "linear_attention"), None)
    if lin_idx is not None:
        lp = f"model.layers.{lin_idx}.linear_attn."
        n_v = int(sd[f"{lp}A_log"].shape[0])
        v_dim = int(sd[f"{lp}norm.weight"].shape[0])
        k_dim = v_dim
        conv_dim = int(sd[f"{lp}in_proj_qkv.weight"].shape[0])
        n_k = (conv_dim - n_v * v_dim) // (2 * k_dim)
        cfg["linear_num_value_heads"] = n_v
        cfg["linear_value_head_dim"] = v_dim
        cfg["linear_key_head_dim"] = k_dim
        cfg["linear_num_key_heads"] = n_k
        if f"{lp}conv1d.weight" in sd:
            cfg["conv_kernel_size"] = int(sd[f"{lp}conv1d.weight"].shape[-1])

    # Full attention + QSA indexer
    full_idx = next((i for i, t in enumerate(cfg.get("layer_types", [])) if t != "linear_attention"), None)
    if full_idx is not None:
        ap = f"model.layers.{full_idx}.self_attn."
        head_dim = int(sd[f"{ap}q_norm.weight"].shape[0])
        cfg["head_dim"] = head_dim
        cfg["num_attention_heads"] = int(sd[f"{ap}q_proj.weight"].shape[0]) // (2 * head_dim)
        cfg["num_key_value_heads"] = int(sd[f"{ap}k_proj.weight"].shape[0]) // head_dim
        if f"{ap}indexer.q_layernorm.weight" in sd:
            idx_dim = int(sd[f"{ap}indexer.q_layernorm.weight"].shape[0])
            idx_heads = int(sd[f"{ap}indexer.index_qk_proj.weight"].shape[0]) // idx_dim - 1
            cfg["indexer_head_dim"] = idx_dim
            cfg["indexer_n_heads"] = idx_heads
        else:
            cfg["indexer_n_heads"] = 0
            cfg["indexer_head_dim"] = 0
            cfg["indexer_compress_ratio"] = 0

    # MoE vs Dense FFN
    if "model.layers.0.mlp.gate.weight" in sd:
        cfg["num_experts"] = int(sd["model.layers.0.mlp.gate.weight"].shape[0])
        if "model.layers.0.mlp.experts.gate_up_proj.weight" in sd:
            w_gu = sd["model.layers.0.mlp.experts.gate_up_proj.weight"]
            cfg["moe_intermediate_size"] = int(w_gu.shape[1] // 2 if w_gu.ndim == 3 else w_gu.shape[0] // (2 * cfg["num_experts"]))
        elif "model.layers.0.mlp.experts.gate_up_proj.w4_qdata" in sd:
            w_gu = sd["model.layers.0.mlp.experts.gate_up_proj.w4_qdata"]
            cfg["moe_intermediate_size"] = int(w_gu.shape[1] // 2)
        elif "model.layers.0.mlp.experts.gate_up_proj.st16_tiles" in sd:
            cfg["moe_intermediate_size"] = sd["model.layers.0.mlp.experts.gate_up_proj.st16_tiles"].shape[1] * 8
        if "model.layers.0.mlp.shared_expert.gate_proj.weight" in sd:
            cfg["shared_expert_intermediate_size"] = int(sd["model.layers.0.mlp.shared_expert.gate_proj.weight"].shape[0])
    elif "model.layers.0.mlp.gate_proj.weight" in sd:
        cfg["num_experts"] = 0
        cfg["intermediate_size"] = int(sd["model.layers.0.mlp.gate_proj.weight"].shape[0])

    cfg["lm_head"] = "model.lm_head.weight" in sd
    cfg["mtp"] = "mtp.fc_embedding.weight" in sd

    # Optional PLE
    for i in range(cfg.get("num_hidden_layers", 0)):
        pp = f"model.layers.{i}.ple."
        if f"{pp}ple_embedding.layer_multipliers" in sd:
            cfg["ple_layer_idx"] = i
            cfg["ngram_size"] = int(sd[f"{pp}ple_embedding.layer_multipliers"].shape[0])
            cfg["ple_n_heads"] = int(sd[f"{pp}ple_embedding.ngram_heads_offsets"].shape[0])
            if f"{pp}conv1d.weight" in sd:
                cfg["ple_conv_kernel_size"] = int(sd[f"{pp}conv1d.weight"].shape[-1])
            if f"{pp}ple_embedding.ngram_embedding.shard_0.weight" in sd:
                shard_sizes = []
                s_idx = 0
                while f"{pp}ple_embedding.ngram_embedding.shard_{s_idx}.weight" in sd:
                    sw = sd[f"{pp}ple_embedding.ngram_embedding.shard_{s_idx}.weight"]
                    shard_sizes.append(int(sw.shape[0]))
                    if s_idx == 0:
                        cfg["ple_head_dim"] = int(sw.shape[1])
                        cfg["ple_fp8"] = sw.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
                    s_idx += 1
                cfg["ple_shard_sizes"] = shard_sizes
            elif f"{pp}ple_embedding.ngram_embedding.weight" in sd:
                ew = sd[f"{pp}ple_embedding.ngram_embedding.weight"]
                cfg["ple_shard_sizes"] = [int(ew.shape[0])]
                cfg["ple_head_dim"] = int(ew.shape[1])
                cfg["ple_fp8"] = ew.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            break

    # Vision tower
    if "visual.patch_embed.proj.weight" in sd:
        cfg["has_vision"] = True
        pw = sd["visual.patch_embed.proj.weight"]
        v_hidden = int(pw.shape[0])
        v_cfg = {
            **QWEN35_VISION_DEFAULTS,
            "hidden_size": v_hidden,
            "in_channels": int(pw.shape[1]),
            "temporal_patch_size": int(pw.shape[2]),
            "patch_size": int(pw.shape[3]),
            "out_hidden_size": cfg.get("hidden_size", Qwen4Config.hidden_size),
        }
        if "visual.pos_embed.weight" in sd:
            v_cfg["num_position_embeddings"] = int(sd["visual.pos_embed.weight"].shape[0])
        v_depth = 0
        while f"visual.blocks.{v_depth}.mlp.linear_fc1.weight" in sd:
            v_depth += 1
        if v_depth > 0:
            v_cfg["depth"] = v_depth
            v_cfg["intermediate_size"] = int(sd["visual.blocks.0.mlp.linear_fc1.weight"].shape[0])
        if "visual.merger.linear_fc1.weight" in sd:
            merge_dim = int(sd["visual.merger.linear_fc1.weight"].shape[0])
            v_cfg["spatial_merge_size"] = int(round((merge_dim // v_hidden) ** 0.5))
        if v_hidden == 768:
            v_cfg["num_heads"] = 12
        cfg["vision_config"] = v_cfg
    else:
        cfg["has_vision"] = False

    # Merge explicit config_json overrides (supports flat dict or HF nested text_config/vision_config)
    if config_json is not None:
        raw = json.loads(config_json) if isinstance(config_json, str) else dict(config_json)
        text_cfg = raw.get("text_config", raw)
        rope_params = text_cfg.get("rope_parameters", {})
        if isinstance(rope_params, dict) and "full_attention" in rope_params and isinstance(rope_params["full_attention"], dict):
            rope_params = {**rope_params, **rope_params["full_attention"]}

        direct_keys = (
            "indexer_compress_ratio",
            "indexer_budget",
            "kv_cache_mode",
            "num_experts_per_tok",
            "rms_norm_eps",
            "max_position_embeddings",
            "rope_theta",
            "partial_rotary_factor",
            "mrope_section",
            "stop_tokens",
            "ple_eos_token_id",
            "ple_image_token_id",
        )
        for key in direct_keys:
            if key in text_cfg and text_cfg[key] is not None:
                cfg[key] = text_cfg[key]
            elif key in raw and raw[key] is not None:
                cfg[key] = raw[key]

        for rkey in ("rope_theta", "partial_rotary_factor", "mrope_section"):
            if rkey in rope_params and rope_params[rkey] is not None:
                cfg[rkey] = rope_params[rkey]

        if "eos_token_id" in text_cfg and "ple_eos_token_id" not in cfg:
            eos = text_cfg["eos_token_id"]
            cfg["ple_eos_token_id"] = int(eos[-1] if isinstance(eos, list) else eos)
        elif "eos_token_id" in raw and "ple_eos_token_id" not in cfg:
            eos = raw["eos_token_id"]
            cfg["ple_eos_token_id"] = int(eos[-1] if isinstance(eos, list) else eos)

        if "image_token_id" in raw and "ple_image_token_id" not in cfg:
            cfg["ple_image_token_id"] = int(raw["image_token_id"])
        elif "image_token_id" in text_cfg and "ple_image_token_id" not in cfg:
            cfg["ple_image_token_id"] = int(text_cfg["image_token_id"])

        if "vision_config" in raw and isinstance(raw["vision_config"], dict) and cfg.get("has_vision"):
            vc = raw["vision_config"]
            if "num_heads" in vc:
                cfg["vision_config"]["num_heads"] = int(vc["num_heads"])

    # Ensure mrope_section matches rotary_dim // 2 when head_dim/partial_rotary_factor are small (e.g. unit tests)
    head_dim = cfg.get("head_dim", Qwen4Config.head_dim)
    prf = cfg.get("partial_rotary_factor", Qwen4Config.partial_rotary_factor)
    rot_pairs = int(head_dim * prf) // 2
    mrope = cfg.get("mrope_section", [11, 11, 10])
    if sum(mrope) != rot_pairs and rot_pairs > 0:
        w = rot_pairs // 3
        h = rot_pairs // 3
        t = rot_pairs - h - w
        cfg["mrope_section"] = [t, h, w]

    return cfg


# ==============================================================================
# Core Building Blocks
# ==============================================================================

class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm over the last dim ``d`` with ``[C, d]`` weight and optional ``1 + w`` offset."""

    def __init__(self, num_streams: int, dim: int, eps: float = 1e-6, add: bool = True, device=None, dtype=None):
        super().__init__()
        self.num_streams = num_streams
        self.dim = dim
        self.eps = eps
        self.add = add
        self.weight = nn.Parameter(torch.empty(num_streams, dim, device=device, dtype=dtype))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        w_key = f"{prefix}weight"
        if w_key in state_dict and state_dict[w_key].ndim == 1 and state_dict[w_key].numel() == self.num_streams * self.dim:
            state_dict[w_key] = state_dict[w_key].view(self.num_streams, self.dim)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., C, d]
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w = comfy.model_management.cast_to_device(self.weight, x.device, torch.float32)
        if self.add:
            w = w + 1.0
        return (x_f * inv_rms * w).to(x.dtype)


class HyperConnection(nn.Module):
    """Multi-stream Hyper-Connection with identity residual (H_res = I_C).

    Equations (matching HF Qwen 4 / llama.cpp qwen4exp):
        xn = GroupedRMSNorm(x; 1 + hc_norm)                         [B, S, C, d]
        xn_flat = xn.reshape(B, S, C * d)
        lo = SiLU((W_down @ xn_flat) / C)                           [B, S, r_hc]
        gate = (W_up @ lo).view(B, S, C, d)
        mixed = (xn * sigmoid(gate)).mean(dim=2)                    [B, S, d]
        inject = (W_inject @ xn_flat) / C                           [B, S, C]   (if has_inject)
        x_out = x + block_out.unsqueeze(2) * (2 * sigmoid(inject)).unsqueeze(-1)
    """

    def __init__(self, config: Qwen4Config, has_inject: bool = True, device=None, dtype=None, ops=None):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_lowrank = config.hc_lowrank
        self.allow_pdl = config.allow_pdl is True
        self.has_inject = has_inject
        self._fp8_shared_norm_only = False
        hc_dim = self.hc_count * self.hidden_size

        self.hc_norm = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.input_mix_weight_down = ops.Linear(hc_dim, self.hc_lowrank, bias=False, device=device, dtype=dtype)
        self.input_mix_weight_up = ops.Linear(self.hc_lowrank, hc_dim, bias=False, device=device, dtype=dtype)
        if has_inject:
            self.block_inject_weight = ops.Linear(hc_dim, self.hc_count, bias=False, device=device, dtype=dtype)
            self.combined_down_inject = comfy.ops.CombinedLinear((self.input_mix_weight_down, self.block_inject_weight))
        else:
            self.block_inject_weight = None
            self.combined_down_inject = None
        self._hc_fused_cache: Optional[tuple[Any, torch.Tensor, torch.Tensor]] = None

    def _apply(self, fn, recurse=True):
        self._hc_fused_cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self._hc_fused_cache = None
        return super()._load_from_state_dict(state_dict, prefix, *args)

    @staticmethod
    def _resolve_plain_resident_linear_weight(mod: Optional[nn.Module], device: torch.device) -> Optional[torch.Tensor]:
        """Return resident plain weight tensor on ``device`` (including pinned VBAR weights), or None."""
        if mod is None:
            return None
        if getattr(mod, "_dp4a_adapter", None) is not None:
            return None
        if getattr(mod, "bias", None) is not None:
            return None
        if len(getattr(mod, "weight_function", ())) > 0 or len(getattr(mod, "bias_function", ())) > 0:
            return None
        if getattr(mod, "weight_lowvram_function", None) is not None or getattr(mod, "bias_lowvram_function", None) is not None:
            return None
        if getattr(mod, "_v", None) is not None:
            if not _is_vbar_module_resident(mod, device, require_pinned=True):
                return None
            w = _resolve_vbar_module_weight(mod)
        else:
            w = getattr(mod, "weight", None)
        if w is None or isinstance(w, comfy.ops.QuantizedTensor) or w.is_meta or w.device != device:
            return None
        return w

    @staticmethod
    def _is_plain_resident_linear(mod: Optional[nn.Module], device: torch.device) -> bool:
        if mod is None or getattr(mod, "_v", None) is not None:
            return False
        return HyperConnection._resolve_plain_resident_linear_weight(mod, device) is not None

    def _pre_mix_w8a8_g32(self, x):
        return self._pre_mix_quantized(x, "w8a8_g32", "qwen4_hc_pre_mix_w8a8_g32")

    def _pre_mix_fp8(self, x):
        return self._pre_mix_quantized(x, "fp8_hc", "qwen4_hc_pre_mix_fp8")

    def _pre_mix_quantized(self, x, fmt, op_name):
        modules = (self.input_mix_weight_down, self.input_mix_weight_up, self.block_inject_weight)
        for module in modules:
            if module is None:
                continue
            adapter = getattr(module, "_dp4a_adapter", None)
            if isinstance(module, comfy.ops.MixedPrecisionOp):
                if not module.can_run_packed_linear() or (adapter is None and module.quant_format != fmt):
                    return None
            elif (adapter is None or module.weight_function or module.bias_function or module.comfy_force_forward
                  or getattr(module, "weight_lowvram_function", None) or getattr(module, "_full_precision_mm", False)):
                return None
            if adapter is not None and (fmt != "w8a8_g32" or not adapter.is_group32 or adapter.convrot):
                return None
        op = comfy.ops.resolve_comfy_kitchen_nvrtc_op(op_name, x.device)
        if op is None:
            return None
        norm = comfy.model_management.cast_to_device(self.hc_norm.weight, x.device, torch.float32)
        with contextlib.ExitStack() as stack:
            args = []
            for module in modules:
                if module is None:
                    args.extend((None, None))
                    continue
                weight, _ = stack.enter_context(comfy.ops.CastBiasWeightContext(
                    module, dtype=module.weight.dtype, device=x.device, compute_dtype=x.dtype,
                    want_requant=True, offloadable=True,
                ))
                if isinstance(weight, comfy.ops.QuantizedTensor):
                    q, scales = weight.layout_cls.get_plain_tensors(weight)
                elif fmt == "w8a8_g32" and weight.dtype == torch.int8:
                    q = weight
                    scales = getattr(module, "_dp4a_w_amax", None)
                    if scales is None:
                        scales = module._dp4a_adapter.w_amax_f16
                    scales = comfy.model_management.cast_to_device(scales, x.device, scales.dtype)
                else:
                    return None
                if scales.shape != (q.shape[0], q.shape[1] // 32):
                    return None
                args.extend((q, scales))
            try:
                mixed, inject = op(x, norm, *args, eps=self.hc_norm.eps, hc_count=self.hc_count)
            except ValueError as exc:
                if fmt != "fp8_hc" or "shared BF16 or FP32 norm" not in str(exc):
                    raise
                self._fp8_shared_norm_only = True
                return None
            return mixed.view(*x.shape[:2], -1), None if inject is None else inject.view(*x.shape[:2], self.hc_count)

    def pre_mix(self, x: torch.Tensor):
        batch, seq_len, c, d = x.shape

        if (1 <= batch * seq_len <= 16 and x.dtype == torch.bfloat16 and c == 4 and not x.requires_grad
                and x.device.type in ("cpu", "cuda")
                and self.hc_lowrank % 32 == 0 and c * d % 32 == 0):
            down = self.input_mix_weight_down
            if getattr(down, "quant_format", None) == "w8a8_g32" or getattr(down, "_dp4a_adapter", None) is not None:
                result = self._pre_mix_w8a8_g32(x)
                if result is not None:
                    return result
            elif not self._fp8_shared_norm_only:
                result = self._pre_mix_fp8(x)
                if result is not None:
                    return result

        # Fused 2-launch NVRTC Hyper-Connection pre-mix for small-M BF16 CUDA decode/verify (M <= 16).
        if (
            1 <= (batch * seq_len) <= 16
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not x.requires_grad
        ):
            hc_norm_w = self._resolve_plain_resident_linear_weight(self.hc_norm, x.device)
            w_dn = self._resolve_plain_resident_linear_weight(self.input_mix_weight_down, x.device)
            w_up = self._resolve_plain_resident_linear_weight(self.input_mix_weight_up, x.device)
            w_inj = self._resolve_plain_resident_linear_weight(self.block_inject_weight, x.device)
            if (
                hc_norm_w is not None and hc_norm_w.dtype in (torch.bfloat16, torch.float32)
                and w_dn is not None and w_up is not None
                and (not self.has_inject or w_inj is not None)
                and w_dn.dtype == torch.bfloat16
                and w_up.dtype == torch.bfloat16
                and (w_inj is None or w_inj.dtype == torch.bfloat16)
            ):
                hc_pre_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_hc_pre_mix_bf16", x.device)
                if hc_pre_op is not None:
                    return hc_pre_op(
                        x,
                        hc_norm_w,
                        w_dn,
                        w_up,
                        w_inj,
                        eps=self.hc_norm.eps,
                        norm_add_one=bool(self.hc_norm.add),
                    )

        xn = self.hc_norm(x)
        xn_flat = xn.reshape(batch, seq_len, c * d)
        inv_c = 1.0 / self.hc_count

        # Fast pure-PyTorch fused path: combine (W_down; W_inject) into ONE F.linear and bypass
        # per-call wrapper overhead for resident plain tensors (zero numerical change).
        if (
            self.has_inject
            and self._is_plain_resident_linear(self.input_mix_weight_down, x.device)
            and self._is_plain_resident_linear(self.block_inject_weight, x.device)
            and self._is_plain_resident_linear(self.input_mix_weight_up, x.device)
        ):
            w_dn = self.input_mix_weight_down.weight
            w_inj = self.block_inject_weight.weight
            w_up = self.input_mix_weight_up.weight
            sig = (
                int(w_dn.data_ptr()),
                _tensor_version_safe(w_dn),
                int(w_inj.data_ptr()),
                _tensor_version_safe(w_inj),
                int(w_up.data_ptr()),
                _tensor_version_safe(w_up),
                x.device,
                x.dtype,
            )
            cached = self._hc_fused_cache
            if cached is not None and cached[0] == sig:
                w_cat, w_up_cast = cached[1], cached[2]
            else:
                w_cat = torch.cat([w_dn.to(dtype=x.dtype), w_inj.to(dtype=x.dtype)], dim=0).contiguous()
                w_up_cast = w_up if w_up.dtype == x.dtype else w_up.to(dtype=x.dtype)
                self._hc_fused_cache = (sig, w_cat, w_up_cast)
            combined = F.linear(xn_flat, w_cat)
            down, inject_raw = combined.split((self.hc_lowrank, self.hc_count), dim=-1)
            inject = inject_raw.float() * inv_c
            lo = F.silu(down.float() * inv_c).to(x.dtype)
            gate = F.linear(lo, w_up_cast).view(batch, seq_len, c, d)
            mixed = (xn.float() * torch.sigmoid(gate.float())).mean(dim=2).to(x.dtype)
            return mixed, inject

        if self.has_inject:
            combined = self.combined_down_inject.forward(xn_flat)
            if combined is NotImplemented:
                down = self.input_mix_weight_down(xn_flat)
                inject_raw = self.block_inject_weight(xn_flat)
            else:
                down, inject_raw = combined.split((self.hc_lowrank, self.hc_count), dim=-1)
            inject = inject_raw.float() * inv_c
        else:
            down = self.input_mix_weight_down(xn_flat)
            inject = None

        return self._mix(xn, down), inject

    def _mix(self, xn, down):
        lo = F.silu(down.float() * (1.0 / self.hc_count)).to(xn.dtype)
        gate = self.input_mix_weight_up(lo).view_as(xn)
        return (xn.float() * torch.sigmoid(gate.float())).mean(dim=2).to(xn.dtype)

    def pre_mix_after_attention(self, x, h, inject):
        down = self.input_mix_weight_down
        if (not isinstance(down, comfy.ops.MixedPrecisionOp) or down.quant_format != "fp8_hc"
                or not down.can_run_packed_linear()
                or x.dtype not in (torch.float32, torch.bfloat16) or x.device.type not in ("cpu", "cuda")
                or x.requires_grad or h.requires_grad or inject.requires_grad or x.shape[-1] % 32
                or not 1 <= x.shape[0] * x.shape[1] <= 16):
            return None
        op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("fp8_hc_down", x.device)
        if op is None:
            return None
        norm = comfy.model_management.cast_to_device(self.hc_norm.weight, x.device, torch.float32)
        with comfy.ops.CastBiasWeightContext(
            down, dtype=down.weight.dtype, device=x.device, compute_dtype=x.dtype, want_requant=True, offloadable=True
        ) as (weight, _):
            if not isinstance(weight, comfy.ops.QuantizedTensor):
                return None
            x, xn, lo = op(x, h.unsqueeze(0), inject, norm, *weight.layout_cls.get_plain_tensors(weight),
                           eps=self.hc_norm.eps, allow_pdl=self.allow_pdl)
        next_inject = self.block_inject_weight(xn.flatten(-2)).float() * (1.0 / self.hc_count)
        return x, self._mix(xn, lo), next_inject

    def post_combine(
        self,
        x: torch.Tensor,
        block_out: torch.Tensor,
        inject: torch.Tensor,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and block_out.is_cuda
            and block_out.dtype == torch.bfloat16
            and inject.is_cuda
            and inject.dtype in (torch.float32, torch.bfloat16)
            and not x.requires_grad
            and not block_out.requires_grad
        ):
            hc_post_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_hc_post_combine_bf16", x.device)
            if hc_post_op is not None:
                out_t = x if (inplace and x.is_contiguous()) else None
                return hc_post_op(x, block_out, inject, out=out_t)
        w = (2.0 * torch.sigmoid(inject)).to(x.dtype).unsqueeze(-1)
        return x + block_out.unsqueeze(2) * w


def convert_qwen4_hc_to_w8a8_g32(model):
    """Convert HC projections in place between requests, keeping existing DynamicVRAM allocations."""
    comfy.model_management.invalidate_model_cuda_graphs(model)
    for hc in model.modules():
        if not isinstance(hc, HyperConnection):
            continue
        hc._hc_fused_cache = None
        for name in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
            linear = getattr(hc, name)
            if linear is None or getattr(linear, "quant_format", None) == "w8a8_g32":
                continue
            weight = linear.weight.detach()
            if isinstance(weight, comfy.ops.QuantizedTensor):
                weight = weight.dequantize()
            adapter = comfy.ops.W8A8G32LinearAdapter.from_float_weight(weight)
            if not isinstance(linear, comfy.ops.MixedPrecisionOp):
                ops = comfy.ops.mixed_precision_ops(compute_dtype=weight.dtype)
                original = linear
                linear = ops.Linear(original.in_features, original.out_features, bias=False, device=weight.device)
                if hasattr(original, "_v"):
                    linear._v = original._v
                    linear._pin_state = original._pin_state
                    linear.comfy_cast_weights = True
                setattr(hc, name, linear)
            linear.set_g32_adapter(adapter)
            if hasattr(linear, "_v"):
                linear._v_signature = linear._v_weight = None
                # Existing host pins still contain the previous weight layout.
                for subset in ("weights", "weights-loaded", "weights-fast"):
                    pin = getattr(linear, "_pins", {}).get(subset, {}).get("pin")
                    if pin is not None:
                        comfy.memory_management.interpret_gathered_like([linear.weight], pin)[0].copy_(linear.weight)
        if hc.has_inject:
            pair = (hc.input_mix_weight_down, hc.block_inject_weight)
            if hc.combined_down_inject.linears != pair or hc.combined_down_inject._v_weight is not None:
                hc.combined_down_inject = comfy.ops.CombinedLinear(pair)


# ==============================================================================
# GatedDeltaNet (Linear Attention with Sigmoid Output Norm Gate)
# ==============================================================================

class RMSNormSigmoidGated(RMSNorm):
    """Gated RMSNorm with plain weight ``w`` (NO +1) and Qwen 4 ``sigmoid(gate)``."""

    def __init__(self, dim: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__(dim, eps=eps, add=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * torch.sigmoid(gate.float()).to(x.dtype)


def _l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
):
    """Chunkwise WY Gated Delta Rule in fp32 with exact ``rms_norm_eps`` L2-norm and ``initial_state``."""
    initial_dtype = query.dtype
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    query = _l2_norm(query, eps)
    key = _l2_norm(key, eps)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1.0 / (k_head_dim ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, device=value.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.to(device=value.device, dtype=torch.float32).clone()
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(batch_size, num_heads, -1, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


@dataclass
class Qwen4LinearKV(FixedKV):
    """DeltaNet recurrent/conv state on the FixedKV interface for KVCacheModel & ModelState."""

    # `qwen4_gdn_decode_f32` credits CREDIT_DELTA for the FP32 recurrent state when seq_len == 1.
    prefetch_credit = "delta"

    def prepare(self, num_tokens):
        pass

    @property
    def conv_state(self):
        return self.key

    @property
    def recurrent_state(self):
        return self.value

    def prefetch_region_state(self, seq_len, device=None):
        """O(1) DeltaNet recurrent state descriptor metadata for `qwen4_gdn_decode_f32`."""
        if seq_len != 1:
            return ()
        state = self._live_tensor("value", device=device)
        if state is None or not state.is_contiguous() or state.dtype != torch.float32:
            return None
        return (state.data_ptr(), 0, 1, state.numel() * state.element_size(), state.stride(), (state.shape, state.dtype))

    def prefetch_regions(self, seq_len, device=None):
        if seq_len != 1:
            return []
        state = self._live_tensor("value", device=device)
        if state is None or not state.is_contiguous() or state.dtype != torch.float32:
            return None
        return [(state.data_ptr(), state.numel() * state.element_size())]


def _commit_gdn(conv_state, state, inputs, n_accept):
    proj, k, updates, decay = inputs
    for t in range(n_accept):
        state.mul_(decay[:, t, :, None, None]).add_(k[:, t, :, :, None] * updates[t].unsqueeze(-2))
    length = conv_state.shape[-1]
    if length:
        tail = proj[:, max(0, n_accept - length):n_accept].transpose(1, 2)
        conv_state.copy_(torch.cat((conv_state[..., n_accept:], tail), dim=-1))


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        hidden = config.hidden_size
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.conv_kernel_size
        self.rms_norm_eps = config.rms_norm_eps

        self.key_dim = self.num_key_heads * self.key_head_dim
        self.value_dim = self.num_value_heads * self.value_head_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = ops.Linear(hidden, self.conv_dim, bias=False, device=device, dtype=dtype)
        self.in_proj_z = ops.Linear(hidden, self.value_dim, bias=False, device=device, dtype=dtype)
        self.combined_qkvz = comfy.ops.CombinedLinear((self.in_proj_qkv, self.in_proj_z))
        self.in_proj_b = ops.Linear(hidden, self.num_value_heads, bias=False, device=device, dtype=dtype)
        self.in_proj_a = ops.Linear(hidden, self.num_value_heads, bias=False, device=device, dtype=dtype)
        self.out_proj = ops.Linear(self.value_dim, hidden, bias=False, device=device, dtype=dtype)

        self.dt_bias = nn.Parameter(torch.empty(self.num_value_heads, device=device, dtype=dtype))
        self.A_log = nn.Parameter(torch.empty(self.num_value_heads, device=device, dtype=dtype))

        self.conv1d = ops.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            device=device,
            dtype=dtype,
        )

        # Qwen 4: plain weight w (NO +1) and sigmoid(z) gate
        self.norm = RMSNormSigmoidGated(self.value_head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self._ba_fused_cache: Optional[tuple[Any, torch.Tensor]] = None

    def _apply(self, fn, recurse=True):
        self._ba_fused_cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self._ba_fused_cache = None
        return super()._load_from_state_dict(state_dict, prefix, *args)

    def _decay_parameters(self, device):
        if (
            self.A_log.device == device and self.dt_bias.device == device
            and self.A_log.dtype == self.dt_bias.dtype
            and self.A_log.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return self.A_log, self.dt_bias
        return (
            comfy.model_management.cast_to_device(self.A_log, device, torch.float32),
            comfy.model_management.cast_to_device(self.dt_bias, device, torch.float32),
        )

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[Qwen4LinearKV] = None,
        *,
        gdn_commits: Optional[list] = None,
        **kwargs,
    ):
        batch_size, seq_len, _ = x.shape

        # Shared G32 activation quantization across in_proj_qkv + in_proj_z.
        shared_qkvz = comfy.ops.g32_linear_group_forward(x, (self.in_proj_qkv, self.in_proj_z))
        if shared_qkvz is not None:
            proj, z = shared_qkvz
        else:
            qkvz = self.combined_qkvz.forward(x)
            if qkvz is NotImplemented:
                proj = self.in_proj_qkv(x)
                z = self.in_proj_z(x)
            else:
                proj, z = qkvz.split((self.conv_dim, self.value_dim), dim=-1)

        if (
            not x.requires_grad
            and HyperConnection._is_plain_resident_linear(self.in_proj_b, x.device)
            and HyperConnection._is_plain_resident_linear(self.in_proj_a, x.device)
        ):
            wb = self.in_proj_b.weight
            wa = self.in_proj_a.weight
            ba_sig = (
                int(wb.data_ptr()),
                _tensor_version_safe(wb),
                int(wa.data_ptr()),
                _tensor_version_safe(wa),
                x.device,
                x.dtype,
            )
            ba_cached = self._ba_fused_cache
            if ba_cached is not None and ba_cached[0] == ba_sig:
                w_ba = ba_cached[1]
            else:
                with torch.inference_mode(False), torch.no_grad():
                    w_ba = torch.cat([wb.to(dtype=x.dtype), wa.to(dtype=x.dtype)], dim=0).contiguous()
                self._ba_fused_cache = (ba_sig, w_ba)
            ba = None
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and 1 <= int(x.shape[0] * x.shape[1]) <= 16
                and (int(x.shape[-1]) % 8) == 0
                and w_ba.dtype == torch.bfloat16
            ):
                bf16_sm_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", x.device)
                if bf16_sm_op is not None:
                    ba = bf16_sm_op(x, w_ba)
            if ba is None:
                ba = F.linear(x, w_ba)
            b, a = ba.split((self.num_value_heads, self.num_value_heads), dim=-1)
        elif (
            not x.requires_grad
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and 1 <= int(x.shape[0] * x.shape[1]) <= 16
            and (int(x.shape[-1]) % 8) == 0
            and (wb := HyperConnection._resolve_plain_resident_linear_weight(self.in_proj_b, x.device)) is not None
            and (wa := HyperConnection._resolve_plain_resident_linear_weight(self.in_proj_a, x.device)) is not None
            and wb.dtype == torch.bfloat16
            and wa.dtype == torch.bfloat16
            and (bf16_sm_op := comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", x.device)) is not None
        ):
            b = bf16_sm_op(x, wb)
            a = bf16_sm_op(x, wa)
        else:
            b = self.in_proj_b(x)
            a = self.in_proj_a(x)

        mixed_qkv = proj.transpose(1, 2)  # [B, conv_dim, S]
        hist_len = self.conv_kernel_size - 1
        counters = getattr(self, "_exec_counters", None)

        verifying = gdn_commits is not None
        verified = False
        if verifying and (
            x.device.type == "cpu" or (
                x.is_cuda and x.dtype == torch.bfloat16 and self.key_head_dim == 128
                and self.value_head_dim % 16 == 0 and hist_len <= 7
            )
        ):
            verify = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_verify_causal_m", x.device)
            commit = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_commit_prefix", x.device)
            if verify is not None and commit is not None:
                with comfy.ops.CastBiasWeightContext(self.conv1d, mixed_qkv, offloadable=True) as (w_conv, b_conv):
                    if b_conv is None and w_conv.dtype == proj.dtype:
                        a_log_t, dt_bias_t = self._decay_parameters(x.device)
                        core_attn_out, inputs = verify(
                            proj, a, b, a_log_t, dt_bias_t,
                            w_conv, past_key_value.conv_state, past_key_value.recurrent_state, eps=self.rms_norm_eps,
                        )
                        gdn_commits.append((past_key_value, commit, inputs))
                        verified = True
                        if counters is not None:
                            if x.is_cuda:
                                counters.gdn_fused_decode_cuda_calls += 1
                            else:
                                counters.gdn_eager_decode_calls += 1

        used_fused_conv = verified
        if (
            not verified
            and seq_len == 1
            and 1 <= batch_size <= 16
            and past_key_value is not None
            and past_key_value.index > 0
            and hist_len > 0
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            conv_step_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_conv1d_step_bf16", x.device)
            if conv_step_op is not None:
                with comfy.ops.CastBiasWeightContext(self.conv1d, mixed_qkv, offloadable=True) as (w_conv, b_conv):
                    if b_conv is None:
                        mixed_qkv = conv_step_op(proj, past_key_value.conv_state, w_conv)
                        used_fused_conv = True

        if not used_fused_conv:
            if past_key_value is not None:
                if hist_len > 0:
                    if past_key_value.index > 0:
                        conv_in = torch.cat([past_key_value.conv_state.to(mixed_qkv.dtype), mixed_qkv], dim=-1)
                    else:
                        conv_in = F.pad(mixed_qkv, (hist_len, 0))
                    if not verifying:
                        past_key_value.conv_state.copy_(conv_in[:, :, -hist_len:].to(past_key_value.conv_state.dtype))
                else:
                    conv_in = mixed_qkv
                with comfy.ops.CastBiasWeightContext(self.conv1d, conv_in, offloadable=True) as (w_conv, b_conv):
                    if seq_len == 1 and conv_in.device.type == "cpu" and conv_in.dtype == torch.bfloat16 and b_conv is None:
                        # Match causal verification, which rounds to BF16 after SiLU.
                        conv = (conv_in.float() * w_conv[:, 0].float()).sum(-1, keepdim=True)
                        mixed_qkv = F.silu(conv).to(conv_in.dtype)
                    else:
                        mixed_qkv = F.silu(F.conv1d(conv_in, w_conv, b_conv, stride=1, padding=0, groups=self.conv_dim))
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])
            mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, S, conv_dim]

        if not verified:
            query, key, value = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)

            query = query.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
            key = key.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
            value = value.reshape(batch_size, seq_len, self.num_value_heads, self.value_head_dim)

        used_fused_gdn = verified
        if (
            not verified
            and seq_len == 1
            and 1 <= batch_size <= 16
            and past_key_value is not None
            and past_key_value.index > 0
            and x.is_cuda
            and past_key_value.recurrent_state.dtype == torch.float32
        ):
            gdn_dec_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_decode_f32", x.device)
            if gdn_dec_op is not None:
                a_log_t, dt_bias_t = self._decay_parameters(x.device)
                core_attn_out = gdn_dec_op(
                    query,
                    key,
                    value,
                    a,
                    b,
                    a_log_t,
                    dt_bias_t,
                    past_key_value.recurrent_state,
                    eps=self.rms_norm_eps,
                    out_dtype=x.dtype,
                )
                used_fused_gdn = True
                if counters is not None and hasattr(counters, "gdn_fused_decode_cuda_calls"):
                    counters.gdn_fused_decode_cuda_calls += 1

        if not used_fused_gdn:
            g_decay = -comfy.model_management.cast_to_device(self.A_log, x.device, torch.float32).exp()
            dt_bias = comfy.model_management.cast_to_device(self.dt_bias, x.device, torch.float32)

            beta = b.float().sigmoid()
            g = g_decay * F.softplus(a.float() + dt_bias)

            if self.num_value_heads != self.num_key_heads:
                rep = self.num_value_heads // self.num_key_heads
                query = query.unsqueeze(3).expand(batch_size, seq_len, self.num_key_heads, rep, self.key_head_dim).reshape(
                    batch_size, seq_len, self.num_value_heads, self.key_head_dim
                )
                key = key.unsqueeze(3).expand(batch_size, seq_len, self.num_key_heads, rep, self.key_head_dim).reshape(
                    batch_size, seq_len, self.num_value_heads, self.key_head_dim
                )

            if verifying:
                # Portable fallback for other head sizes and devices.
                q = _l2_norm(query.float(), self.rms_norm_eps) * (self.key_head_dim ** -0.5)
                k = _l2_norm(key.float(), self.rms_norm_eps)
                decay = g.exp()
                state = past_key_value.recurrent_state
                updates, outputs = [], []
                for t in range(seq_len):
                    kt = k[:, t, :, :, None]
                    state = state * decay[:, t, :, None, None]
                    delta = (value[:, t].float() - (state * kt).sum(-2)) * beta[:, t, :, None]
                    state = state + kt * delta.unsqueeze(-2)
                    updates.append(delta)
                    outputs.append((state * q[:, t, :, :, None]).sum(-2))
                core_attn_out = torch.stack(outputs, dim=1).to(x.dtype)
                gdn_commits.append((past_key_value, _commit_gdn, (proj, k, updates, decay)))
            elif seq_len == 1:
                q_t = _l2_norm(query[:, 0].float(), self.rms_norm_eps) * (self.key_head_dim ** -0.5)
                k_t = _l2_norm(key[:, 0].float(), self.rms_norm_eps)
                v_t = value[:, 0].float()
                g_t = g[:, 0].exp()
                beta_t = beta[:, 0]
                if past_key_value is not None and past_key_value.index > 0:
                    state = past_key_value.recurrent_state.float()
                else:
                    state = torch.zeros(
                        (batch_size, self.num_value_heads, self.key_head_dim, self.value_head_dim),
                        device=x.device,
                        dtype=torch.float32,
                    )
                state = state * g_t[..., None, None]
                kv_mem = (state * k_t[..., :, None]).sum(dim=-2)
                delta = (v_t - kv_mem) * beta_t[..., None]
                state = state + k_t[..., :, None] * delta[..., None, :]
                out_t = (state * q_t[..., :, None]).sum(dim=-2)
                if past_key_value is not None:
                    past_key_value.recurrent_state.copy_(state.to(past_key_value.recurrent_state.dtype))
                core_attn_out = out_t.unsqueeze(1).to(x.dtype)
                if counters is not None and hasattr(counters, "gdn_eager_decode_calls"):
                    counters.gdn_eager_decode_calls += 1
            else:
                init_state = (
                    past_key_value.recurrent_state
                    if (past_key_value is not None and past_key_value.index > 0)
                    else None
                )
                core_attn_out, last_recurrent_state = _chunk_gated_delta_rule(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    eps=self.rms_norm_eps,
                    initial_state=init_state,
                    output_final_state=past_key_value is not None,
                )
                if past_key_value is not None and last_recurrent_state is not None:
                    past_key_value.recurrent_state.copy_(last_recurrent_state.to(past_key_value.recurrent_state.dtype))

        if (
            core_attn_out.is_cuda
            and not core_attn_out.requires_grad
            and self.norm.weight.device == core_attn_out.device
            and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
            and (self.value_head_dim % 32) == 0
            and comfy.ops.is_g32_prequant_eligible(self.out_proj, core_attn_out.device)
        ):
            gdn_ngq_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op(
                "qwen4_gdn_norm_gate_quant_g32_i8", core_attn_out.device
            )
            if gdn_ngq_op is not None:
                q_i8x4, q_sc = gdn_ngq_op(core_attn_out, z, self.norm.weight, eps=self.norm.eps)
                fused_out = comfy.ops.g32_linear_prequant_forward(
                    self.out_proj, q_i8x4, q_sc, (batch_size, seq_len), x.dtype, counters=counters
                )
                if fused_out is not None:
                    return fused_out, past_key_value

        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.value_head_dim),
            z.reshape(-1, self.value_head_dim),
        )
        output = self.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))
        return output, past_key_value


# ==============================================================================
# Full Attention + QSA K-Pool Block-Sparse Attention
# ==============================================================================

@dataclass
class QSAKVCache(FixedKVCache):
    """FixedKVCache extended with QSA raw indexer keys, pooled keys, and 3D M-RoPE positions."""
    k_raw: Optional[torch.Tensor] = None
    k_pool: Optional[torch.Tensor] = None
    pos_raw: Optional[torch.Tensor] = None
    compress_ratio: int = 0

    tail: Optional[torch.Tensor] = None
    scales: Optional[torch.Tensor] = None
    k_sink: Optional[torch.Tensor] = None
    v_sink: Optional[torch.Tensor] = None
    k_scale: Optional[torch.Tensor] = None
    v_scale: Optional[torch.Tensor] = None

    @property
    def capacity(self):
        if self.tail is not None:
            return self.key.shape[2] + self.tail.shape[3]
        return self.key.shape[2] + (self.k_sink.shape[2] if self.k_sink is not None else 0)

    def materialize(self, length):
        sink = self.key.shape[2]
        if length <= sink:
            return self.key[:, :, :length], self.value[:, :, :length]
        rows = comfy_kitchen.kv_int8_dequantize(
            self.tail[..., :length - sink, :], self.scales[..., :length - sink, :], out_dtype=self.key.dtype
        )
        return torch.cat((self.key, rows[0]), dim=2), torch.cat((self.value, rows[1]), dim=2)

    def quantize_graph_row(self, keys, values, position):
        # Graph eligibility requires a complete sink. Re-read the quantized row
        # before attention so M=1 and every verify position see identical KV.
        pos = position.long()
        slot = pos - self.key.shape[2]
        packed, scales = comfy_kitchen.kv_int8_quantize(
            torch.stack((keys.index_select(2, pos), values.index_select(2, pos)))
        )
        self.tail.index_copy_(3, slot, packed)
        self.scales.index_copy_(3, slot, scales)
        rows = comfy_kitchen.kv_int8_dequantize(packed, scales, out_dtype=keys.dtype)
        keys.index_copy_(2, pos, rows[0])
        values.index_copy_(2, pos, rows[1])


    def append(self, xk, xv):
        if self.tail is not None:
            end = self.index + xk.shape[2]
            sink = self.key.shape[2]
            count = max(0, min(end, sink) - self.index)
            if count:
                self.key[:, :, self.index:self.index + count] = xk[:, :, :count]
                self.value[:, :, self.index:self.index + count] = xv[:, :, :count]
            if end > sink:
                packed, scales = comfy_kitchen.kv_int8_quantize(torch.stack((xk[:, :, count:], xv[:, :, count:])))
                slots = slice(max(0, self.index - sink), end - sink)
                self.tail[..., slots, :] = packed
                self.scales[..., slots, :] = scales
            return self.materialize(end)
        if self.k_sink is None:
            return super().append(xk, xv)
        end = self.index + xk.shape[2]
        prefix = self.k_sink.shape[2]
        split = max(0, min(prefix, end) - self.index)
        results = []
        for x, sink, tail, scales in (
            (xk, self.k_sink, self.key, self.k_scale), (xv, self.v_sink, self.value, self.v_scale)
        ):
            if split:
                sink[:, :, self.index:self.index + split] = x[:, :, :split]
            if end > prefix:
                rows = slice(max(self.index - prefix, 0), end - prefix)
                data = x[:, :, split:].float().nan_to_num().clamp_(-65504, 65504)
                scale = data.abs().amax(-1) * (1.0 / 127.0)
                scales[:, :, rows] = scale
                inv = torch.where(scale > 0, scale.reciprocal(), 0)
                tail[:, :, rows] = (data * inv.unsqueeze(-1)).round().clamp_(-127, 127).to(torch.int8)
            if self.index == 0:
                results.append(x)
            else:
                n = max(0, end - prefix)
                decoded = tail[:, :, :n].float() * scales[:, :, :n, None]
                results.append(torch.cat((sink[:, :, :end], decoded.to(x.dtype)), 2))
        return tuple(results)

    def state_tensors(self):
        out = super().state_tensors()
        if self.tail is not None:
            out["tail"] = (self, "tail")
            out["scales"] = (self, "scales")
        if self.k_sink is not None:
            for name in ("k_sink", "v_sink", "k_scale", "v_scale"):
                out[name] = (self, name)
        if self.k_raw is not None:
            out["k_raw"] = (self, "k_raw")
            out["k_pool"] = (self, "k_pool")
            out["pos_raw"] = (self, "pos_raw")
        return out

    @classmethod
    def create(
        cls,
        batch: int,
        kv_heads: int,
        capacity: int,
        head_dim: int,
        indexer_head_dim: int,
        compress_ratio: int,
        device,
        dtype,
        shared,
        storage_device=None,
        kv_mode="bf16",
    ):
        sdev = device if storage_device is None else storage_device
        mode = kv_mode.lower().replace("+", "_")
        if mode not in ("bf16", "int8_sink5", "int8_sink5_g64"):
            raise ValueError(f"Unknown Qwen4 KV cache mode {kv_mode!r}")
        # Use the per-64-channel layout for full precision activations. The
        # fused BF16 append and sparse kernels use one scale per head.
        grouped = mode == "int8_sink5_g64" or (mode == "int8_sink5" and dtype != torch.bfloat16)
        quantized = mode == "int8_sink5" and not grouped
        tail = scales = None
        if grouped and capacity > 5:
            if head_dim % 64:
                raise ValueError("INT8 KV requires a multiple of 64 channels per head")
            shape = (2, batch, kv_heads, capacity - 5)
            tail = torch.zeros((*shape, head_dim), dtype=torch.int8, device=sdev)
            scales = torch.zeros((*shape, head_dim // 64), dtype=torch.float16, device=sdev)
        if quantized and (dtype != torch.bfloat16 or head_dim % 4):
            raise ValueError("INT8 sink5 requires BF16 activations and head_dim divisible by four")
        prefix = min(5, capacity) if quantized else 0
        key_len = min(capacity, 5) if grouped else capacity - prefix
        key = torch.zeros((batch, kv_heads, key_len, head_dim), device=sdev,
                          dtype=torch.int8 if quantized else dtype)
        value = torch.zeros_like(key)
        sink = torch.zeros((batch, kv_heads, prefix, head_dim), device=sdev, dtype=dtype) if quantized else None
        scale = torch.zeros(key.shape[:-1], device=sdev, dtype=torch.float32) if quantized else None
        if indexer_head_dim > 0 and compress_ratio > 1:
            k_raw = torch.zeros((batch, capacity, indexer_head_dim), device=sdev, dtype=dtype)
            k_pool = torch.zeros((batch, max(1, capacity // compress_ratio), indexer_head_dim), device=sdev, dtype=dtype)
            pos_raw = torch.zeros((batch, 3, capacity), device=sdev, dtype=torch.long)
        else:
            k_raw = k_pool = pos_raw = None
        return cls(
            key,
            value,
            0,
            *shared,
            k_raw=k_raw,
            k_pool=k_pool,
            pos_raw=pos_raw,
            compress_ratio=compress_ratio,
            tail=tail, scales=scales,
            k_sink=sink,
            v_sink=torch.zeros_like(sink) if quantized else None,
            k_scale=scale,
            v_scale=torch.zeros_like(scale) if quantized else None,
        )


class QSAIndexer(nn.Module):
    """Lightning Indexer for QSA K-Pool sparse attention (MQA: H_idx Q heads, 1 K head)."""

    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_heads = config.indexer_n_heads
        self.head_dim = config.indexer_head_dim
        self.index_qk_proj = ops.Linear(
            config.hidden_size,
            (self.num_heads + 1) * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.q_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.k_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)


class Qwen4Attention(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.inner_size = self.num_heads * self.head_dim
        self.rotary_dim = int(self.head_dim * config.partial_rotary_factor)
        self.rope_theta = config.rope_theta
        self.mrope_section = config.mrope_section
        self.compress_ratio = config.indexer_compress_ratio
        self.indexer_budget = config.indexer_budget
        self.kv_cache_mode = config.kv_cache_mode

        # Interleaved [Q | gate] per head
        self.q_proj = ops.Linear(config.hidden_size, self.inner_size * 2, bias=config.qkv_bias, device=device, dtype=dtype)
        self.k_proj = ops.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.qkv_bias, device=device, dtype=dtype)
        self.v_proj = ops.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.qkv_bias, device=device, dtype=dtype)
        self.combined_qkv = comfy.ops.CombinedLinear((self.q_proj, self.k_proj, self.v_proj))
        self.o_proj = ops.Linear(self.inner_size, config.hidden_size, bias=False, device=device, dtype=dtype)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.comfy_attention = ComfyAttention()

        if config.indexer_n_heads > 0 and config.indexer_head_dim > 0:
            self.indexer = QSAIndexer(config, device=device, dtype=dtype, ops=ops)
        else:
            self.indexer = None
        self._rope_inv_freq_cache: dict[str, torch.Tensor] = {}

    def _get_rope_inv_freq(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        inv = self._rope_inv_freq_cache.get(key)
        if inv is None:
            with torch.inference_mode(False), torch.no_grad():
                theta_num = torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float32)
                inv = (1.0 / (float(self.rope_theta) ** (theta_num / float(self.rotary_dim)))).contiguous()
            self._rope_inv_freq_cache[key] = inv
        return inv

    def init_kv_cache(self, batch, capacity, device, dtype, shared, storage_device=None, kv_mode=None):
        if QSAKVCache not in shared:
            shared[QSAKVCache] = QSAKVCache.shared(batch, device)
        idx_dim = self.indexer.head_dim if self.indexer is not None else 0
        return QSAKVCache.create(
            batch,
            self.num_kv_heads,
            capacity,
            self.head_dim,
            idx_dim,
            self.compress_ratio if self.indexer is not None else 0,
            device,
            dtype,
            shared[QSAKVCache],
            storage_device=storage_device,
            kv_mode=self.kv_cache_mode if kv_mode is None else kv_mode,
        )

    def graph_cache_signature(self, cache, device):
        if cache.key is None or cache.value is None or cache.key.dtype != cache.value.dtype:
            return None
        if cache.key.dtype not in (torch.bfloat16, torch.int8) or cache.key.shape != cache.value.shape:
            return None
        if self.q_norm.weight.device != device or self.k_norm.weight.device != device:
            return None
        if cache.key.dtype == torch.bfloat16 and cache.k_sink is not None:
            return None
        if cache.tail is not None and cache.index < cache.key.shape[2]:
            return None
        required = ["qwen4_qsa_qknorm_rope_kv_bf16"]
        if cache.key.dtype == torch.int8:
            if (cache.k_sink is None or cache.v_sink is None or cache.k_sink.shape != cache.v_sink.shape
                    or cache.k_sink.shape[2] != min(5, cache.capacity)
                    or cache.k_scale is None or cache.v_scale is None
                    or cache.k_scale.shape != cache.key.shape[:-1] or cache.v_scale.shape != cache.k_scale.shape):
                return None
            required.extend(("qwen4_kv_append_int8_sink5_step", "qsa_sparse_decode"))
        if self.indexer is not None and self.indexer_budget >= self.compress_ratio > 1:
            if self.indexer.k_layernorm.weight.device != device or self.indexer.q_layernorm.weight.device != device:
                return None
            if cache.k_raw is None or cache.k_pool is None or cache.pos_raw is None:
                return None
            required.append("qwen4_qsa_indexer_update_step_bf16")
            if cache.k_sink is None and cache.capacity > self.indexer_budget:
                required.append("qsa_sparse_decode")
        if any(comfy.ops.resolve_comfy_kitchen_nvrtc_op(op, device) is None for op in required):
            return None
        signature = []
        for name, (owner, attr) in cache.state_tensors().items():
            t = getattr(owner, attr)
            if t is None or t.device != device or t.is_meta or not t.is_contiguous():
                return None
            if name in ("tail", "scales"):
                if t.dtype != (torch.int8 if name == "tail" else torch.float16):
                    return None
            elif name not in ("key", "value"):
                expected = torch.int64 if name == "pos_raw" else torch.float32 if name.endswith("_scale") else torch.bfloat16
                if t.dtype != expected:
                    return None
            signature.append((name, t.data_ptr(), tuple(t.shape), t.dtype))
        return self.compress_ratio, self.indexer_budget, tuple(signature)

    def _compute_pool_freqs(self, pool_pos: torch.Tensor, device):
        batch = 1
        if pool_pos.ndim == 3:
            batch = pool_pos.shape[0]
            pool_pos = pool_pos.transpose(0, 1).flatten(1)
        freqs = precompute_freqs_cis(
            self.rotary_dim,
            pool_pos,
            self.rope_theta,
            rope_dims=self.mrope_section,
            interleaved_mrope=True,
            device=device,
        )
        return tuple(t.reshape(batch, 1, pool_pos.shape[1] // batch, t.shape[-1]) for t in freqs)

    def _expand_position_ids(self, position_ids: Optional[torch.Tensor], start: int, seq_len: int, device) -> torch.Tensor:
        if position_ids is None:
            pos = torch.arange(start, start + seq_len, device=device, dtype=torch.long)
            return pos.unsqueeze(0).expand(3, seq_len).contiguous()
        if position_ids.shape[0] == 1:
            return position_ids.to(device=device, dtype=torch.long).expand(3, seq_len).contiguous()
        return position_ids[:3].to(device=device, dtype=torch.long).contiguous()

    def _gated_o_proj(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if (
            output.is_cuda
            and not output.requires_grad
            and (int(output.shape[-1]) % 32) == 0
            and comfy.ops.is_g32_prequant_eligible(self.o_proj, output.device)
        ):
            fused_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_sigmoid_mul_quant_g32_i8", output.device)
            if fused_op is not None:
                o_i8x4, o_sc = fused_op(output, gate)
                counters = getattr(self, "_exec_counters", None)
                proj_out = comfy.ops.g32_linear_prequant_forward(
                    self.o_proj, o_i8x4, o_sc, tuple(output.shape[:-1]), output.dtype, counters=counters
                )
                if proj_out is not None:
                    return proj_out
        return self.o_proj(output * torch.sigmoid(gate.float()).to(output.dtype))

    def kernel_attend(self, cache, seq_len: int = 1) -> bool:
        """Return True iff graphed decode dispatches `flash_attention_decode_gqa` (which emits CREDIT_KV)."""
        if cache is None or seq_len != 1 or self.head_dim != 256:
            return False
        key = cache._live_tensor("key") if hasattr(cache, "_live_tensor") else getattr(cache, "key", None)
        val = cache._live_tensor("value") if hasattr(cache, "_live_tensor") else getattr(cache, "value", None)
        if key is None or val is None or key.dtype != torch.bfloat16:
            return False
        if getattr(cache, "k_sink", None) is not None or getattr(cache, "tail", None) is not None:
            return False
        use_qsa = self.indexer is not None and self.compress_ratio > 1 and self.indexer_budget >= self.compress_ratio
        if use_qsa and getattr(cache, "capacity", 0) > self.indexer_budget:
            return False
        dev = key.device
        if dev.type != "cuda":
            return False
        if comfy.ops.resolve_comfy_kitchen_nvrtc_op("mt8_butterfly_gqa_verify_m", dev) is not None:
            return False
        return comfy_kitchen is not None and bool(comfy_kitchen.flash_attention_decode_gqa_is_available(dev, key.dtype))

    def _run_attention(self, xq, xk, xv, mask, optimized_attention):
        gqa_kwargs = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
        q, k, v = map(AttentionTensorContainer, (xq, xk, xv))
        return optimized_attention(
            q, k, v, self.num_heads, mask=mask, skip_reshape=True,
            preferred_attention=self.comfy_attention, **gqa_kwargs
        )

    def _decode(self, x, qg, xk, xv, cache, use_qsa, positions, lengths, rope_pos, rope_cs, kv_arange):
        batch, steps, _ = x.shape
        positions = positions.reshape(batch, steps)
        lengths = positions + 1 if lengths is None else lengths.reshape(batch, steps)
        rope_cs = rope_cs.reshape(batch, steps, 2, self.rotary_dim // 2)
        quantized = cache.k_sink is not None
        if cache.tail is not None:
            keys, values = cache.materialize(cache.capacity)
        else:
            keys, values = cache.key, cache.value
        sparse = quantized or (use_qsa and cache.capacity > self.indexer_budget)
        norm_kv = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_qknorm_rope_kv_bf16", x.device)
        if quantized:
            append = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_kv_append_int8_sink5_step", x.device)
        if sparse:
            attend = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qsa_sparse_decode", x.device)
        index_q = None
        if use_qsa:
            update = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_indexer_update_step_bf16", x.device)
            rope_pos = rope_pos.reshape(batch, steps, 3)
            proj = self.indexer.index_qk_proj
            linear = None
            if (x.is_cuda and batch * steps <= 16 and x.shape[-1] % 8 == 0
                    and (weight := HyperConnection._resolve_plain_resident_linear_weight(proj, x.device)) is not None and weight.dtype == torch.bfloat16):
                linear = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", x.device)
            qk = linear(x, weight) if linear is not None else proj(x)
            width = self.indexer.head_dim
            raw_q, raw_k = qk.split((self.indexer.num_heads * width, width), dim=-1)
            if sparse:
                index_q = self.indexer.q_layernorm(raw_q.reshape(batch, steps, -1, width)).transpose(1, 2)
                cos, sin = rope_cs.unbind(2)
                freqs = (torch.cat((cos, cos), -1)[:, None], sin[:, None], -sin[:, None])
                index_q, _ = apply_partial_rope(index_q, index_q, freqs, self.rotary_dim)

        outputs, gates = [], []
        for step in range(steps):
            pos = positions[:, step]
            seq_lens = lengths[:, step]
            result = norm_kv(
                qg[:, step], xk[:, step], xv[:, step], self.q_norm.weight, self.k_norm.weight,
                rope_cs[:, step] if batch > 1 else rope_cs[0, step],
                None if quantized else keys, None if quantized else values, pos,
                num_heads=self.num_heads, num_kv_heads=self.num_kv_heads, head_dim=self.head_dim,
                rotary_dim=self.rotary_dim, eps=self.q_norm.eps, norm_add_one=bool(self.q_norm.add),
                q_gate_split=True, return_kv=quantized,
            )
            xq, gate = result[:2]
            if cache.tail is not None:
                cache.quantize_graph_row(keys, values, pos)
            if quantized:
                append(result[2], result[3], cache.k_sink, cache.v_sink, cache.key.view(torch.int32),
                       cache.k_scale, cache.value.view(torch.int32), cache.v_scale, pos)
            if use_qsa:
                update(
                    raw_k[:, step], cache.k_raw, cache.pos_raw, cache.k_pool, self.indexer.k_layernorm.weight,
                    self._get_rope_inv_freq(x.device), pos, rope_pos[:, step], compress_ratio=self.compress_ratio,
                    mrope_section=tuple(self.mrope_section), mrope_interleaved=True, eps=self.indexer.k_layernorm.eps,
                )
            if sparse:
                out = attend(
                    xq, keys, values, index_q[:, :, step] if use_qsa else None,
                    cache.k_pool if use_qsa else None, seq_lens, self.compress_ratio, self.indexer_budget,
                    k_sink=cache.k_sink, v_sink=cache.v_sink, k_scale=cache.k_scale, v_scale=cache.v_scale,
                )
            elif (x.is_cuda and self.head_dim == 256 and comfy_kitchen is not None
                  and comfy_kitchen.flash_attention_decode_gqa_is_available(x.device, x.dtype)):
                out = comfy_kitchen.flash_attention_decode_gqa(xq, keys, values, seq_lens.int())
            else:
                if kv_arange is None:
                    kv_arange = torch.arange(cache.capacity, device=x.device)
                valid = kv_arange < seq_lens.view(batch, 1, 1, 1)
                out = F.scaled_dot_product_attention(
                    xq, keys, values, attn_mask=valid, enable_gqa=self.num_heads != self.num_kv_heads,
                ).reshape(batch, 1, self.inner_size)
            if steps == 1:
                return self._gated_o_proj(out, gate)
            outputs.append(out)
            gates.append(gate)
        return self._gated_o_proj(torch.cat(outputs, 1), torch.cat(gates, 1))

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis=None,
        optimized_attention=None,
        past_key_value: Optional[QSAKVCache] = None,
        position_ids: Optional[torch.Tensor] = None,
        has_padding_mask: bool = False,
        graph_kv_pos: Optional[torch.Tensor] = None,
        graph_kv_seqlen: Optional[torch.Tensor] = None,
        graph_rope_pos: Optional[torch.Tensor] = None,
        graph_rope_cs: Optional[torch.Tensor] = None,
        graph_kv_arange: Optional[torch.Tensor] = None,
        verifying: bool = False,
    ):
        batch_size, seq_length, _ = x.shape

        # Shared G32 activation quantization across q_proj + k_proj + v_proj.
        shared_qkv = comfy.ops.g32_linear_group_forward(x, (self.q_proj, self.k_proj, self.v_proj))
        if shared_qkv is not None:
            qg, xk, xv = shared_qkv
        else:
            qkv = self.combined_qkv.forward(x)
            if qkv is NotImplemented:
                qg = self.q_proj(x)
                xk = self.k_proj(x)
                xv = self.v_proj(x)
            else:
                kv_size = self.num_kv_heads * self.head_dim
                qg, xk, xv = qkv.split((self.inner_size * 2, kv_size, kv_size), dim=-1)

        use_qsa = (
            self.indexer is not None
            and self.compress_ratio > 1
            and self.indexer_budget >= self.compress_ratio
        )

        if graph_kv_pos is not None and graph_rope_cs is not None and (
            batch_size > 1 or past_key_value.k_sink is not None or past_key_value.tail is not None
            or (use_qsa and past_key_value.capacity > self.indexer_budget)
            or (seq_length == 1 and not x.is_cuda)
        ):
            return self._decode(
                x, qg, xk, xv, past_key_value, use_qsa, graph_kv_pos, graph_kv_seqlen,
                graph_rope_pos, graph_rope_cs, graph_kv_arange,
            ), past_key_value

        causal_gqa = None
        if (
            batch_size == 1 and past_key_value is not None and not has_padding_mask
            and (seq_length == 1 or verifying)
            and (x.device.type == "cpu" or (x.is_cuda and x.dtype == torch.bfloat16 and self.head_dim == 256))
        ):
            causal_gqa = comfy.ops.resolve_comfy_kitchen_nvrtc_op("mt8_butterfly_gqa_verify_m", x.device)

        # Batched QK normalization, RoPE and cache update on graph-resident positions.
        if (
            graph_kv_pos is not None
            and graph_rope_cs is not None
            and past_key_value is not None
            and seq_length >= 1
            and batch_size == 1
            and not has_padding_mask
            and (x.is_cuda or (x.device.type == "cpu" and causal_gqa is not None))
            and x.dtype == torch.bfloat16
            and past_key_value.key is not None
            and past_key_value.value is not None
            and past_key_value.key.dtype == torch.bfloat16
            and past_key_value.value.dtype == torch.bfloat16
            and self.q_norm.weight.device == x.device
            and self.k_norm.weight.device == x.device
        ):
            qknorm_rope_kv_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_qknorm_rope_kv_bf16", x.device)
            idx_step_op = (
                comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_indexer_update_step_bf16", x.device)
                if (use_qsa and past_key_value.k_raw is not None)
                else None
            )
            indexer_ready = (
                not use_qsa
                or past_key_value.k_raw is None
                or (idx_step_op is not None and graph_rope_pos is not None)
            )
            if qknorm_rope_kv_op is not None and indexer_ready:
                k_raw_all = None
                if use_qsa and past_key_value.k_raw is not None:
                    idx_proj = self.indexer.index_qk_proj
                    qk_idx = None
                    if (
                        1 <= seq_length <= 8
                        and (int(x.shape[-1]) % 8) == 0
                        and (weight := HyperConnection._resolve_plain_resident_linear_weight(idx_proj, x.device)) is not None
                        and weight.dtype == torch.bfloat16
                    ):
                        bf16_sm_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", x.device)
                        if bf16_sm_op is not None:
                            qk_idx = bf16_sm_op(x, weight)
                    if qk_idx is None:
                        qk_idx = idx_proj(x)
                    _, k_raw_all = qk_idx.split(
                        (self.indexer.num_heads * self.indexer.head_dim, self.indexer.head_dim), dim=-1
                    )
                xq, gate = qknorm_rope_kv_op(
                    qg, xk, xv, self.q_norm.weight, self.k_norm.weight,
                    graph_rope_cs.reshape(2, -1) if seq_length == 1 else graph_rope_cs,
                    past_key_value.key, past_key_value.value, graph_kv_pos,
                    num_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim, rotary_dim=self.rotary_dim,
                    eps=self.q_norm.eps, norm_add_one=bool(self.q_norm.add), q_gate_split=True,
                )
                if k_raw_all is not None:
                    idx_step_op(
                        k_raw_all, past_key_value.k_raw, past_key_value.pos_raw, past_key_value.k_pool,
                        self.indexer.k_layernorm.weight, self._get_rope_inv_freq(x.device),
                        graph_kv_pos, graph_rope_pos, compress_ratio=self.compress_ratio,
                        mrope_section=tuple(int(sec) for sec in self.mrope_section),
                        mrope_interleaved=True, eps=self.indexer.k_layernorm.eps,
                    )
                if causal_gqa is not None:
                    output = causal_gqa(
                        xq[0].transpose(0, 1), past_key_value.key[0], past_key_value.value[0], graph_kv_pos[:1].int()
                    ).reshape(1, seq_length, self.inner_size)
                elif (
                    seq_length == 1 and graph_kv_seqlen is not None and self.head_dim == 256 and comfy_kitchen is not None
                    and comfy_kitchen.flash_attention_decode_gqa_is_available(x.device, x.dtype)
                ):
                    output = comfy_kitchen.flash_attention_decode_gqa(
                        xq, past_key_value.key, past_key_value.value, graph_kv_seqlen[-1:]
                    )
                else:
                    if graph_kv_arange is None:
                        graph_kv_arange = torch.arange(past_key_value.capacity, device=x.device)
                    valid = graph_kv_arange <= graph_kv_pos.view(1, 1, seq_length, 1)
                    attn_out = F.scaled_dot_product_attention(
                        xq, past_key_value.key, past_key_value.value,
                        attn_mask=valid, enable_gqa=self.num_heads != self.num_kv_heads,
                    )
                    output = attn_out.transpose(1, 2).reshape(1, seq_length, self.inner_size)
                return self._gated_o_proj(output, gate), past_key_value

        qg = qg.view(batch_size, seq_length, self.num_heads, self.head_dim * 2)
        xq, gate = qg[..., :self.head_dim], qg[..., self.head_dim:]
        gate = gate.reshape(batch_size, seq_length, -1)

        xq = self.q_norm(xq).transpose(1, 2)  # [B, H_q, S, d_h]
        xk = self.k_norm(xk.view(batch_size, seq_length, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        xv = xv.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        xq, xk = apply_partial_rope(xq, xk, freqs_cis, self.rotary_dim)

        start = past_key_value.index if past_key_value is not None else 0
        total_len = start + seq_length
        # Dense block graphs carry one device-side position per row.
        if (
            graph_kv_pos is not None
            and graph_kv_arange is not None
            and past_key_value is not None
            and self.indexer is None
            and (seq_length == 1 or verifying)
            and batch_size == 1
            and not has_padding_mask
        ):
            past_key_value.key.index_copy_(2, graph_kv_pos, xk.to(past_key_value.key.dtype))
            past_key_value.value.index_copy_(2, graph_kv_pos, xv.to(past_key_value.value.dtype))
            if causal_gqa is not None:
                output = causal_gqa(
                    xq[0].transpose(0, 1), past_key_value.key[0], past_key_value.value[0], graph_kv_pos[:1].int()
                ).reshape(1, seq_length, self.inner_size)
                return self._gated_o_proj(output, gate), past_key_value
            valid = graph_kv_arange <= graph_kv_pos.view(1, 1, seq_length, 1)
            neg_inf = torch.finfo(xq.dtype).min / 4
            g_mask = torch.where(
                valid,
                torch.zeros((), dtype=xq.dtype, device=xq.device),
                torch.full((), neg_inf, dtype=xq.dtype, device=xq.device),
            )
            gqa_kwargs = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
            attn_out = F.scaled_dot_product_attention(
                xq,
                past_key_value.key.to(xq.dtype) if past_key_value.key.dtype != xq.dtype else past_key_value.key,
                past_key_value.value.to(xq.dtype) if past_key_value.value.dtype != xq.dtype else past_key_value.value,
                attn_mask=g_mask,
                **gqa_kwargs,
            )
            output = attn_out.transpose(1, 2).reshape(batch_size, seq_length, self.inner_size)
            return self._gated_o_proj(output, gate), past_key_value
        if past_key_value is not None:
            full_k, full_v = past_key_value.append(xk, xv)
        else:
            full_k, full_v = xk, xv

        # Always populate raw indexer keys & newly completed pooled keys so later decode steps see them.
        k_pools = None
        n_pools = 0
        q_idx_raw = None
        if use_qsa:
            R = self.compress_ratio
            idx_dim = self.indexer.head_dim
            idx_heads = self.indexer.num_heads
            qk_idx = self.indexer.index_qk_proj(x)
            q_idx_raw, k_raw_new = qk_idx.split((idx_heads * idx_dim, idx_dim), dim=-1)
            pos_3d = self._expand_position_ids(position_ids, start, seq_length, x.device)

            if past_key_value is not None and past_key_value.k_raw is not None:
                past_key_value.k_raw[:, start:total_len] = k_raw_new.to(past_key_value.k_raw.dtype)
                past_key_value.pos_raw[:, :, start:total_len] = pos_3d
                k_raw_all = past_key_value.k_raw
                pos_all = past_key_value.pos_raw
                p_start = start // R
                p_end = total_len // R
                if p_end > p_start:
                    raw_blocks = k_raw_all[:, p_start * R : p_end * R].view(batch_size, p_end - p_start, R, idx_dim)
                    k_mean = raw_blocks.float().mean(dim=2).to(x.dtype)
                    k_normed = self.indexer.k_layernorm(k_mean).unsqueeze(1)  # [B, 1, n_new, idx_dim]
                    pool_pos = pos_all[:, :, p_start * R : p_end * R : R]
                    pool_freqs = self._compute_pool_freqs(pool_pos, x.device)
                    k_rot, _ = apply_partial_rope(k_normed, k_normed, pool_freqs, self.rotary_dim)
                    past_key_value.k_pool[:, p_start:p_end] = k_rot.squeeze(1).to(past_key_value.k_pool.dtype)
                n_pools = p_end
                k_pools = past_key_value.k_pool[:, :n_pools]
            else:
                n_pools = total_len // R
                if n_pools > 0:
                    raw_blocks = k_raw_new[:, : n_pools * R].view(batch_size, n_pools, R, idx_dim)
                    k_mean = raw_blocks.float().mean(dim=2).to(x.dtype)
                    k_normed = self.indexer.k_layernorm(k_mean).unsqueeze(1)
                    pool_pos = pos_3d[:, : n_pools * R : R]
                    pool_freqs = self._compute_pool_freqs(pool_pos, x.device)
                    k_rot, _ = apply_partial_rope(k_normed, k_normed, pool_freqs, self.rotary_dim)
                    k_pools = k_rot.squeeze(1)

        # Exact dense fast path when QSA is off or every causally visible pool fits in budget.
        k_top = (self.indexer_budget // self.compress_ratio) if use_qsa else 0
        if not use_qsa or n_pools <= k_top:
            if causal_gqa is not None and graph_kv_pos is None:
                output = causal_gqa(xq[0].transpose(0, 1), full_k[0], full_v[0], start).reshape(
                    1, seq_length, self.inner_size
                )
            else:
                output = self._run_attention(xq, full_k, full_v, attention_mask, optimized_attention)
        else:
            R = self.compress_ratio
            idx_dim = self.indexer.head_dim
            idx_heads = self.indexer.num_heads

            q_idx = self.indexer.q_layernorm(
                q_idx_raw.view(batch_size, seq_length, idx_heads, idx_dim)
            ).transpose(1, 2)  # [B, H_idx, S, idx_dim]
            q_idx, _ = apply_partial_rope(q_idx, q_idx, freqs_cis, self.rotary_dim)

            # Unweighted ReLU sum over indexer heads / sqrt(d_idx)
            dots = torch.einsum("bhsd,bpd->bhsp", q_idx.float(), k_pools.float())
            scores = F.relu(dots).sum(dim=1) * (idx_dim ** -0.5)  # [B, S, n_pools]

            ranks = torch.arange(start, total_len, device=x.device)
            vis_pools = (ranks + 1) // R
            select = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qsa_select", x.device)
            if select is not None:
                lengths = (ranks + 1).expand(batch_size, -1).reshape(-1)
                top_idx = select(scores.flatten(0, 1), lengths, R, k_top).long().view(batch_size, seq_length, k_top)
            else:
                visible = torch.arange(n_pools, device=x.device) < vis_pools[:, None]
                order = scores.masked_fill(~visible, -torch.inf).argsort(descending=True, stable=True)
                top_idx = order[..., :k_top].masked_fill(order[..., :k_top] >= vis_pools[:, None], -1)

            if seq_length == 1 and attention_mask is None:
                pages = top_idx[:, 0].sort().values
                selected = (pages.unsqueeze(-1) * R + torch.arange(R, device=x.device)).flatten(1)
                tail = torch.arange(n_pools * R, total_len, device=x.device).expand(batch_size, -1)
                tokens = torch.cat((selected, tail), 1)
                idx = tokens[:, None, :, None].expand(-1, self.num_kv_heads, -1, self.head_dim)
                decode_attn = optimized_attention_for_device(x.device, mask=False, small_input=True)
                output = self._run_attention(xq, full_k.gather(2, idx), full_v.gather(2, idx), None, decode_attn)
            else:
                # Send unused entries to a sentinel column so page zero stays visible when selected.
                pool_keep = torch.zeros((batch_size, seq_length, n_pools + 1), dtype=torch.bool, device=x.device)
                pool_keep.scatter_(-1, top_idx.masked_fill(top_idx < 0, n_pools), True)
                pool_keep = pool_keep[..., :n_pools]
                pool_token_keep = pool_keep.repeat_interleave(R, dim=-1)  # [B, S, n_pools * R]
                if n_pools * R < total_len:
                    pool_token_keep = F.pad(pool_token_keep, (0, total_len - n_pools * R), value=False)

                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)  # [1, total_len]
                tail_start = vis_pools.unsqueeze(1) * R  # [S, 1]
                tail_keep = (k_pos >= tail_start) & (k_pos <= ranks.unsqueeze(1))  # [S, total_len]

                keep = (pool_token_keep | tail_keep.unsqueeze(0)).unsqueeze(1)  # [B, 1, S, total_len]
                neg_inf = torch.finfo(xq.dtype).min / 4
                qsa_mask = torch.zeros((batch_size, 1, seq_length, total_len), dtype=xq.dtype, device=x.device)
                qsa_mask.masked_fill_(~keep, neg_inf)
                if attention_mask is not None:
                    qsa_mask = qsa_mask + attention_mask
                sparse_attn = optimized_attention_for_device(x.device, mask=True, small_input=True)
                output = self._run_attention(xq, full_k, full_v, qsa_mask, sparse_attn)

        return self._gated_o_proj(output, gate), past_key_value


# ==============================================================================
# MoE + Sigmoid-Gated Shared Expert
# ==============================================================================

def _slab_capacities(specs, budget):
    """Distribute a byte budget proportionally, reserving a slot per active layer."""
    total = sum(n * size for n, size in specs)
    if budget >= total:
        return [n for n, _ in specs]
    minimum = sum(size for n, size in specs if n)
    if budget < minimum:
        raise ValueError(f"Expert slab needs at least {minimum} bytes for one slot per layer")
    caps = [1 + (n - 1) * (budget - minimum) // (total - minimum) if n else 0 for n, _ in specs]
    remaining = budget - sum(c * size for c, (_, size) in zip(caps, specs))
    for i in sorted(range(len(specs)), key=lambda i: specs[i][0] - caps[i], reverse=True):
        n, size = specs[i]
        if caps[i] < n and size <= remaining:
            caps[i] += 1
            remaining -= size
    return caps


class PerExpertClockSlabCache:
    """One layer's paired projections. All copies and consumers use the caller's stream."""

    def __init__(self, host, device, capacity, *, total_experts: Optional[int] = None):
        if capacity < 0:
            raise ValueError("Expert slab slot count must be non-negative")
        self.device = device
        self.capacity = capacity
        self.host = host
        self.slabs = tuple(torch.empty((capacity, *t.shape[1:]), device=device, dtype=t.dtype) for t in host)
        self.slab_bytes = sum(t.nbytes for t in self.slabs)
        # Cold bank size `len(host[0])` can be smaller than total routed experts (e.g. mixed-tier
        # Dyn2TierExpertBank). Size route/slot staging for all routed experts (`route_experts`) while
        # keeping cold residency maps sized to `cold_experts`.
        cold_experts = len(host[0])
        route_experts = cold_experts if total_experts is None else max(int(total_experts), cold_experts)
        self.cold_experts = cold_experts
        self.num_experts = route_experts
        self.routes = torch.empty(2 * route_experts + 1, dtype=torch.int32, device="cpu", pin_memory=device.type == "cuda")
        self.slot_ids = torch.empty_like(self.routes[:route_experts], pin_memory=device.type == "cuda")
        self.route_array = memoryview(self.routes.numpy())
        self.slot_array = memoryview(self.slot_ids.numpy())
        self._dst_views = [tuple(t[slot] for t in self.slabs) for slot in range(capacity)]
        self._src_views = [None] * cold_experts
        self._seen = [0] * cold_experts
        self._gen = 0
        self._required = [0] * capacity
        self.slots = [-1] * cold_experts
        self.owners = [-1] * capacity
        self.referenced = [0] * capacity
        self.hand = 0
        self.hits = self.misses = self.evictions = 0

    def reset(self) -> None:
        """Retire any in-flight side-stream prefetch before resetting CLOCK-slab residency state."""
        comfy.model_prefetch.invalidate_prefetch_ring(self.device, retire=True)
        self.slots[:] = [-1] * len(self.slots)
        self.owners[:] = [-1] * self.capacity
        self.referenced[:] = [0] * self.capacity
        self.hand = 0

    def read_routes(self, ids, offsets, hot):
        # The blocking offsets copy also fences the previous slot upload on this stream.
        n = len(ids) - hot
        self.routes[:n].copy_(ids[hot:], non_blocking=True)
        self.routes[n:n + len(offsets)].copy_(offsets)
        data = self.route_array
        bounds = data[n:n + len(offsets)]
        # Compact routing pads each tier with empty groups at the end.
        count = bisect.bisect_left(bounds, bounds[-1], hot) - hot
        return data[:count], bounds

    def remap(self, ids, routes, first, counters):
        slots = self.resolve(routes, counters)
        end = first + len(routes)
        for i, eid in enumerate(routes, first):
            self.slot_array[i] = slots[eid]
        ids[first:end].copy_(self.slot_ids[first:end], non_blocking=True)

    def resolve(self, ids, counters=None):
        # Protect all current routes before advancing the eviction hand.
        self._gen += 1
        seen, gen, required = self._seen, self._gen, self._required
        count = 0
        for eid in ids:
            if seen[eid] == gen:
                continue
            if count == self.capacity:
                raise ValueError("Active experts exceed slab capacity")
            seen[eid] = gen
            required[count] = eid
            count += 1

        slots, owners, referenced = self.slots, self.owners, self.referenced
        misses = evictions = 0
        for i in range(count):
            eid = required[i]
            slot = slots[eid]
            if slot >= 0:
                if referenced[slot] < 3:
                    referenced[slot] += 1
                continue

            misses += 1
            while True:
                slot = self.hand
                self.hand = (slot + 1) % self.capacity
                owner = owners[slot]
                if owner == -1:
                    break
                if seen[owner] == gen:
                    continue
                referenced[slot] -= 1
                if referenced[slot] == 0:
                    evictions += 1
                    slots[owner] = -1
                    break
            try:
                sources = self._src_views[eid]
                if sources is None:
                    sources = self._src_views[eid] = tuple(t[eid] for t in self.host)
                for dst, src in zip(self._dst_views[slot], sources):
                    dst.copy_(src, non_blocking=True)
            except Exception:
                slots[:] = [-1] * len(slots)
                owners[:] = [-1] * self.capacity
                referenced[:] = [0] * self.capacity
                self.hand = 0
                raise
            owners[slot] = eid
            slots[eid] = slot
            referenced[slot] = 1

        self.hits += count - misses
        self.misses += misses
        self.evictions += evictions
        if counters is not None:
            counters.expert_slab_misses += misses
            counters.expert_slab_hits += count - misses
            counters.expert_slab_evictions += evictions
            counters.expert_slab_bytes_transferred += misses * (self.slab_bytes // self.capacity)
        return slots


def _serialized(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        with self._exec_lock:
            return method(self, *args, **kwargs)
    return run


class Qwen4Experts(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_experts = config.num_experts
        self.gate_up_proj = ops.MoEExperts(
            num_experts=config.num_experts,
            in_features=config.hidden_size,
            out_features=2 * config.moe_intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.down_proj = ops.MoEExperts(
            num_experts=config.num_experts,
            in_features=config.moe_intermediate_size,
            out_features=config.hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )

        self._exec_lock = threading.RLock()
        self.storage_generation = 0
        self.slab = None
        self._tier_slot_cache = None
        self.capacity = 0
        self.budget = config.expert_slab_budget_bytes
        self.max_slots = config.expert_slab_max_slots
        self.layer_count = config.num_hidden_layers
        self.tier_slots = None
        self.register_load_state_dict_post_hook(self._prepare_slab)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        for name in ("tier_mask", "w4_expert_ids", "st16_expert_ids"):
            if prefix + name in state_dict:
                value = state_dict.pop(prefix + name)
                for proj in ("gate_up_proj.", "down_proj."):
                    state_dict[prefix + proj + name] = value
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _prepare_slab(self, module, incompatible_keys):
        self.invalidate_cuda_graphs()
        self.tier_slots = None
        self.capacity = 0
        gu, dn = self.gate_up_proj, self.down_proj
        bank = gu.dyn_bank
        budget = self.budget
        if bank is not None or dn.dyn_bank is not None:
            if (bank is None or dn.dyn_bank is None or list(bank.w4_slots) != list(dn.dyn_bank.w4_slots)
                    or list(bank.st16_slots) != list(dn.dyn_bank.st16_slots)):
                raise ValueError("Gate and down projections must use the same expert partition")
            self.tier_slots = list(bank.w4_slots) + list(bank.st16_slots)
            if budget is None and self.max_slots is None:
                budget = comfy.ops.resolve_st16_slab_cache_mib() << 20
        if budget == 0 or self.max_slots == 0 or (budget is None and self.max_slots is None):
            return
        if bank is None:
            for proj in (gu, dn):
                if proj.quant_format == "nvfp4":
                    proj.convert_to_nvfp4_linear_bank(device="cpu")
            has_nvfp4 = gu.nvfp4_bank is not None and dn.nvfp4_bank is not None
            has_grouped_int8 = (
                hasattr(gu, "is_grouped_int8_bank")
                and gu.is_grouped_int8_bank()
                and dn.is_grouped_int8_bank()
            )
            if not (has_nvfp4 or has_grouped_int8):
                return
        elif not bank.st16_slots:
            return
        count, size = self.slab_spec()
        limit = min(count, self.max_slots) if self.max_slots else count
        if budget:
            limit = min(limit, budget // (self.layer_count * size))
        if limit < 1:
            raise ValueError("Expert slab budget cannot hold one expert per layer")
        self.enable_slab(limit)

    def enable_slab(self, slots):
        if slots < 0:
            raise ValueError("Expert slab slot count must be non-negative")
        self.capacity = slots
        for proj in (self.gate_up_proj, self.down_proj):
            proj.keep_experts_on_host()

    def slab_spec(self):
        gu, dn = self.gate_up_proj, self.down_proj
        if gu.dyn_bank is not None:
            return len(gu.dyn_bank.st16_slots), gu.dyn_bank.st16_tiles[0].nbytes + dn.dyn_bank.st16_tiles[0].nbytes
        if hasattr(gu, "is_grouped_int8_bank") and gu.is_grouped_int8_bank():
            return self.num_experts, gu.slab_expert_bytes() + dn.slab_expert_bytes()
        return self.num_experts, sum(t[0].nbytes for p in (gu, dn) for t in (p.weight, p._nvfp4_block_scale, p._nvfp4_global_scale))

    def get_tier_slot(self, device: torch.device) -> torch.Tensor:
        dev_key = str(device)
        cached = self._tier_slot_cache
        if cached is not None and cached[0] == dev_key:
            return cached[1]
        if self.tier_slots is None:
            tier_slot = torch.arange(self.num_experts, dtype=torch.int32, device=device)
        else:
            slots = [0] * self.num_experts
            for slot, eid in enumerate(self.tier_slots):
                slots[eid] = slot
            tier_slot = torch.tensor(slots, dtype=torch.int32, device=device)
        if cached is not None:
            self.storage_generation += 1
        self._tier_slot_cache = (dev_key, tier_slot)
        return tier_slot

    def get_slab(self, device):
        if self.slab is not None and (self.slab.device != device or self.slab.capacity != self.capacity):
            self.release_slab_storage()
        if not self.capacity:
            return None
        if self.slab is None:
            pin = device.type == "cuda"
            host = self.gate_up_proj.host_expert_tensors(pin) + self.down_proj.host_expert_tensors(pin)
            self.slab = PerExpertClockSlabCache(host, device, self.capacity, total_experts=self.num_experts)
            self.storage_generation += 1
        return self.slab

    def pinned_host_bytes(self):
        return self.gate_up_proj.pinned_host_bytes() + self.down_proj.pinned_host_bytes()

    @_serialized
    def release_host_pins(self):
        if self.slab is not None:
            self.slab._src_views = [None] * len(self.slab.slots)
            self.slab.host = self.gate_up_proj.host_expert_tensors(False) + self.down_proj.host_expert_tensors(False)
        return self.gate_up_proj.release_host_pins() + self.down_proj.release_host_pins()

    @_serialized
    def release_slab_storage(self, release_pins: bool = False) -> int:
        released = self.slab is not None
        if released:
            comfy.model_prefetch.invalidate_prefetch_ring(getattr(self.slab, "device", None), retire=True)
            self.slab.slabs = self.slab.host = ()
            self.slab._dst_views.clear()
            self.slab._src_views.clear()
            self.slab.slab_bytes = 0
            self.slab = None
            self.storage_generation += 1
        if release_pins:
            self.release_host_pins()
        return int(released)

    @_serialized
    def invalidate_cuda_graphs(self, release_pins: bool = False) -> int:
        released = self.release_slab_storage(release_pins)
        if self._tier_slot_cache is not None:
            self._tier_slot_cache = None
            self.storage_generation += 1
            return 1
        return released

    def _apply(self, fn, recurse=True):
        self.invalidate_cuda_graphs(release_pins=True)
        return super()._apply(fn, recurse)

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        return moe_experts_forward(
            x, topk_idx, topk_weight, self.num_experts,
            self.gate_up_proj, self.down_proj, comfy.ops._swiglu_eager,
        )


class Qwen4SparseMoe(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        if config.moe_mma_min_rows is not None and (not isinstance(config.moe_mma_min_rows, int) or config.moe_mma_min_rows < 2):
            raise ValueError("moe_mma_min_rows must be an integer >= 2")
        self.moe_mma_min_rows = config.moe_mma_min_rows
        self.gate = ops.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
        self.experts = Qwen4Experts(config, device=device, dtype=dtype, ops=ops)
        self.shared_expert = MLP(config, device=device, dtype=dtype, ops=ops, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = ops.Linear(config.hidden_size, 1, bias=False, device=device, dtype=dtype)
        self.overlap_shared_expert = config.overlap_shared_expert
        self._shared_stream = None
        self._exec_counters = None

    def invalidate_cuda_graphs(self) -> int:
        return self.experts.invalidate_cuda_graphs(release_pins=True)

    def _forward_shared_expert(self, x: torch.Tensor, counters: Optional[Any]) -> torch.Tensor:
        sh = self.shared_expert
        if (
            not x.is_cuda or x.requires_grad or sh.merged_input_act != "swiglu"
            or sh.down_proj.in_features % 32 or not comfy.ops.is_g32_prequant_eligible(sh.down_proj, x.device)
        ):
            return sh(x, norm=None)
        if sh.merged_mlp:
            gate, up = sh.gate_up_proj(x), None
        else:
            shared_gu = comfy.ops.g32_linear_group_forward(x, (sh.gate_proj, sh.up_proj), counters=counters)
            if shared_gu is not None:
                gate, up = shared_gu
            else:
                gate = comfy.ops.linear_input_act(sh.combined_gate_up, x, None)
                if gate is NotImplemented:
                    gate, up = sh.gate_proj(x), sh.up_proj(x)
                else:
                    up = None
        quant = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_moe_swiglu_quant_g32", x.device)
        if quant is not None:
            mid, scales = quant(gate, up, int8_weights=True)
            packed = mid.view(torch.int32)
        else:
            quant = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_swiglu_quant_g32_i8", x.device)
            if quant is not None:
                packed, scales = quant(gate, up)
        if quant is not None:
            out = comfy.ops.g32_linear_prequant_forward(
                sh.down_proj, packed, scales, tuple(x.shape[:-1]), x.dtype, counters=counters
            )
            if out is not None:
                return out
        if up is None:
            gate, up = gate.chunk(2, dim=-1)
        return sh.down_proj(sh.activation(gate) * up)

    def _scatter_weighted_out(
        self,
        down_out: torch.Tensor,
        tok_row_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        m: int,
        hidden: int,
        out_dtype: torch.dtype,
        shared_out_flat: Optional[torch.Tensor],
        shared_gate_flat: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, bool]:
        if down_out.is_cuda and down_out.dtype == torch.bfloat16 and out_dtype == torch.bfloat16:
            scatter_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_moe_weighted_scatter_bf16", down_out.device)
            if scatter_op is not None:
                fuse_sh = (
                    shared_out_flat is not None
                    and shared_out_flat.is_cuda
                    and shared_out_flat.dtype == torch.bfloat16
                    and shared_gate_flat is not None
                    and shared_gate_flat.is_cuda
                    and shared_gate_flat.dtype in (torch.float32, torch.bfloat16)
                )
                out = scatter_op(
                    down_out,
                    tok_row_idx,
                    topk_weights,
                    shared_out=shared_out_flat if fuse_sh else None,
                    shared_gate=shared_gate_flat if fuse_sh else None,
                )
                return out, fuse_sh
        flat_row_idx = tok_row_idx.reshape(-1).clamp_min(0).long()
        out_per_slot = down_out.index_select(0, flat_row_idx).view(m, self.top_k, hidden)
        return (out_per_slot.float() * topk_weights.unsqueeze(-1)).sum(dim=1).to(out_dtype), False

    def _expert_batches(self, ids, offsets, hot):
        """Compact routing already groups every token for each expert into a single row range."""
        slab = self.experts.get_slab(ids.device)
        if slab is None:
            yield 0, None, ids, offsets, hot
            return
        routes, bounds = slab.read_routes(ids, offsets, hot)
        if not routes:
            yield 0, None, ids[:hot], offsets[:hot + 1], hot
            return
        # Keep asynchronous uploads disjoint across chunks.
        for start in range(0, len(routes), slab.capacity):
            group = routes[start:start + slab.capacity]
            try:
                slab.remap(ids, group, hot + start, self._exec_counters)
            except Exception:
                self.experts.release_slab_storage()
                raise
            first = hot + start if start else 0
            last = hot + start + len(group)
            row = bounds[first]
            bounds_dev = offsets[first:last + 1]
            yield row, bounds[last], ids[first:last], bounds_dev - row if row else bounds_dev, 0 if start else hot

    def _two_tier_grouped(self, flat, gather, offsets, ids, hot, grouped, swiglu, resolved=False):
        x = flat.index_select(0, gather)
        slab = self.experts.get_slab(flat.device)
        dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32

        def project(proj, side, rows, bounds, slots, n_hot, **kwargs):
            # The CPU reference decodes the entire supplied bank, including unused slots.
            tiles = proj._dyn_st16_tiles if slab is None else slab.slabs[side]
            if slab is not None and not rows.is_cuda:
                tiles = tiles[:slab.capacity - slab.owners.count(-1)]
            cast = (comfy.ops.CastBiasWeightContext(proj, input=None, dtype=proj.weight.dtype, device=x.device, offloadable=True)
                    if proj.comfy_cast_weights and (n_hot or tiles is None) else contextlib.nullcontext((proj.weight, None)))
            with cast as (weight, _):
                if not n_hot:
                    empty = rows.new_empty(0, dtype=torch.uint8)
                    return grouped(rows, bounds, empty, empty.view(torch.float8_e4m3fn), empty.float(),
                                   tiles if tiles is not None else weight, n_hot, expert_ids=slots, out_dtype=dtype, **kwargs)
                if tiles is None:
                    tiles = rows.new_empty(0, dtype=torch.int32)
                return grouped(rows, bounds, weight, proj._nvfp4_block_scale, proj._nvfp4_global_scale, tiles,
                               n_hot, expert_ids=slots, out_dtype=dtype, **kwargs)

        outputs = []
        batches = [(0, None, ids, offsets, hot)] if resolved else self._expert_batches(ids, offsets, hot)
        for start, end, slots, bounds, n_hot in batches:
            rows = x[start:end]
            gu = project(self.experts.gate_up_proj, 0, rows, bounds, slots, n_hot)
            mid, scales = swiglu(gu, bounds, k_w4=n_hot)
            outputs.append(project(self.experts.down_proj, 1, rows, bounds, slots, n_hot, x_i8x4=mid, x_sc=scales))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def _eager_slab(self, flat, indices, weights):
        slab = self.experts.get_slab(flat.device)
        gu, dn = self.experts.gate_up_proj, self.experts.down_proj
        order = torch.argsort(indices.flatten())
        counts = torch.bincount(indices.flatten(), minlength=self.num_experts).tolist()
        rows = flat[order // self.top_k]
        sorted_weights = weights.flatten()[order, None]
        out = torch.empty_like(rows)
        cold = {}
        start = 0
        for eid, count in enumerate(counts):
            if not count:
                continue
            span = slice(start, start + count)
            start += count
            if gu.dyn_bank is None:
                cold[eid] = span
            elif eid in gu.dyn_bank.st16_slots:
                cold[gu.dyn_bank.st16_slots[eid]] = span
            else:
                mid = comfy.ops._swiglu_eager(gu.expert_linear(rows[span], eid))
                out[span] = dn.expert_linear(mid, eid) * sorted_weights[span]

        is_grouped_int8 = hasattr(gu, "is_grouped_int8_bank") and gu.is_grouped_int8_bank()
        if gu.dyn_bank is None and not is_grouped_int8:
            banks = [comfy.ops.Nvfp4ExpertBank(num_experts=slab.capacity, out_features=p.out_features, in_features=p.in_features,
                                               w4_qdata=q, w4_block_scale=bs, w4_global_scale=gs)
                     for p, (q, bs, gs) in zip((gu, dn), (slab.slabs[:3], slab.slabs[3:]))]
        gu_slab_n = len(gu._grouped_int8_host_tensors()) if is_grouped_int8 else 0

        def linear(x, side, slot):
            if is_grouped_int8:
                proj = gu if side == 0 else dn
                slab_slice = slab.slabs[:gu_slab_n] if side == 0 else slab.slabs[gu_slab_n:]
                return proj.linear_from_slab_slot(x, slot, slab_slice)
            if gu.dyn_bank is None:
                weight = banks[side].dequantize_expert(slot, dtype=x.dtype)
            else:
                weight = comfy.ops.dequantize_st16_tiles(slab.slabs[side][slot:slot + 1])[0].to(x.dtype)
            return F.linear(x, weight)

        ids = list(cold)
        for i in range(0, len(ids), slab.capacity):
            try:
                group = ids[i:i + slab.capacity]
                slots = slab.resolve(group, self._exec_counters)
            except Exception:
                self.experts.release_slab_storage()
                raise
            for eid in group:
                slot = slots[eid]
                span = cold[eid]
                mid = comfy.ops._swiglu_eager(linear(rows[span], 0, slot))
                out[span] = linear(mid, 1, slot) * sorted_weights[span]
        result = torch.empty_like(out)
        result[order] = out
        return result.view(len(flat), self.top_k, -1).sum(1)

    def _forward_routed_device_compact(
        self,
        flat: torch.Tensor,
        router_logits: torch.Tensor,
        route_op: Any,
        counters: Optional[Any],
        route_topk8_op: Optional[Any] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], str]:
        if flat.shape[0] == 0:
            return torch.empty_like(flat), None, None, "empty"

        route = self._compact_route(flat, router_logits, route_op, route_topk8_op, counters)
        return self._run_compact(flat, router_logits, route)

    def _compact_route(self, flat, router_logits, route_op, route_topk8_op, counters):
        m = flat.shape[0]
        tier_slot = self.experts.get_tier_slot(flat.device)
        dyn = self.experts.gate_up_proj.dyn_bank
        n_w4 = len(dyn.w4_slots) if dyn is not None else self.num_experts
        cap_w4 = min(n_w4, m * self.top_k)
        cap_st = min(self.num_experts - n_w4, m * self.top_k)

        topk_idx: Optional[torch.Tensor] = None
        if route_topk8_op is not None and self.num_experts == 256 and self.top_k == 8:
            topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx = route_topk8_op(
                router_logits.contiguous(),
                tier_slot,
                n_w4,
                cap_w4,
                cap_st,
            )
        else:
            rl_f32 = router_logits if router_logits.dtype == torch.float32 else router_logits.float()
            topk_vals, topk_idx = torch.topk(rl_f32, k=self.top_k, dim=-1)
            topk_idx_i32 = topk_idx.to(torch.int32)
            if route_op is not None and self.num_experts == 256 and self.top_k == 8:
                topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx = route_op(
                    topk_vals.contiguous(),
                    topk_idx_i32.contiguous(),
                    tier_slot,
                    n_w4,
                    cap_w4,
                    cap_st,
                )
            else:
                topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx = device_route_compact_general(
                    topk_vals,
                    topk_idx_i32,
                    tier_slot,
                    n_w4,
                    cap_w4,
                    cap_st,
                )
        if counters is not None:
            if flat.is_cuda:
                if hasattr(counters, "device_route_compact_calls"):
                    counters.device_route_compact_calls += 1
                if hasattr(counters, "device_route_cuda_calls"):
                    counters.device_route_cuda_calls += 1
            elif hasattr(counters, "device_route_cpu_calls"):
                counters.device_route_cpu_calls += 1

        return topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx, topk_idx, cap_w4

    def _nvfp4_grouped_op(self, flat):
        m, hidden = flat.shape
        gu_proj = self.experts.gate_up_proj
        dn_proj = self.experts.down_proj
        gu_nvfp4 = gu_proj.nvfp4_bank
        dn_nvfp4 = dn_proj.nvfp4_bank
        # Fast path 1: Zero-sync grouped single-tier NVFP4 CUDA MoE (CUDA Graph safe).
        grouped_op = None
        if (
            flat.is_cuda
            and gu_nvfp4 is not None
            and dn_nvfp4 is not None
            and gu_proj.bias is None
            and dn_proj.bias is None
            and (hidden % 128) == 0
            and ((gu_nvfp4.out_features // 2) % 128) == 0
            and (gu_nvfp4.out_features % 8) == 0
        ):
            if m >= 4 and (self.moe_mma_min_rows is None or m >= self.moe_mma_min_rows):
                # CSR counts can change on replay. Only the token bound is static.
                occupancy_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_occupancy", flat.device)
                if occupancy_op is not None:
                    grouped_op = occupancy_op if self.moe_mma_min_rows is None else partial(occupancy_op, mma_min_rows=self.moe_mma_min_rows)
            if grouped_op is None:
                grouped_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_dp4a_ws", flat.device)
        return grouped_op

    def _run_compact(self, flat, router_logits, route, resolved=False):
        m, hidden = flat.shape
        topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx, topk_idx, cap_w4 = route
        dyn = self.experts.gate_up_proj.dyn_bank
        gu_proj = self.experts.gate_up_proj
        dn_proj = self.experts.down_proj
        gu_nvfp4 = getattr(gu_proj, "nvfp4_bank", None)
        dn_nvfp4 = getattr(dn_proj, "nvfp4_bank", None)

        grouped_op = self._nvfp4_grouped_op(flat) if dyn is None else None
        dev = flat.device
        qact_k128_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("quant_act_k128_i8", dev) if grouped_op is not None else None
        packed = qact_k128_op(flat) if qact_k128_op is not None else None

        if dyn is not None:
            grouped = comfy.ops.resolve_comfy_kitchen_nvrtc_op("dyn2tier_moe_grouped_dp4a_ws", dev)
            swiglu = comfy.ops.resolve_comfy_kitchen_nvrtc_op("dyn2tier_swiglu_quant_k128_grouped_i8", dev)
            if grouped is not None and swiglu is not None:
                out = self._two_tier_grouped(flat, gather_tok_idx, expert_offsets, expert_ids, cap_w4, grouped, swiglu, resolved)
                return out, tok_row_idx, topk_weights, "two_tier_grouped"
            return self._eager_routed(flat, router_logits)
        if self.experts.capacity and grouped_op is None:
            return self._eager_routed(flat, router_logits)

        if grouped_op is not None:
            swiglu_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("swiglu_quant_k128_grouped_i8", dev)

            def _quant_k128_i8(inp_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                if qact_k128_op is not None:
                    return qact_k128_op(inp_2d)
                rows, cols = int(inp_2d.shape[0]), int(inp_2d.shape[1])
                xf = inp_2d.float().reshape(rows, cols // 128, 128)
                am = xf.abs().amax(dim=-1)
                sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
                inv = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
                q = torch.round(torch.clamp(xf * inv.unsqueeze(-1), -127.0, 127.0)).to(torch.int8).reshape(rows, cols).contiguous()
                return q.view(torch.int32), sc.contiguous()

            slab = self.experts.get_slab(dev)

            def _resolve_nvfp4_tensors(proj, bank, primary_weight: Optional[torch.Tensor]):
                if slab is not None:
                    return slab.slabs[:3] if proj is gu_proj else slab.slabs[3:]
                raw_q = primary_weight if primary_weight is not None else bank.w4_qdata
                raw_bs = getattr(proj, "_nvfp4_block_scale", None)
                if raw_bs is None:
                    raw_bs = bank.w4_block_scale
                raw_gs = getattr(proj, "_nvfp4_global_scale", None)
                if raw_gs is None:
                    raw_gs = bank.w4_global_scale
                w4_q = raw_q if raw_q.device == dev else raw_q.to(device=dev)
                w4_bs = raw_bs if raw_bs.device == dev else raw_bs.to(device=dev)
                w4_gs = raw_gs if raw_gs.device == dev else raw_gs.to(device=dev)
                return w4_q, w4_bs, w4_gs

            def _cast_primary(proj):
                if slab is not None:
                    return contextlib.nullcontext((None, None))
                if getattr(proj, "comfy_cast_weights", False) and proj.weight is not None:
                    return comfy.ops.CastBiasWeightContext(
                        proj,
                        input=None,
                        dtype=proj.weight.dtype,
                        device=dev,
                        offloadable=True,
                    )
                return contextlib.nullcontext((proj.weight, None))

            out_dt = torch.bfloat16 if flat.dtype == torch.bfloat16 else torch.float32
            use_m1_bcast = m == 1 and cap_w4 == 8 and (slab is None or slab.capacity >= 8)
            x_i8x4, x_sc = packed if packed is not None else _quant_k128_i8(flat)
            if use_m1_bcast:
                gu_out_buf: Optional[torch.Tensor] = torch.empty(
                    (cap_w4, gu_nvfp4.out_features), dtype=out_dt, device=dev
                )
                dn_out_buf: Optional[torch.Tensor] = torch.empty((cap_w4, hidden), dtype=out_dt, device=dev)
                eff_offsets = None
            else:
                gather_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_moe_gather_k128", dev)
                if gather_op is not None:
                    x_i8x4, x_sc = gather_op(x_i8x4, x_sc, gather_tok_idx)
                else:
                    x_i8x4 = x_i8x4.index_select(0, gather_tok_idx)
                    x_sc = x_sc.index_select(0, gather_tok_idx)
                gu_out_buf = None
                dn_out_buf = None
                eff_offsets = expert_offsets

            def run_group(x_i8x4, x_sc, expert_ids, eff_offsets):
                with _cast_primary(gu_proj) as (gu_primary, _):
                    gu_w4_q, gu_w4_bs, gu_w4_gs = _resolve_nvfp4_tensors(gu_proj, gu_nvfp4, gu_primary)
                    gu_out = grouped_op(
                        x_i8x4,
                        x_sc,
                        gu_w4_q,
                        gu_w4_bs,
                        gu_w4_gs,
                        expert_ids,
                        out=gu_out_buf,
                        expert_offsets=eff_offsets,
                        out_dtype=out_dt,
                    )
                quant_g32 = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_moe_swiglu_quant_g32", dev)
                if quant_g32 is not None:
                    mid, mid_sc = quant_g32(gu_out)
                    mid_i8 = mid.view(torch.int32)
                else:
                    if swiglu_op is not None:
                        try:
                            mid_i8, mid_sc = swiglu_op(gu_out)
                        except TypeError:
                            mid_i8, mid_sc = swiglu_op(gu_out, eff_offsets, k_w4=len(expert_ids))
                    else:
                        mid_i8, mid_sc = _quant_k128_i8(comfy.ops._swiglu_eager(gu_out))
                with _cast_primary(dn_proj) as (dn_primary, _):
                    dn_w4_q, dn_w4_bs, dn_w4_gs = _resolve_nvfp4_tensors(dn_proj, dn_nvfp4, dn_primary)
                    dn_out = grouped_op(
                        mid_i8,
                        mid_sc,
                        dn_w4_q,
                        dn_w4_bs,
                        dn_w4_gs,
                        expert_ids,
                        out=dn_out_buf,
                        expert_offsets=eff_offsets,
                        out_dtype=out_dt,
                    )
                return dn_out

            if slab is None or resolved:
                dn_out = run_group(x_i8x4, x_sc, expert_ids, eff_offsets)
            else:
                outputs = [run_group(x_i8x4[a:b], x_sc[a:b], slots, None if use_m1_bcast else bounds)
                           for a, b, slots, bounds, _ in self._expert_batches(expert_ids, expert_offsets, 0)]
                dn_out = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
            return dn_out, tok_row_idx, topk_weights, "nvfp4_grouped_cuda"

        with gu_proj.bank_resident(flat) as gu_bank, dn_proj.bank_resident(flat) as dn_bank:
            w_gu, b_gu = gu_bank._resident_bank
            w_dn, b_dn = dn_bank._resident_bank
            flat_row_idx = tok_row_idx.reshape(-1).clamp_min(0).long()

            # Fast path 2: Zero-sync dense 3D gather + bmm (zero .item()/.tolist(), CUDA Graph safe).
            if (
                isinstance(w_gu, torch.Tensor)
                and isinstance(w_dn, torch.Tensor)
                and not isinstance(w_gu, comfy.ops.QuantizedTensor)
                and not isinstance(w_dn, comfy.ops.QuantizedTensor)
                and w_gu.ndim == 3
                and w_dn.ndim == 3
                and b_gu is None
                and b_dn is None
                and (m * 8 * int(w_gu.shape[1]) * int(w_gu.shape[2])) <= 64 * 1024 * 1024
            ):
                row_eid = torch.empty_like(flat_row_idx)
                row_eid.scatter_(0, flat_row_idx, topk_idx.reshape(-1))
                x_gathered = flat.index_select(0, gather_tok_idx.long())
                w_gu_sel = w_gu.index_select(0, row_eid)
                gu = torch.bmm(w_gu_sel, x_gathered.unsqueeze(-1)).squeeze(-1)
                act = comfy.ops._swiglu_eager(gu)
                w_dn_sel = w_dn.index_select(0, row_eid)
                dn = torch.bmm(w_dn_sel, act.unsqueeze(-1)).squeeze(-1)
                return dn, tok_row_idx, topk_weights, "dense_bmm"

            # General compacted path over active experts using device_route_compact_256 outputs.
            x_gathered = flat.index_select(0, gather_tok_idx.long())
            out_rows = torch.empty_like(x_gathered)
            offsets_list = expert_offsets.tolist()
            eids_list = expert_ids.tolist()
            for b in range(cap_w4):
                r0 = offsets_list[b]
                r1 = offsets_list[b + 1]
                if r1 <= r0:
                    continue
                g_eid = int(eids_list[b])
                gated = comfy.ops._swiglu_eager(gu_bank.expert_linear(x_gathered[r0:r1], g_eid))
                out_rows[r0:r1] = dn_bank.expert_linear(gated, g_eid).to(out_rows.dtype)
            path_tag = "nvfp4_eager_fallback" if gu_nvfp4 is not None else "eager"
            return out_rows, tok_row_idx, topk_weights, path_tag

    def _small_linear(self, flat):
        hidden = flat.shape[-1]
        return (
            comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", flat.device)
            if (1 <= int(flat.shape[0]) <= 16 and flat.is_cuda and flat.dtype == torch.bfloat16 and (hidden % 8) == 0)
            else None
        )

    def _slab_graph_inputs(self, x):
        flat = x.flatten(0, 1)
        if self.num_experts != 256 or self.top_k != 8 or len(flat) > 8:
            return None
        resolve = comfy.ops.resolve_comfy_kitchen_nvrtc_op
        route = resolve("device_route_compact_256", x.device)
        topk = None
        if self.experts.tier_slots is not None:
            if (route is None or resolve("dyn2tier_moe_grouped_dp4a_ws", x.device) is None
                    or resolve("dyn2tier_swiglu_quant_k128_grouped_i8", x.device) is None):
                return None
        else:
            topk = resolve("device_route_topk8_compact_256", x.device)
            if (route is None and topk is None) or self._nvfp4_grouped_op(flat) is None:
                return None
        linear = self._small_linear(flat)
        shared = self._forward_shared(x, linear, self._exec_counters)
        logits = self._router_logits(flat, linear)
        return self._compact_route(flat, logits, route, topk, self._exec_counters), shared

    def _slab_graph_output(self, x, route, shared, hc, resolved):
        rows, slots, weights, _ = self._run_compact(x.flatten(0, 1), None, route, resolved)
        output = self._combine(x, rows, slots, weights, *shared, hc)
        if output is not hc[1]:
            hc[1].copy_(output)

    def _router_logits(self, flat, bf16_sm_op):
        if (
            bf16_sm_op is not None
            and (weight := HyperConnection._resolve_plain_resident_linear_weight(self.gate, flat.device)) is not None
            and weight.dtype == torch.bfloat16
        ):
            return bf16_sm_op(flat, weight)
        return self.gate(flat)

    def _forward_routed(self, flat, bf16_sm_op, counters):
        router_logits_raw = self._router_logits(flat, bf16_sm_op)
        has_quant_moe = (
            getattr(self.experts.gate_up_proj, "nvfp4_bank", None) is not None
            and getattr(self.experts.down_proj, "nvfp4_bank", None) is not None
        )
        route_topk8_op = None
        route_op = None
        if self.num_experts == 256 and self.top_k == 8:
            if has_quant_moe:
                route_topk8_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_topk8_compact_256", flat.device)
            route_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", flat.device)
        if route_op is not None or (route_topk8_op is not None and has_quant_moe):
            return self._forward_routed_device_compact(flat, router_logits_raw, route_op, counters, route_topk8_op)
        return self._eager_routed(flat, router_logits_raw)

    def _eager_routed(self, flat, router_logits_raw):
        probs = F.softmax(router_logits_raw.float(), dim=-1)
        topk_weight, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weight = (topk_weight / topk_weight.sum(dim=-1, keepdim=True)).to(flat.dtype)
        if self.experts.capacity:
            routed = self._eager_slab(flat, topk_idx, topk_weight)
        else:
            routed = self.experts(flat, topk_idx, topk_weight)
        path = "nvfp4_eager_fallback" if getattr(self.experts.gate_up_proj, "nvfp4_bank", None) is not None else "eager"
        return routed, None, None, path

    def _forward_shared(self, x, bf16_sm_op, counters):
        shared_out = self._forward_shared_expert(x, counters)
        if (
            bf16_sm_op is not None
            and (weight := HyperConnection._resolve_plain_resident_linear_weight(self.shared_expert_gate, x.device)) is not None
            and weight.dtype == torch.bfloat16
        ):
            shared_gate = bf16_sm_op(x, weight)
        else:
            shared_gate = self.shared_expert_gate(x)
        return shared_out, shared_gate

    def _get_shared_stream(self, flat):
        if not (self.overlap_shared_expert and flat.is_cuda and not torch.version.hip
                and 1 <= flat.shape[0] <= 16 and not flat.requires_grad):
            return None
        # Offload and patch hooks must keep using the caller's stream.
        for mod in self.modules():
            if (
                getattr(mod, "_v", None) is not None or getattr(mod, "weight_lowvram_function", None) is not None
                or getattr(mod, "weight_function", ()) or getattr(mod, "bias_function", ())
            ):
                return None
            if any(t.device != flat.device for t in (*mod._parameters.values(), *mod._buffers.values()) if t is not None):
                return None
        if self._shared_stream is None or self._shared_stream.device != flat.device:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._shared_stream = torch.cuda.Stream(device=flat.device)
        return self._shared_stream

    def forward(
        self, x: torch.Tensor, norm=None, *, hc: Optional[tuple[HyperConnection, torch.Tensor, torch.Tensor]] = None
    ) -> torch.Tensor:
        """Return the MoE output or update the supplied HC residual with the combined output."""
        flat = x.flatten(0, 1)
        bf16_sm_op = self._small_linear(flat)
        counters = getattr(self, "_exec_counters", None)
        aux = self._get_shared_stream(flat)
        if aux is None:
            shared_out, shared_gate = self._forward_shared(x, bf16_sm_op, counters)
            rows, slots, weights, dispatch_path = self._forward_routed(flat, bf16_sm_op, counters)
        else:
            main = torch.cuda.current_stream(flat.device)
            aux.wait_event(main.record_event())
            try:
                with torch.cuda.stream(aux):
                    shared_out, shared_gate = self._forward_shared(x, bf16_sm_op, counters)
                rows, slots, weights, dispatch_path = self._forward_routed(flat, bf16_sm_op, counters)
            finally:
                main.wait_event(aux.record_event())
            shared_out.record_stream(main)
            shared_gate.record_stream(main)

        if counters is not None:
            counters.moe_layers_executed += 1
            if dispatch_path == "nvfp4_grouped_cuda":
                counters.nvfp4_moe_dispatches += 1
                counters.nvfp4_moe_grouped_cuda_calls += 1
            elif dispatch_path == "two_tier_grouped":
                counters.two_tier_grouped_calls += 1
            elif dispatch_path == "nvfp4_eager_fallback":
                counters.nvfp4_moe_eager_fallback_calls += 1
                counters.eager_moe_dispatches += 1
            elif dispatch_path == "dense_bmm":
                counters.dense_bmm_moe_calls += 1
                counters.eager_moe_dispatches += 1
            else:
                counters.eager_moe_dispatches += 1
        return self._combine(x, rows, slots, weights, shared_out, shared_gate, hc)

    def _combine(self, x, rows, slots, weights, shared_out, shared_gate, hc):
        batch, seq_len, hidden = x.shape
        flat = x.flatten(0, 1)
        shared_fused = False
        if slots is not None:
            shared_flat = shared_out.reshape(-1, hidden)
            gate_flat = shared_gate.reshape(-1)
            if hc is not None and 1 <= flat.shape[0] <= 16:
                _, residual, inject = hc
                if (
                    residual.is_cuda and residual.dtype == rows.dtype == shared_flat.dtype == torch.bfloat16
                    and gate_flat.dtype in (torch.bfloat16, torch.float32)
                    and inject.dtype in (torch.bfloat16, torch.float32)
                    and not any(t.requires_grad for t in (residual, inject, rows, weights, shared_flat, gate_flat))
                ):
                    postmix = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_moe_shared_hc_postmix", x.device)
                    if postmix is not None:
                        return postmix(
                            rows, slots, weights, shared_flat, gate_flat, residual, inject,
                            out=residual if residual.is_contiguous() else None,
                        )
            rows, shared_fused = self._scatter_weighted_out(
                rows, slots, weights, flat.shape[0], hidden, flat.dtype, shared_flat, gate_flat
            )
        routed = rows.view(batch, seq_len, hidden)
        if not shared_fused:
            routed = routed + torch.sigmoid(shared_gate.float()).to(x.dtype) * shared_out
        if hc is None:
            return routed
        connection, residual, inject = hc
        return connection.post_combine(residual, routed, inject, inplace=True)


# ==============================================================================
# Optional PLE N-Gram Embedding + Signed-Sqrt Gated Dilated Conv1D
# ==============================================================================

@dataclass
class PLEState(FixedKV):
    """PLE dilated-Conv1D left history buffer + n-gram token history on FixedKV interface."""
    token_history: list = field(default_factory=list)

    def state_tensors(self):
        return {"conv_state": (self, "key")}

    def checkpoint_state(self):
        return {"index": self.index, "token_history": list(self.token_history)}

    def restore_state(self, state):
        self.index = state["index"]
        self.token_history = list(state.get("token_history", []))

    def prepare(self, num_tokens):
        pass

    @property
    def conv_state(self):
        return self.key


class ShardedHostEmbedding(nn.Module):
    """Host/mmap-resident sharded embedding table supporting raw HF ``shard_{s}.weight`` + optional scalar FP8 scale."""

    def __init__(self, shard_sizes: list[int], head_dim: int, fp8: bool = False, device=None, dtype=None, ops=None, cache_bytes=DEFAULT_CACHE_BYTES):
        super().__init__()
        self.shard_sizes = list(shard_sizes)
        self.head_dim = head_dim
        self.offsets = np.cumsum([0] + self.shard_sizes[:-1]).tolist() if shard_sizes else []
        self.single_table = len(shard_sizes) <= 1
        # Host-only PLE tables MUST always be constructed on CPU (even under --gpu-only).
        host_dev = torch.device("cpu")
        self._comfy_host_only = True
        self.staging = HostPLEStagingCache(head_dim, max_bytes=cache_bytes)
        self._offsets_np = np.asarray(self.offsets, dtype=np.int64)
        self._shard_cache_built: bool = False
        self._shard_cache_fast: bool = False
        self._uniform_shards = False
        self._shard_weights: list[torch.Tensor] = []
        self._shard_scales_f32: list[Optional[float]] = []
        if self.single_table:
            total = shard_sizes[0] if shard_sizes else 1
            self.weight_table = ops.Embedding(total, head_dim, device=host_dev, dtype=dtype)
            self.weight_table._comfy_host_only = True
        else:
            shard_dtype = torch.float8_e4m3fn if fp8 else dtype
            for s, rows in enumerate(self.shard_sizes):
                emb = ops.Embedding(rows, head_dim, device=host_dev, dtype=shard_dtype)
                emb._comfy_host_only = True
                setattr(self, f"shard_{s}", emb)
            if fp8:
                self.weight_scale = nn.Parameter(torch.ones(1, device=host_dev, dtype=torch.float32), requires_grad=False)
            else:
                self.register_parameter("weight_scale", None)

    def _invalidate_shard_cache(self) -> None:
        self.staging.close()
        self._shard_cache_built = False
        self._shard_cache_fast = False
        self._shard_weights = []
        self._shard_scales_f32 = []

    def _ensure_shard_cache(self) -> bool:
        if self._shard_cache_built:
            return self._shard_cache_fast
        self._shard_cache_built = True
        self._shard_cache_fast = False
        self._shard_weights = []
        self._shard_scales_f32 = []

        global_scale: Optional[float] = None
        if not self.single_table and self.weight_scale is not None:
            if self.weight_scale.numel() != 1 or self.weight_scale.is_meta:
                return False
            global_scale = float(self.weight_scale.detach().cpu().float().item())

        embs = [self.weight_table] if self.single_table else [
            getattr(self, f"shard_{s}") for s in range(len(self.shard_sizes))
        ]
        if not embs:
            return False

        weights: list[torch.Tensor] = []
        scales: list[Optional[float]] = []
        for emb in embs:
            if getattr(emb, "_v", None) is not None or len(getattr(emb, "weight_function", ())) > 0:
                return False
            w = getattr(emb, "weight", None)
            if w is None or w.is_meta:
                return False
            sc_val = global_scale
            if isinstance(w, comfy.ops.QuantizedTensor):
                qfmt = getattr(emb, "quant_format", None)
                if qfmt not in ("float8_e4m3fn", "float8_e5m2"):
                    return False
                raw = w._qdata.detach()
                if raw.device.type != "cpu" or raw.is_meta:
                    return False
                qsc = getattr(w._params, "scale", None)
                if qsc is not None:
                    if qsc.numel() != 1 or qsc.is_meta:
                        return False
                    qsc_f = float(qsc.detach().cpu().float().item())
                    sc_val = qsc_f if sc_val is None else (sc_val * qsc_f)
                weights.append(raw)
                scales.append(sc_val)
            else:
                raw = w.detach()
                if raw.device.type != "cpu":
                    return False
                weights.append(raw)
                scales.append(sc_val)

        self._uniform_shards = all(w.dtype == weights[0].dtype and sc == scales[0] for w, sc in zip(weights, scales))
        self._shard_weights = weights
        self._shard_scales_f32 = scales
        for weight in weights:
            advise_random_rows(weight)
        self._shard_cache_fast = True
        return True

    def _apply(self, fn, recurse=True):
        self._invalidate_shard_cache()
        # Never allow recursive .to(cuda) / .cuda() calls to migrate _comfy_host_only tables off CPU.
        moves_off_cpu = False
        try:
            probe = fn(torch.empty((0,), dtype=torch.float32, device="cpu"))
            if torch.is_tensor(probe) and probe.device.type != "cpu":
                moves_off_cpu = True
        except Exception:
            moves_off_cpu = False
        if recurse:
            for child in self.children():
                if moves_off_cpu and getattr(child, "_comfy_host_only", False):
                    continue
                child._apply(fn)
        for key, param in self._parameters.items():
            if param is None:
                continue
            if moves_off_cpu and getattr(self, "_comfy_host_only", False):
                continue
            p = fn(param)
            if (not torch.is_inference_mode_enabled()) and p.is_inference():
                p = p.clone()
            self.register_parameter(key, torch.nn.Parameter(p, requires_grad=param.requires_grad))
        for key, buf in self._buffers.items():
            if buf is not None and not (moves_off_cpu and getattr(self, "_comfy_host_only", False)):
                self._buffers[key] = fn(buf)
        return self

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        self._invalidate_shard_cache()
        if self.single_table:
            # Handle both unified `{prefix}weight` and single-shard `{prefix}shard_0.weight` checkpoints.
            for suffix in ("weight", "weight_scale", "comfy_quant"):
                dst = f"{prefix}weight_table.{suffix}"
                src_shard0 = f"{prefix}shard_0.{suffix}"
                src_flat = f"{prefix}{suffix}"
                if src_shard0 in state_dict and dst not in state_dict:
                    state_dict[dst] = state_dict.pop(src_shard0)
                if src_flat in state_dict and dst not in state_dict:
                    state_dict[dst] = state_dict.pop(src_flat)
            if f"{prefix}weight_table.weight" in state_dict:
                state_dict[f"{prefix}weight_table.weight"] = state_dict[f"{prefix}weight_table.weight"].to(device="cpu")
            if f"{prefix}weight_table.weight_scale" in state_dict:
                state_dict[f"{prefix}weight_table.weight_scale"] = state_dict[f"{prefix}weight_table.weight_scale"].to(device="cpu")
        else:
            scale_key = f"{prefix}weight_scale"
            if scale_key in state_dict:
                if state_dict[scale_key].ndim == 0:
                    state_dict[scale_key] = state_dict[scale_key].reshape(1)
                state_dict[scale_key] = state_dict[scale_key].to(device="cpu")
            for s in range(len(self.shard_sizes)):
                sk = f"{prefix}shard_{s}.weight"
                if sk in state_dict:
                    state_dict[sk] = state_dict[sk].to(device="cpu")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def _read_rows(self, row_indices: list[int], dtype: torch.dtype) -> torch.Tensor:
        """Read unique misses, retaining single-token FP8 scale and rounding order."""
        fast = self._ensure_shard_cache()
        if fast and not self.single_table and self._uniform_shards and len(row_indices) <= 128:
            # Small windows often need just one row per shard. Scale once across all misses.
            selected = []
            for row in row_indices:
                shard = bisect.bisect_right(self.offsets, row) - 1
                selected.append(self._shard_weights[shard][row - self.offsets[shard]])
            raw = torch.stack(selected)
            scale = self._shard_scales_f32[0]
            return (raw.float() * scale if scale is not None else raw).to(dtype=dtype)

        def select(shard, local):
            index = torch.from_numpy(local)
            if fast:
                raw = self._shard_weights[shard].index_select(0, index)
                scale = self._shard_scales_f32[shard]
            else:
                emb = self.weight_table if self.single_table else getattr(self, f"shard_{shard}")
                raw = emb.host_rows(index, out_dtype=dtype).detach()
                scale = None if self.single_table or self.weight_scale is None else self.weight_scale.item()
            return (raw.float() * scale if scale is not None else raw).to(dtype=dtype)

        flat = np.asarray(row_indices, dtype=np.int64)
        if self.single_table:
            return select(0, flat)
        shard_ids = np.searchsorted(self._offsets_np, flat, side="right") - 1
        rows = torch.empty((len(flat), self.head_dim), device="cpu", dtype=dtype)
        for shard in np.unique(shard_ids):
            mask = shard_ids == shard
            rows[torch.from_numpy(mask)] = select(shard, flat[mask] - self.offsets[shard])
        return rows

    def gather_single_token_pinned(
        self,
        row_indices: list[int],
        target_dtype: torch.dtype,
        *,
        pin: bool = True,
    ) -> torch.Tensor:
        rows, _ = self.staging.lookup(
            None, lambda: (row_indices, None), self._read_rows, target_dtype, torch.device("cpu"), pin=pin
        )
        return rows.view(1, 1, len(row_indices) * self.head_dim)

    def host_rows_from_cpu_indices(
        self,
        indices_np: np.ndarray,
        *,
        target_device: torch.device,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Gather all selected PLE rows on CPU into ONE reusable pinned buffer and perform ONE HtoD transfer."""
        target_dtype = out_dtype if out_dtype is not None else torch.float32
        flat_idx = np.ascontiguousarray(indices_np, dtype=np.int64).reshape(-1)
        out, _ = self.staging.lookup(
            None, lambda: (flat_idx.tolist(), None), self._read_rows, target_dtype, target_device
        )
        return out.view(*indices_np.shape, self.head_dim)

    def host_rows(self, indices: torch.Tensor, out_dtype=None) -> torch.Tensor:
        if self.single_table and indices.device.type == "cpu":
            return self.weight_table.host_rows(indices, out_dtype=out_dtype)
        idx_np = indices.detach().cpu().numpy().astype(np.int64)
        return self.host_rows_from_cpu_indices(idx_np, target_device=indices.device, out_dtype=out_dtype)


class Qwen4PLEEmbedding(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.ngram_size = config.ngram_size
        self.n_heads = config.ple_n_heads
        self.heads_per_ngram = config.ple_n_heads // max(1, config.ngram_size - 1)
        self.eos_token_id = config.ple_eos_token_id

        self.register_buffer("layer_multipliers", torch.zeros(config.ngram_size, dtype=torch.int64, device=device))
        self.register_buffer("ngram_heads_offsets", torch.zeros(config.ple_n_heads, dtype=torch.int64, device=device))
        self.register_buffer("ngram_heads_vocab_sizes", torch.ones(config.ple_n_heads, dtype=torch.int64, device=device))
        self.ngram_embedding = ShardedHostEmbedding(
            config.ple_shard_sizes, config.ple_head_dim, fp8=config.ple_fp8, device=device, dtype=dtype, ops=ops,
            cache_bytes=config.ple_cache_bytes,
        )
        self._hash_const_py_cache: Optional[tuple[Any, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = None

    def _apply(self, fn, recurse=True):
        self._hash_const_py_cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self._hash_const_py_cache = None
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _get_hash_constants_py(self) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        sig = (
            int(self.layer_multipliers.data_ptr()),
            _tensor_version_safe(self.layer_multipliers),
            int(self.ngram_heads_offsets.data_ptr()),
            _tensor_version_safe(self.ngram_heads_offsets),
            int(self.ngram_heads_vocab_sizes.data_ptr()),
            _tensor_version_safe(self.ngram_heads_vocab_sizes),
        )
        cached = self._hash_const_py_cache
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2], cached[3]
        mask64 = 0xFFFFFFFFFFFFFFFF
        mults = tuple(int(v) & mask64 for v in self.layer_multipliers.detach().cpu().tolist())
        offsets = tuple(int(v) for v in self.ngram_heads_offsets.detach().cpu().tolist())
        vocabs = tuple(int(v) & mask64 for v in self.ngram_heads_vocab_sizes.detach().cpu().tolist())
        self._hash_const_py_cache = (sig, mults, offsets, vocabs)
        return mults, offsets, vocabs

    def hash_single_token_py(self, token_id: int, prev_tokens: list[int]) -> tuple[list[int], list[int]]:
        """Compute exact 64-bit unsigned XOR n-gram row indices for one decode token in pure Python int."""
        return self._hash_token(token_id, prev_tokens, self._get_hash_constants_py())

    def _hash_token(self, token_id, prev_tokens, constants):
        mask64 = 0xFFFFFFFFFFFFFFFF
        mults, offsets, vocabs = constants
        eos = int(self.eos_token_id)
        eos_u = eos & mask64
        ngram = self.ngram_size
        h_per_ng = self.heads_per_ngram
        tok = int(token_id)
        hist_len = len(prev_tokens)

        win = [tok & mask64]
        cut = False
        for s in range(1, ngram):
            if not cut:
                p = hist_len - s
                if p < 0 or prev_tokens[p] == eos:
                    cut = True
                    win.append(eos_u)
                else:
                    win.append(int(prev_tokens[p]) & mask64)
            else:
                win.append(eos_u)

        rows = [0] * self.n_heads
        mixed = 0
        for n in range(1, ngram):
            if n == 1:
                mixed = ((win[0] * mults[0]) & mask64) ^ ((win[1] * mults[1]) & mask64)
            else:
                mixed = mixed ^ ((win[n] * mults[n]) & mask64)
            base_h = (n - 1) * h_per_ng
            for g in range(h_per_ng):
                h = base_h + g
                rows[h] = int(mixed % vocabs[h]) + offsets[h]

        keep = ngram - 1
        if keep <= 0:
            new_hist: list[int] = []
        elif hist_len >= keep:
            new_hist = (prev_tokens[-(keep - 1):] + [tok]) if keep > 1 else [tok]
        else:
            new_hist = list(prev_tokens) + [tok]
        return rows, new_hist

    def _hash_window(self, sequences, histories, constants):
        rows, updated = [], []
        for sequence, history in zip(sequences, histories):
            history = list(history)
            for token in sequence:
                indices, history = self._hash_token(token, history, constants)
                rows.extend(indices)
            updated.append(history)
        return rows, updated[0] if len(updated) == 1 else updated

    def lookup_request(self, token_ids, prev_tokens, host_token_ids):
        if host_token_ids is None:
            host_token_ids = token_ids
        if torch.is_tensor(host_token_ids):
            host_token_ids = host_token_ids.detach().cpu().tolist()
        if not host_token_ids or not isinstance(host_token_ids[0], (list, tuple)):
            host_token_ids = [host_token_ids]
        sequences = tuple(tuple(map(int, seq)) for seq in host_token_ids)
        batch, length = len(sequences), len(sequences[0])
        if batch == 1:
            histories = (tuple(prev_tokens),)
        elif not prev_tokens:
            histories = ((),) * batch
        else:
            histories = tuple(map(tuple, prev_tokens))
        if len(histories) != batch or any(len(seq) != length for seq in sequences):
            raise ValueError("PLE requires equal sequence lengths and one history per batch slot")
        # Snapshot device constants on the caller. The worker only reads host data.
        key = sequences, histories, self._get_hash_constants_py()
        return key, partial(self._hash_window, *key), (batch, length)

    def hash_ngrams_cpu(
        self,
        token_ids: Optional[torch.Tensor],
        prev_tokens: list,
        *,
        host_token_ids: Optional[list] = None,
    ) -> tuple[np.ndarray, list]:
        """Return unsigned XOR n-gram indices and independent per-slot histories."""
        _, prepare, shape = self.lookup_request(token_ids, prev_tokens, host_token_ids)
        rows, history = prepare()
        return np.asarray(rows, dtype=np.int64).reshape(*shape, self.n_heads), history

    def hash_ngrams(self, token_ids: torch.Tensor, prev_tokens: list) -> tuple[torch.Tensor, list]:
        """Compute exact 64-bit unsigned XOR n-gram table row indices on host."""
        rows_np, new_hist = self.hash_ngrams_cpu(token_ids, prev_tokens)
        return torch.from_numpy(rows_np).to(device=token_ids.device, dtype=torch.long), new_hist


class Qwen4PLE(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ngram_size = config.ngram_size
        self.conv_kernel_size = config.ple_conv_kernel_size
        hc_dim = self.hc_count * self.hidden_size
        emb_dim = config.ple_n_heads * config.ple_head_dim

        self.gpu_cache = None
        self.ple_embedding = Qwen4PLEEmbedding(config, device=device, dtype=dtype, ops=ops)
        self.key_proj = ops.Linear(emb_dim, hc_dim, bias=False, device=device, dtype=dtype)
        self.value_proj = ops.Linear(emb_dim, self.hidden_size, bias=False, device=device, dtype=dtype)
        self.norm_key = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.norm_query = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.norm_conv = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.conv1d = ops.Conv1d(
            in_channels=hc_dim,
            out_channels=hc_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=hc_dim,
            device=device,
            dtype=dtype,
        )

    def start_gpu_cache(self, config, device, dtype):
        capacity = config.gpu_ple_cache_tokens
        if capacity <= 0 or device.type != "cuda":
            return
        size = capacity * config.ple_n_heads * config.ple_head_dim * dtype.itemsize + config.vocab_size * 4
        if comfy.model_management.get_free_memory(device) < size + comfy.model_management.minimum_inference_memory():
            return
        try:
            self.gpu_cache = GPUPLECache(capacity, config.vocab_size, config.ple_n_heads, config.ple_head_dim, device, dtype)
        except torch.OutOfMemoryError:
            self.gpu_cache = None

    def _use_gpu_cache(self, shape):
        return self.gpu_cache is not None and shape[0] == 1 and 1 < shape[1] <= min(16, len(self.gpu_cache.gpu_ple_values))

    def prefetch_tokens(self, host_token_ids, ple_state=None, *, out_dtype=torch.bfloat16, pin=False):
        """Start a host gather without advancing the live decode or verify state."""
        history = ple_state.token_history if ple_state is not None and ple_state.index > 0 else []
        key, prepare, (batch, length) = self.ple_embedding.lookup_request(None, history, host_token_ids)
        table = self.ple_embedding.ngram_embedding
        size = batch * length * self.ple_embedding.n_heads * table.head_dim * out_dtype.itemsize
        if not size or size > table.staging.max_bytes:
            table.staging.cancel_prefetch()
            return
        table.staging.prefetch_tokens(key, prepare, table._read_rows, out_dtype, pin)

    def prepare_host_embedding(
        self,
        token_ids: Optional[torch.Tensor],
        ple_state: Optional[PLEState] = None,
        *,
        host_token_ids: Optional[list] = None,
        target_device: Optional[torch.device] = None,
        out_dtype: torch.dtype = torch.bfloat16,
        out: Optional[torch.Tensor] = None,
        update_history: bool = True,
    ) -> torch.Tensor:
        history = ple_state.token_history if ple_state is not None and ple_state.index > 0 else []
        key, prepare, shape = self.ple_embedding.lookup_request(token_ids, history, host_token_ids)
        table = self.ple_embedding.ngram_embedding
        cache = self.gpu_cache
        if (self._use_gpu_cache(shape) and target_device == cache.gpu_ple_values.device
                and out_dtype == cache.gpu_ple_values.dtype
                and not table.staging.has_prefetch(key, out_dtype, target_device.type == "cuda")):
            sequences, histories, constants = key
            keep = self.ngram_size - 1
            context = histories[0]
            keys = []
            for token in sequences[0]:
                keys.append((token, context))
                context = (*context, token)[-keep:] if keep else ()

            def prepare_misses(missing):
                tokens, prefixes = zip(*missing)
                return self.ple_embedding._hash_window([(t,) for t in tokens], prefixes, constants)

            rows = cache.lookup(keys, token_ids, prepare_misses, table)
            new_hist = list(context)
            if out is not None:
                out.copy_(rows.view_as(out))
                rows = out
        else:
            rows, new_hist = table.staging.lookup(
                key, prepare, table._read_rows, out_dtype, target_device or torch.device("cpu"),
                out=out, pin=target_device is None and torch.cuda.is_available(),
            )
        if update_history and ple_state is not None:
            ple_state.token_history = new_hist
        return rows.view(*shape, self.ple_embedding.n_heads * table.head_dim)

    def forward_gpu(
        self,
        x: torch.Tensor,
        pregathered_emb: torch.Tensor,
        ple_state: Optional[PLEState] = None,
        spec_ple_padded_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe GPU half of PLE consuming a pre-gathered ``[B, S, emb_dim]`` embedding."""
        batch, seq_len, c, d = x.shape
        emb = pregathered_emb.reshape(batch, seq_len, -1)

        bf16_sm_op = (
            comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", emb.device)
            if (
                1 <= batch * seq_len <= 16
                and emb.is_cuda
                and emb.dtype == torch.bfloat16
                and (int(emb.shape[-1]) % 8) == 0
            )
            else None
        )
        if (
            bf16_sm_op is not None
            and (weight := HyperConnection._resolve_plain_resident_linear_weight(self.key_proj, emb.device)) is not None
            and weight.dtype == torch.bfloat16
        ):
            k_proj_out = bf16_sm_op(emb, weight)
        else:
            k_proj_out = self.key_proj(emb)
        k = self.norm_key(k_proj_out.view(batch, seq_len, c, d))
        q = self.norm_query(x)
        if (
            bf16_sm_op is not None
            and (weight := HyperConnection._resolve_plain_resident_linear_weight(self.value_proj, emb.device)) is not None
            and weight.dtype == torch.bfloat16
        ):
            v = bf16_sm_op(emb, weight)
        elif batch == 1 and 1 < seq_len <= 8:
            v = torch.cat([self.value_proj(emb[:, s : s + 1, :]) for s in range(seq_len)], dim=1)
        else:
            v = self.value_proj(emb)  # [B, S, d]

        s = (k.float() * q.float()).sum(dim=-1, keepdim=True) * (d ** -0.5)
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp(min=1e-6))).to(x.dtype)
        gated = v.unsqueeze(2) * gate  # [B, S, C, d]

        normed = self.norm_conv(gated).reshape(batch, seq_len, c * d).transpose(1, 2)  # [B, C*d, S]
        hist_len = (self.conv_kernel_size - 1) * self.ngram_size
        if ple_state is not None and hist_len > 0:
            if ple_state.index > 0:
                padded = torch.cat([ple_state.conv_state.to(normed.dtype), normed], dim=-1)
            else:
                padded = F.pad(normed, (hist_len, 0))
            if spec_ple_padded_out is not None:
                spec_ple_padded_out.copy_(padded.to(spec_ple_padded_out.dtype))
            else:
                ple_state.conv_state.copy_(padded[:, :, -hist_len:].to(ple_state.conv_state.dtype))
        else:
            padded = F.pad(normed, (hist_len, 0))

        with comfy.ops.CastBiasWeightContext(self.conv1d, padded, offloadable=True) as (w_conv, b_conv):
            conv_out = F.silu(
                F.conv1d(padded, w_conv, b_conv, stride=1, padding=0, dilation=self.ngram_size, groups=c * d)
            )
        conv_out = conv_out.transpose(1, 2).reshape(batch, seq_len, c, d)
        return x + gated + conv_out

    def forward(
        self,
        x: torch.Tensor,
        token_ids: Optional[torch.Tensor],
        ple_state: Optional[PLEState] = None,
        host_token_ids: Optional[list[int]] = None,
        pregathered_emb: Optional[torch.Tensor] = None,
        spec_ple_padded_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pregathered_emb is not None:
            return self.forward_gpu(
                x, pregathered_emb, ple_state=ple_state, spec_ple_padded_out=spec_ple_padded_out
            )
        emb = self.prepare_host_embedding(
            token_ids,
            ple_state=ple_state,
            host_token_ids=host_token_ids,
            target_device=x.device,
            out_dtype=x.dtype,
        )
        return self.forward_gpu(x, emb, ple_state=ple_state, spec_ple_padded_out=spec_ple_padded_out)


# ==============================================================================
# Transformer Block, Backbone, and MTP Head
# ==============================================================================

def _qwen4_linear_prefetch_read(mod: Optional[nn.Module], seq_len: int) -> Any:
    """Map one Qwen4 linear module to its 1:1 hooked NVRTC consumer-credited prefetch item."""
    if mod is None or getattr(mod, "_comfy_host_only", False):
        return None
    adp = getattr(mod, "_dp4a_adapter", None)
    if adp is not None and getattr(adp, "is_group32", False) and not getattr(adp, "convrot", False):
        return mod
    if hasattr(mod, "_v"):
        if not comfy.model_prefetch._vbar_slot_is_resident(mod):
            return mod
        w = getattr(mod, "_v_weight", None)
        if w is None:
            return (getattr(mod, "weight", None), 0) if getattr(mod, "weight", None) is not None else mod
        if isinstance(w, comfy.ops.QuantizedTensor):
            return mod
        if (
            isinstance(w, torch.Tensor)
            and w.ndim == 2
            and w.dtype == torch.bfloat16
            and 1 <= seq_len <= 16
            and (w.shape[1] % 8) == 0
            and getattr(mod, "bias", None) is None
        ):
            return (w, 0)
        return None
    w = getattr(mod, "weight", None)
    if isinstance(w, comfy.ops.QuantizedTensor):
        return mod
    if (
        isinstance(w, torch.Tensor)
        and w.ndim == 2
        and w.dtype == torch.bfloat16
        and 1 <= seq_len <= 16
        and (w.shape[1] % 8) == 0
        and getattr(mod, "bias", None) is None
    ):
        return (w, 0)
    return None


def _hc_prefetch_reads(hc: HyperConnection, seq_len: int) -> list[Any]:
    """Return hooked Hyper-Connection weight reads (`W_down`, `W_inject`, `W_up`; excludes tiny `hc_norm`)."""
    reads: list[Any] = []
    for mod in (hc.input_mix_weight_down, hc.block_inject_weight, hc.input_mix_weight_up):
        item = _qwen4_linear_prefetch_read(mod, seq_len)
        if item is not None:
            reads.append(item)
    return reads


class _Qwen4RingTail:
    """Tail descriptor for `hyper_connection_mixer` + dense `lm_head` inside monolithic graphed steps."""

    def __init__(self, mixer: HyperConnection, lm_head: Optional[nn.Module]):
        self._mixer = mixer
        self._lm_head = lm_head

    def prefetch_reads(self, cache, seq_len: int = 1) -> list[Any]:
        reads = _hc_prefetch_reads(self._mixer, seq_len)
        if self._lm_head is not None:
            item = _qwen4_linear_prefetch_read(self._lm_head, seq_len)
            if item is not None:
                reads.append(item)
        return reads


class _Qwen4RingSequence:
    """Weakref-able sequence of ring layers for `prefetch_ring_begin` without mutating `nn.Module` children."""

    def __init__(self, items):
        self._items = tuple(items)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, idx):
        return self._items[idx]


class Qwen4TransformerBlock(nn.Module):
    def __init__(self, config: Qwen4Config, index: int, layer_type: Optional[str] = None, device=None, dtype=None, ops=None):
        super().__init__()
        self.layer_type = layer_type if layer_type is not None else config.layer_types[index]
        self.has_ple = (index == config.ple_layer_idx and config.ple_layer_idx >= 0)
        if self.has_ple:
            self.ple = Qwen4PLE(config, device=device, dtype=dtype, ops=ops)
        else:
            self.ple = None

        self.attn_hyper_connection = HyperConnection(config, has_inject=True, device=device, dtype=dtype, ops=ops)
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config, device=device, dtype=dtype, ops=ops)
        else:
            self.self_attn = Qwen4Attention(config, device=device, dtype=dtype, ops=ops)

        self.mlp_hyper_connection = HyperConnection(config, has_inject=True, device=device, dtype=dtype, ops=ops)
        if config.num_experts > 0:
            self.mlp = Qwen4SparseMoe(config, device=device, dtype=dtype, ops=ops)
        else:
            self.mlp = MLP(config, device=device, dtype=dtype, ops=ops)

    def spine_prefetch_modules(self) -> list[nn.Module]:
        """Return ordered pre-expert dense spine modules (strictly excluding routed experts / CLOCK slabs)."""
        mods: list[nn.Module] = []
        if self.ple is not None:
            mods.append(self.ple)
        mods.append(self.attn_hyper_connection)
        if self.layer_type == "linear_attention":
            mods.append(self.linear_attn)
        else:
            mods.append(self.self_attn)
        mods.append(self.mlp_hyper_connection)
        if isinstance(self.mlp, Qwen4SparseMoe):
            mods.extend((self.mlp.shared_expert, self.mlp.shared_expert_gate, self.mlp.gate))
        else:
            mods.append(self.mlp)
        return mods

    def prefetch_reads(self, cache, seq_len: int = 1) -> list[Any]:
        """Return exact decode weight/cache reads for the continuous credit-paced L2 prefetch ring.

        Emits hooked NVRTC kernel weight tensors only (e.g. `adp.qweight` bytes for `w8a8_g32`,
        BF16 weights for `qwen4_hc_pre_mix_bf16` / `qwen4_bf16_linear_smallm`, FP32 GDN recurrent
        state when `seq_len == 1`), strictly excluding `mlp.experts`, scales, and tiny norms so
        ring descriptor bytes match consumer kernel credits 1:1.
        """
        reads: list[Any] = []
        if self.ple is not None:
            for mod in (self.ple.key_proj, self.ple.value_proj):
                item = _qwen4_linear_prefetch_read(mod, seq_len)
                if item is not None:
                    reads.append(item)

        reads.extend(_hc_prefetch_reads(self.attn_hyper_connection, seq_len))

        if self.layer_type == "linear_attention":
            a = self.linear_attn
            for mod in (a.in_proj_qkv, a.in_proj_z):
                item = _qwen4_linear_prefetch_read(mod, seq_len)
                if item is not None:
                    reads.append(item)
            ba_cached = getattr(a, "_ba_fused_cache", None)
            if (
                ba_cached is not None
                and isinstance(ba_cached[1], torch.Tensor)
                and ba_cached[1].dtype == torch.bfloat16
                and 1 <= seq_len <= 16
                and (ba_cached[1].shape[1] % 8) == 0
            ):
                reads.append((ba_cached[1], 0))
            else:
                for mod in (a.in_proj_b, a.in_proj_a):
                    item = _qwen4_linear_prefetch_read(mod, seq_len)
                    if item is not None:
                        reads.append(item)
            if cache is not None and seq_len == 1 and getattr(cache, "prefetch_credit", None) == "delta":
                state = cache._live_tensor("value") if hasattr(cache, "_live_tensor") else getattr(cache, "recurrent_state", None)
                if state is not None and state.dtype == torch.float32 and (
                    state.device.type != "cuda"
                    or comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_decode_f32", state.device) is not None
                ):
                    reads.append(cache)
            out_item = _qwen4_linear_prefetch_read(a.out_proj, seq_len)
            if out_item is not None:
                reads.append(out_item)
        else:
            a = self.self_attn
            for mod in (a.q_proj, a.k_proj, a.v_proj):
                item = _qwen4_linear_prefetch_read(mod, seq_len)
                if item is not None:
                    reads.append(item)
            if a.indexer is not None and a.compress_ratio > 1 and a.indexer_budget >= a.compress_ratio:
                idx_item = _qwen4_linear_prefetch_read(a.indexer.index_qk_proj, seq_len)
                if idx_item is not None:
                    reads.append(idx_item)
            if a.kernel_attend(cache, seq_len):
                reads.append(cache)
            out_item = _qwen4_linear_prefetch_read(a.o_proj, seq_len)
            if out_item is not None:
                reads.append(out_item)

        reads.extend(_hc_prefetch_reads(self.mlp_hyper_connection, seq_len))

        if isinstance(self.mlp, Qwen4SparseMoe):
            sh = self.mlp.shared_expert
            sh_mods = (sh.gate_up_proj, sh.down_proj) if sh.merged_mlp else (sh.gate_proj, sh.up_proj, sh.down_proj)
            for mod in sh_mods:
                item = _qwen4_linear_prefetch_read(mod, seq_len)
                if item is not None:
                    reads.append(item)
            for mod in (self.mlp.shared_expert_gate, self.mlp.gate):
                item = _qwen4_linear_prefetch_read(mod, seq_len)
                if item is not None:
                    reads.append(item)
        else:
            m = self.mlp
            m_mods = (m.gate_up_proj, m.down_proj) if m.merged_mlp else (m.gate_proj, m.up_proj, m.down_proj)
            for mod in m_mods:
                item = _qwen4_linear_prefetch_read(mod, seq_len)
                if item is not None:
                    reads.append(item)
        return reads

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis=None,
        optimized_attention=None,
        past_key_value=None,
        position_ids: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        ple_state: Optional[PLEState] = None,
        has_padding_mask: bool = False,
        host_token_ids: Optional[list[int]] = None,
        pregathered_ple_emb: Optional[torch.Tensor] = None,
        graph_kv_pos: Optional[torch.Tensor] = None,
        graph_kv_seqlen: Optional[torch.Tensor] = None,
        graph_rope_pos: Optional[torch.Tensor] = None,
        graph_rope_cs: Optional[torch.Tensor] = None,
        graph_kv_arange: Optional[torch.Tensor] = None,
        gdn_commits: Optional[list] = None,
        spec_ple_padded_out: Optional[torch.Tensor] = None,
        attention_input_out: Optional[torch.Tensor] = None,
        deferred_moe=None,
    ):
        if self.ple is not None:
            if pregathered_ple_emb is not None:
                x = self.ple.forward_gpu(
                    x, pregathered_ple_emb, ple_state=ple_state, spec_ple_padded_out=spec_ple_padded_out
                )
            elif input_ids is not None or host_token_ids is not None:
                x = self.ple(
                    x,
                    input_ids,
                    ple_state=ple_state,
                    host_token_ids=host_token_ids,
                    spec_ple_padded_out=spec_ple_padded_out,
                )

        attn_in, attn_inject = self.attn_hyper_connection.pre_mix(x)
        if attention_input_out is not None:
            attention_input_out.copy_(attn_in[:, -attention_input_out.shape[1]:])
        if self.layer_type == "linear_attention":
            h, present_key_value = self.linear_attn(
                attn_in, past_key_value=past_key_value, gdn_commits=gdn_commits
            )
        else:
            h, present_key_value = self.self_attn(
                attn_in,
                attention_mask=attention_mask,
                freqs_cis=freqs_cis,
                optimized_attention=optimized_attention,
                past_key_value=past_key_value,
                position_ids=position_ids,
                has_padding_mask=has_padding_mask,
                graph_kv_pos=graph_kv_pos,
                graph_kv_seqlen=graph_kv_seqlen,
                graph_rope_pos=graph_rope_pos,
                graph_rope_cs=graph_rope_cs,
                graph_kv_arange=graph_kv_arange,
                verifying=gdn_commits is not None,
            )
        fused = self.mlp_hyper_connection.pre_mix_after_attention(x, h, attn_inject)
        if fused is None:
            x = self.attn_hyper_connection.post_combine(x, h, attn_inject, inplace=True)
            mlp_in, mlp_inject = self.mlp_hyper_connection.pre_mix(x)
        else:
            x, mlp_in, mlp_inject = fused
        if deferred_moe is not None:
            deferred_moe.extend((mlp_in, mlp_inject))
        elif isinstance(self.mlp, Qwen4SparseMoe):
            x = self.mlp(mlp_in, hc=(self.mlp_hyper_connection, x, mlp_inject))
        else:
            ffn_out = self.mlp(mlp_in, norm=None)
            x = self.mlp_hyper_connection.post_combine(x, ffn_out, mlp_inject, inplace=True)
        return x, present_key_value


_graph_reset = threading.local()


@contextlib.contextmanager
def _retire_graphs():
    # Wait for outstanding launches once, including nested block and prefix resets.
    previous = getattr(_graph_reset, "synchronized", None)
    if previous is None:
        _graph_reset.synchronized = False
    try:
        yield
    finally:
        if previous is None:
            del _graph_reset.synchronized


def _reset_cuda_graph_entry(entry: Any) -> None:
    if isinstance(entry, dict):
        for graph in entry.get("commit_graphs") or ():
            _reset_cuda_graph_entry(graph)
        _reset_cuda_graph_entry(entry.get("post_graph"))
        _reset_cuda_graph_entry(entry.get("graph"))
        # Commit callbacks can still reference the entry and its tensors.
        entry.clear()
        return
    graph = entry
    if hasattr(graph, "reset"):
        if torch.cuda.is_available() and isinstance(graph, torch.cuda.CUDAGraph):
            if not getattr(_graph_reset, "synchronized", False):
                torch.cuda.synchronize()
                if hasattr(_graph_reset, "synchronized"):
                    _graph_reset.synchronized = True
        try:
            graph.reset()
        except RuntimeError as exc:
            # Continue releasing other graphs and weights if the driver rejected a reset.
            logging.warning("CUDA graph reset failed: %s", exc)


_VBAR_PAGE_SIZE = 32 << 20


def _vbar_page_range(v_alloc: tuple[Any, int, int]) -> tuple[int, int]:
    """Return ``(start_page, end_page)`` covered by a ``(vbar, addr, size)`` allocation."""
    vbar, addr, size = v_alloc
    if size <= 0:
        return (0, 0)
    offset = int(addr) - int(vbar.base_addr)
    start_page = offset // _VBAR_PAGE_SIZE
    end_page = (offset + int(size) + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE
    return (start_page, end_page)


def _contiguous_page_runs(pages: set[int]) -> list[tuple[int, int]]:
    """Collapse VBAR page indices into minimal sorted half-open contiguous runs ``[(p0, p1), ...]``."""
    if not pages:
        return []
    sp = sorted(pages)
    runs: list[tuple[int, int]] = []
    start = prev = sp[0]
    for p in sp[1:]:
        if p == prev + 1:
            prev = p
        else:
            runs.append((start, prev + 1))
            start = prev = p
    runs.append((start, prev + 1))
    return runs


def _vbar_pages_have_flags(
    vbar: Any,
    pages_needed: set[int],
    required_mask: int,
) -> bool:
    """Verify every VBAR page in ``pages_needed`` satisfies ``(flags & required_mask) == required_mask``."""
    if not pages_needed:
        return True
    get_residency = getattr(vbar, "get_residency", None)
    if callable(get_residency):
        residency = get_residency()
        for p in pages_needed:
            if p < 0 or p >= len(residency) or (int(residency[p]) & required_mask) != required_mask:
                return False
    loaded_size_fn = getattr(vbar, "loaded_size", None)
    if callable(loaded_size_fn):
        if int(loaded_size_fn()) < len(pages_needed) * _VBAR_PAGE_SIZE:
            return False
    return True


def _vbar_eviction_check(vbar, bytes_to_free):
    """Check captured page ranges before freeing memory, or residency after freeing it."""
    evict_from = None
    if bytes_to_free > 0 and callable(getattr(vbar, "get_watermark", None)):
        pages = (bytes_to_free + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE
        evict_from = max(0, int(vbar.get_watermark()) - pages)

    def affected(entry):
        for owner, pages in entry.get("vbar_pages", {}).values():
            if vbar is not None and owner is not vbar:
                continue
            if bytes_to_free > 0:
                if evict_from is None or any(page >= evict_from for page in pages):
                    return True
            elif not _vbar_pages_have_flags(owner, pages, 1):
                return True
        return False

    return affected


def _resolve_vbar_module_weight(mod: nn.Module) -> Any:
    """Return the active VBAR weight tensor (or combined linear weight) for ``mod``."""
    group = getattr(mod, "_combined_linear", None)
    if group is not None and getattr(group, "_v_weight", None) is not None:
        return group._v_weight
    return getattr(mod, "_v_weight", None)


def _is_vbar_module_resident(
    mod: nn.Module,
    device: torch.device,
    *,
    require_pinned: bool = False,
) -> bool:
    """Return True iff a VBAR-backed module is resident on ``device`` (and pinned when requested)."""
    if not hasattr(mod, "_v"):
        return False
    v_sig = getattr(mod, "_v_signature", None)
    if v_sig is None:
        return False
    if require_pinned:
        prefetch = getattr(mod, "_prefetch", None)
        if prefetch is None or not prefetch.get("resident") or prefetch.get("signature") is None:
            return False
        if comfy_aimdo_vbar is not None and not comfy_aimdo_vbar.vbar_signature_compare(prefetch["signature"], v_sig):
            return False
    v_w = _resolve_vbar_module_weight(mod)
    if v_w is None:
        return False
    raw_vw = v_w._qdata if isinstance(v_w, comfy.ops.QuantizedTensor) else v_w
    if raw_vw.is_meta or raw_vw.device != device:
        return False
    if getattr(mod, "bias", None) is not None:
        v_b = getattr(mod, "_v_bias", None)
        if v_b is None or v_b.is_meta or v_b.device != device:
            return False
    return True

def _commit_prefix(gdn_commits, ple_state, ple_padded, n_acc, device):
    for kv, commit, inputs in gdn_commits:
        with _cast_verify_cache(kv, device):
            commit(kv.conv_state, kv.recurrent_state, inputs, n_acc)
    if ple_padded is not None:
        with _cast_verify_cache(ple_state, device):
            length = ple_state.conv_state.shape[-1]
            ple_state.conv_state.copy_(ple_padded[..., n_acc:n_acc + length])


def _advance_verified_prefix(caches, ple, tokens, n_acc, ngram_size, device):
    for kv in caches:
        if isinstance(kv, QSAKVCache):
            if n_acc < len(tokens):
                start, end = kv.index + n_acc, kv.index + len(tokens)
                with _cast_verify_cache(kv, device):
                    if kv.tail is not None:
                        slots = slice(max(0, start - kv.key.shape[2]), max(0, end - kv.key.shape[2]))
                        kv.tail[..., slots, :].zero_()
                        kv.scales[..., slots, :].zero_()
                    if kv.k_sink is not None:
                        prefix = kv.k_sink.shape[2]
                        kv.k_sink[:, :, start:end].zero_()
                        kv.v_sink[:, :, start:end].zero_()
                        tail = slice(max(start - prefix, 0), max(end - prefix, 0))
                        kv.k_scale[:, :, tail].zero_()
                        kv.v_scale[:, :, tail].zero_()
                    else:
                        tail = slice(start, end)
                    kv.key[:, :, tail].zero_()
                    kv.value[:, :, tail].zero_()
                    if kv.k_raw is not None:
                        kv.k_raw[:, start:end].zero_()
                        kv.pos_raw[..., start:end].zero_()
                        ratio = kv.compress_ratio
                        kv.k_pool[:, start // ratio:end // ratio].zero_()
            # Match the position and length left by the last accepted decode.
            kv.advance(n_acc - 1)
            kv.prepare(1)
            kv.advance(1)
        else:
            kv.advance(n_acc)
    if ple is not None:
        ple.advance(n_acc)
        keep = ngram_size - 1
        ple.token_history = (ple.token_history + tokens[:n_acc])[-keep:] if keep > 0 else []

@contextlib.contextmanager
def _cast_verify_cache(cache, device):
    """Writable DynamicVRAM storage needs prefetch for both verification and rollback."""
    storage = cache.storage
    if storage is None or not any(
        hasattr(weight, "_v") and getattr(weight, "_prefetch", None) is None for weight in storage.values()
    ):
        with cache.cast(device):
            yield
        return
    queue = comfy.model_prefetch.make_prefetch_queue([storage], device, {"prefetch_dynamic_vbars": True})
    comfy.model_prefetch.prefetch_queue_pop(queue, device, storage)
    try:
        with cache.cast(device):
            yield
    finally:
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None)


@contextlib.contextmanager
def _prefetch_verify_commit(caches, ple, device):
    """Reacquire writable state together after the speculative token decision."""
    stores = tuple(cache.storage for cache in (*caches, ple) if cache is not None and cache.storage is not None
                   and any(hasattr(w, "_v") for w in cache.storage.values()))
    if not stores:
        yield
        return
    queue = comfy.model_prefetch.make_prefetch_queue([stores], device, {"prefetch_dynamic_vbars": True})
    comfy.model_prefetch.prefetch_queue_pop(queue, device, stores[0])
    try:
        yield
    finally:
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None)


def _read_tokens(host, tokens):
    result = host[:tokens.numel()]
    result.copy_(tokens, non_blocking=True)
    if tokens.is_cuda:
        torch.cuda.current_stream(tokens.device).synchronize()
    return result.tolist()


def _read_speculation(host, count, predictions, proposals=None):
    parts = (count, predictions) if proposals is None else (count, predictions, proposals.flatten())
    values = _read_tokens(host, torch.cat(parts))
    end = 1 + predictions.numel()
    return values[1:1 + values[0]], values[end:] if proposals is not None else None


@dataclass(eq=False)
class _DFlash2Tail:
    draft: Qwen4DFlash2Drafter
    cache: torch.Tensor
    target: nn.Module
    proposals: torch.Tensor
    stop_tokens: tuple[int, ...]

    def __post_init__(self):
        self.accepted = self.proposals.new_empty(1)

    def __call__(self, ids, predictions, taps, start):
        self.draft.verify_tail(self.cache, self.target, self.proposals, ids, predictions, taps, start,
                               stop_tokens=self.stop_tokens, accepted_out=self.accepted)


_GRAPH_CAPTURE_STREAMS: dict[str, Any] = {}


def _alloc_commit_buffers(tree: Any) -> Any:
    """Allocate static device buffers mirroring a GDN verify commit payload."""
    if torch.is_tensor(tree):
        return torch.empty_like(tree)
    if isinstance(tree, tuple):
        return tuple(_alloc_commit_buffers(x) for x in tree)
    if isinstance(tree, list):
        return [_alloc_commit_buffers(x) for x in tree]
    return tree


def _copy_commit_buffers(dst: Any, src: Any) -> None:
    """Copy GDN verify commit tensors into static buffers inside CUDA Graph capture."""
    if torch.is_tensor(dst):
        dst.copy_(src)
    elif isinstance(dst, (tuple, list)):
        for d, s in zip(dst, src):
            _copy_commit_buffers(d, s)


def _ensure_aimdo_capture_headroom(device: torch.device, needed_bytes: int = 128 << 20) -> tuple[bool, bool]:
    """Ensure comfy-aimdo has VRAM headroom before entering CUDA Graph capture.

    When a PyTorch graph PrivatePool allocates a new segment under tight VRAM
    headroom, comfy-aimdo's ``vbars_free()`` runs ``cuCtxSynchronize()`` during
    stream capture, triggering ``CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`` and
    leaving PyTorch's caching allocator unable to release default-pool segments.
    Reclaiming cached segments and, if necessary, performing a scratch probe
    outside stream capture ensures any VBAR eviction completes safely first.

    Returns ``(has_headroom, evicted)``.
    """
    if (
        not comfy.memory_management.aimdo_enabled
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return True, False
    if getattr(aimdo_control, "lib", None) is None:
        return True, False

    extra_gb = getattr(comfy.model_management.args, "vram_headroom", None)
    extra_headroom = int(float(extra_gb) * (1 << 30)) if extra_gb else 0
    measured_floor = (256 << 20) + extra_headroom
    simple_headroom = int(aimdo_control.get_simple_vram_headroom()) + extra_headroom

    def _available_bytes() -> int:
        free_vram, total_vram = torch.cuda.mem_get_info(device)
        aimdo_used = int(aimdo_control.get_total_vram_usage())
        return min(
            int(total_vram) - simple_headroom - aimdo_used,
            int(free_vram) - measured_floor,
        )

    if _available_bytes() >= needed_bytes:
        return True, False

    # Retire any in-flight side-stream prefetch before synchronizing / freeing VBAR headroom.
    comfy.model_prefetch.invalidate_prefetch_ring(device, retire=True)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    if _available_bytes() >= needed_bytes:
        return True, False

    probe_bytes = ((needed_bytes + (32 << 20) - 1) // (32 << 20)) * (32 << 20)
    try:
        probe = torch.empty(probe_bytes, dtype=torch.uint8, device=device)
        del probe
    except RuntimeError:
        pass
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return _available_bytes() >= min(needed_bytes, 128 << 20), True


class Qwen4Transformer(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self._exec_lock = threading.RLock()
        self.config = config
        self.prefetch_dynamic_vbars = True
        self.graph_dynamic_vbar_blocks = False  # MoE host sync + eager sigmoid-GDN decode
        self.enable_block_cuda_graphs = True  # Auto-enabled for resident blocks (respects --disable-cuda-graphs)
        self.graph_block_group_size: int = 1
        self.enable_whole_model_cuda_graph = True  # Whole-model graph (non-DynamicVRAM only)
        self.persist_cuda_graphs: bool = False  # Scoped to generate() by default so downstream models see full VRAM
        self._accepts_host_token_id = True
        self.vocab_size = config.vocab_size

        self._screened_head = None
        self._screened_signature = None
        self._graph_generation: int = 0
        self._block_graphs: dict[int | tuple, dict[str, Any]] = {}
        self._block_graph_warmed: dict[int | tuple, Any] = {}
        self._tail_graph: Optional[dict[str, Any]] = None
        self._tail_graph_warmed: Optional[Any] = None
        self._tail_width = 1
        self._other_tails = {}
        self._slot_buffers = None
        self._whole_graph: Optional[dict[str, Any]] = None
        self._whole_graph_warmed: Optional[dict[str, Any]] = None
        self._whole_verify_graphs: dict[Any, dict[str, Any]] = {}
        self._whole_verify_warmed: dict[Any, dict[str, Any]] = {}
        self._rope_cos_sin_tables: dict[tuple[str, int], torch.Tensor] = {}
        self._resident_kv_pool: dict[tuple[int, str, torch.dtype, str], tuple[int, KVCacheModel]] = {}
        self._graph_capture_streams: dict[str, Any] = {}
        self._graph_pools: dict[str, Any] = {}
        self._decode_graph_buffers: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._fast_token_plan: Optional[dict[str, Any]] = None
        self._ring_layers_with_tail: Optional[tuple[tuple[int, int], _Qwen4RingSequence]] = None
        self._last_decode_tail_ctx: Optional[tuple[int, tuple[Any, ...], dict[str, Any]]] = None

        if config.num_experts:
            self.register_load_state_dict_post_hook(self._size_expert_slabs)
        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            Qwen4TransformerBlock(config, index=i, device=device, dtype=dtype, ops=ops)
            for i in range(config.num_hidden_layers)
        ])
        for layer in self.layers:
            if isinstance(layer.mlp, Qwen4SparseMoe):
                layer.mlp.experts._exec_lock = self._exec_lock
        self.hyper_connection_mixer = HyperConnection(config, has_inject=False, device=device, dtype=dtype, ops=ops)
        if config.lm_head:
            self.lm_head = ops.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

    def _size_expert_slabs(self, module, incompatible_keys):
        banks = [layer.mlp.experts for layer in self.layers if layer.mlp.experts.capacity]
        budget = self.config.expert_slab_budget_bytes
        if not banks:
            return
        if budget is None and self.config.expert_slab_max_slots is None:
            budget = comfy.ops.resolve_st16_slab_cache_mib() << 20
        if budget:
            specs = [bank.slab_spec() for bank in banks]
            for bank, count in zip(banks, _slab_capacities(specs, budget)):
                bank.capacity = min(count, bank.max_slots) if bank.max_slots else count

    def _get_ring_targets(self, past_key_values, *, include_tail: bool) -> tuple[Any, Any]:
        """Return `(ring_layers, ring_caches)` for continuous credit-paced `prefetch_ring_begin`."""
        if not include_tail:
            return self.layers, past_key_values
        lm_head = self.lm_head if (self._screened_head is None and hasattr(self, "lm_head")) else None
        key = (id(self.hyper_connection_mixer), id(lm_head))
        cached = getattr(self, "_ring_layers_with_tail", None)
        if cached is not None and cached[0] == key:
            seq = cached[1]
        else:
            seq = _Qwen4RingSequence((*self.layers, _Qwen4RingTail(self.hyper_connection_mixer, lm_head)))
            self._ring_layers_with_tail = (key, seq)
        caches = None if past_key_values is None else (*past_key_values, None)
        return seq, caches

    def _clear_fast_token_plan(self):
        if self._fast_token_plan is not None:
            self._fast_token_plan.clear()
            self._fast_token_plan = None

    def _select_tail_width(self, width):
        if width == self._tail_width:
            return
        self._other_tails[self._tail_width] = self._tail_graph, self._tail_graph_warmed
        self._tail_width = width
        self._tail_graph, self._tail_graph_warmed = self._other_tails.pop(width, (None, None))
        self._clear_fast_token_plan()

    @_retire_graphs()
    def _clear_tail_graphs(self):
        self._clear_fast_token_plan()
        count = int(self._tail_graph is not None)
        _reset_cuda_graph_entry(self._tail_graph)
        self._tail_graph = self._tail_graph_warmed = None
        for entry, _ in self._other_tails.values():
            if entry is not None:
                _reset_cuda_graph_entry(entry)
                count += 1
        self._other_tails.clear()
        return count

    def _clear_slot_buffers(self):
        buffers = self._slot_buffers
        self._slot_buffers = None
        if buffers is None or "graph" not in buffers:
            return 0
        _reset_cuda_graph_entry(buffers)
        return 1

    @_serialized
    @_retire_graphs()
    def invalidate_cuda_graphs(self) -> int:
        """Reset and clear all captured CUDA Graphs, pooled decode KV caches, RoPE tables, and capture streams."""
        comfy.model_prefetch.invalidate_prefetch_ring(retire=True)
        self._moe_prefetch_table = None
        self._ring_layers_with_tail = None
        n = (
            len(self._block_graphs) + self._clear_tail_graphs() + self._clear_slot_buffers()
            + (1 if self._whole_graph is not None else 0)
            + len(self._whole_verify_graphs)
        )
        for shared in self._decode_graph_buffers.values():
            self._clear_prefix_graphs(shared, collect=False)
        for entry in self._block_graphs.values():
            _reset_cuda_graph_entry(entry)
        _reset_cuda_graph_entry(self._whole_graph)
        for entry in self._whole_verify_graphs.values():
            _reset_cuda_graph_entry(entry)
        self._block_graphs.clear()
        self._block_graph_warmed.clear()
        self._whole_graph = None
        self._whole_graph_warmed = None
        self._whole_verify_graphs.clear()
        self._whole_verify_warmed.clear()
        for layer in self.layers:
            if layer.has_ple:
                layer.ple.gpu_cache = None
                layer.ple.ple_embedding.ngram_embedding._invalidate_shard_cache()
        self._resident_kv_pool.clear()
        self._rope_cos_sin_tables.clear()
        for layer in self.layers:
            if layer.layer_type != "linear_attention":
                layer.self_attn._rope_inv_freq_cache.clear()
            if isinstance(layer.mlp, Qwen4SparseMoe):
                n += layer.mlp.invalidate_cuda_graphs()
        self._graph_capture_streams.clear()
        self._graph_pools.clear()
        self._decode_graph_buffers.clear()
        self._last_decode_tail_ctx = None

        self._screened_head = None
        self._screened_signature = None
        self._graph_generation += 1
        if n:
            gc.collect()
        return n

    def _finish_graph_eviction(self) -> None:
        """Re-pin cuBLAS workspaces on live capture streams after a partial CUDAGraph.reset()."""
        if not self._graph_capture_streams or not torch.cuda.is_available():
            return
        has_live = (
            bool(self._block_graphs)
            or self._tail_graph is not None
            or any(entry is not None for entry, _ in self._other_tails.values())
            or self._whole_graph is not None
            or bool(self._whole_verify_graphs)
        )
        if not has_live:
            return
        for dev_key, stream in self._graph_capture_streams.items():
            dev = torch.device(dev_key)
            with torch.cuda.device(dev), torch.cuda.stream(stream):
                torch.cuda.current_blas_handle()
                one = torch.empty((2, 2), device=dev, dtype=torch.float32)
                torch.addmm(one[0], one, one)

    @staticmethod
    @_retire_graphs()
    def _clear_prefix_graphs(shared, *, collect=True):
        # Prefix graphs read intermediate tensors owned by the verify blocks.
        graphs = shared.pop("commit_graphs", None)
        if graphs:
            while graphs:
                _reset_cuda_graph_entry(graphs.pop())
            if collect:
                gc.collect()

    @_retire_graphs()
    def _invalidate_block_graph(self, group_key: Any, *, _rewarm: bool = True) -> int:
        """Reset and drop a single block or block-group CUDA Graph entry."""
        comfy.model_prefetch.invalidate_prefetch_ring(retire=True)
        self._moe_prefetch_table = None
        self._clear_fast_token_plan()
        entry = self._block_graphs.pop(group_key, None)
        self._block_graph_warmed.pop(group_key, None)
        if entry is None:
            return 0
        shared = self._decode_graph_buffers.get(entry.get("shared_key"))
        if shared is not None:
            self._clear_prefix_graphs(shared, collect=False)
        _reset_cuda_graph_entry(entry)
        if _rewarm:
            self._finish_graph_eviction()
        return 1

    @_serialized
    @_retire_graphs()
    def invalidate_vbar_cuda_graphs(self, vbar: Any = None, *, bytes_to_free: int = 0) -> int:
        """Selectively drop CUDA Graphs whose VBAR pages are being or have been evicted."""
        comfy.model_prefetch.invalidate_prefetch_ring(retire=True)
        self._moe_prefetch_table = None
        self._ring_layers_with_tail = None
        if self.config.ple_layer_idx >= 0:
            self.layers[self.config.ple_layer_idx].ple.gpu_cache = None
        dropped = self._clear_slot_buffers()
        if self._whole_graph is not None or self._whole_verify_graphs:
            dropped += (1 if self._whole_graph is not None else 0) + len(self._whole_verify_graphs)
            _reset_cuda_graph_entry(self._whole_graph)
            for entry in self._whole_verify_graphs.values():
                _reset_cuda_graph_entry(entry)
            self._whole_graph = None
            self._whole_graph_warmed = None
            self._whole_verify_graphs.clear()
            self._whole_verify_warmed.clear()
            self._graph_generation += 1

        affected = _vbar_eviction_check(vbar, bytes_to_free)
        dropped = self._drop_page_graphs(lambda entry: entry.get("post_graph") is not None
                                         or entry.get("deferred_moe") or not self._storage_current(entry) or affected(entry), dropped)
        for layer in self.layers:
            if isinstance(layer.mlp, Qwen4SparseMoe):
                dropped += layer.mlp.experts.release_slab_storage()
        return dropped

    @_retire_graphs()
    def _drop_page_graphs(self, affected, dropped=0):
        for group_key, entry in list(self._block_graphs.items()):
            if affected(entry):
                dropped += self._invalidate_block_graph(group_key, _rewarm=False)
        for width, (entry, _) in list(self._other_tails.items()):
            if entry is not None and affected(entry):
                _reset_cuda_graph_entry(entry)
                del self._other_tails[width]
                dropped += 1
        if self._tail_graph is not None and affected(self._tail_graph):
            _reset_cuda_graph_entry(self._tail_graph)
            self._tail_graph = None
            self._tail_graph_warmed = None
            dropped += 1
        if dropped > 0:
            self._clear_fast_token_plan()
            # Collect graph reference cycles once for the entire eviction.
            gc.collect()
            self._finish_graph_eviction()
        return dropped

    def _apply(self, fn, recurse=True):
        self.invalidate_cuda_graphs()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.invalidate_cuda_graphs()
        return super()._load_from_state_dict(state_dict, prefix, *args)

    def _select_tokens(self, hidden, *, draft=False):
        head, target_op, draft_op = self._screened_head
        if draft:
            return draft_op(hidden, head)
        return target_op(hidden, head)[0]

    def _get_rope_cos_sin_table(self, device: torch.device, min_len: int) -> torch.Tensor:
        """Return precomputed ``[cap, 2, half_rot]`` float32 ``(cos, sin)`` table for QSA RoPE."""
        cap = max(4096, ((int(min_len) + 4095) // 4096) * 4096)
        dev_key = str(device)
        for (dk, existing_cap), tbl in list(self._rope_cos_sin_tables.items()):
            if dk == dev_key and existing_cap >= cap:
                return tbl
        with torch.inference_mode(False), torch.no_grad():
            rotary_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
            theta_num = torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32)
            inv_freq = 1.0 / (float(self.config.rope_theta) ** (theta_num / float(rotary_dim)))
            pos = torch.arange(cap, device=device, dtype=torch.float32).unsqueeze(1)
            freqs = pos * inv_freq.unsqueeze(0)
            table = torch.stack((freqs.cos(), freqs.sin()), dim=1).contiguous()
        self._rope_cos_sin_tables = {
            k: v for k, v in self._rope_cos_sin_tables.items() if k[0] != dev_key
        }
        self._rope_cos_sin_tables[(dev_key, cap)] = table
        return table

    def _borrow_resident_kv_cache(
        self,
        batch: int,
        max_cache_len: int,
        device: torch.device,
        execution_dtype: torch.dtype,
        kv_mode: str = "bf16",
    ) -> KVCacheModel:
        """Return a reset resident GPU ``KVCacheModel`` from the pool for zero-recapture ephemeral decode."""
        pool_key = (int(batch), str(device), execution_dtype, str(kv_mode))
        cached = self._resident_kv_pool.get(pool_key)
        budget = self.config.indexer_budget
        if cached is not None and cached[0] >= int(max_cache_len) and not (max_cache_len <= budget < cached[0]):
            kv_model = cached[1]
            for kv in kv_model.caches:
                kv.index = 0
                if isinstance(kv, Qwen4LinearKV):
                    kv.conv_state.zero_()
                    kv.recurrent_state.zero_()
                elif isinstance(kv, QSAKVCache):
                    if isinstance(kv.tracker, dict):
                        kv.tracker["step"] = -1
            for extra in kv_model.extra_caches:
                extra.index = 0
                if isinstance(extra, PLEState):
                    extra.conv_state.zero_()
                    extra.token_history.clear()
            return kv_model

        # Keep at most 1 pooled entry to bound resident KV VRAM.
        self._resident_kv_pool.clear()
        cfg = self.config
        with torch.inference_mode(False), torch.no_grad():
            past_key_values = []
            shared: dict[Any, Any] = {}
            for i in range(cfg.num_hidden_layers):
                if cfg.layer_types[i] == "linear_attention":
                    recurrent_state = torch.zeros(
                        [batch, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim],
                        device=device,
                        dtype=torch.float32,
                    )
                    conv_dim = (
                        cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                        + cfg.linear_num_value_heads * cfg.linear_value_head_dim
                    )
                    conv_state = torch.zeros(
                        [batch, conv_dim, cfg.conv_kernel_size - 1],
                        device=device,
                        dtype=execution_dtype,
                    )
                    past_key_values.append(Qwen4LinearKV(conv_state, recurrent_state, 0, None, None))
                else:
                    past_key_values.append(
                        self.layers[i].self_attn.init_kv_cache(
                            batch,
                            max_cache_len,
                            device,
                            execution_dtype,
                            shared,
                            storage_device=device,
                            kv_mode=kv_mode,
                        )
                    )
            extra = []
            if cfg.ple_layer_idx >= 0:
                hist_len = max(1, (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size)
                ple_conv = torch.zeros(
                    [batch, cfg.hc_count * cfg.hidden_size, hist_len],
                    device=device,
                    dtype=execution_dtype,
                )
                extra.append(PLEState(ple_conv, None, 0, None, None))

            kv_model = KVCacheModel.__new__(KVCacheModel)
            nn.Module.__init__(kv_model)
            kv_model.caches = past_key_values
            kv_model.extra_caches = list(extra)
            kv_model.layers = nn.ModuleList()
            for c_item in kv_model.caches + kv_model.extra_caches:
                c_item.storage = None
        self._resident_kv_pool[pool_key] = (int(max_cache_len), kv_model)
        return kv_model

    def _validate_whole_model_graph_eligibility(
        self,
        device: torch.device,
        exec_dtype: torch.dtype,
        past_key_values: list[Any],
        ple_state: Optional[PLEState],
        has_padding_mask: bool,
        batch_size: int = 1,
    ) -> Optional[tuple[Any, ...]]:
        """Validate full GPU residency & graph safety across all layers + lm_head once per generation."""
        if (
            not self.enable_block_cuda_graphs
            or not self.enable_whole_model_cuda_graph
            or comfy.memory_management.aimdo_enabled
            or not 1 <= batch_size <= 16
            or comfy.model_management.args.disable_cuda_graphs
            or device.type != "cuda"
            or exec_dtype != torch.bfloat16
            or has_padding_mask
            or past_key_values is None
            or len(past_key_values) != len(self.layers)
        ):
            return None

        # Validate per-layer caches & MoE graph safety.
        kv_sig: list[Any] = []
        kv_cap = 0
        kv_mode = "bf16"
        for i, layer in enumerate(self.layers):
            if getattr(layer, "_v_block", None) is not None:
                return None
            pkv = past_key_values[i]
            if pkv is None:
                return None
            if layer.layer_type != "linear_attention":
                signature = layer.self_attn.graph_cache_signature(pkv, device)
                if signature is None or pkv.key.shape[0] != batch_size:
                    return None
                if pkv.k_sink is not None:
                    kv_mode = "int8_sink5"
                kv_cap = pkv.capacity if kv_cap == 0 else min(kv_cap, pkv.capacity)
                kv_sig.append(signature)
            else:
                if (
                    pkv.conv_state is None
                    or pkv.recurrent_state is None
                    or pkv.conv_state.is_meta
                    or pkv.recurrent_state.is_meta
                    or pkv.conv_state.device != device
                    or pkv.recurrent_state.device != device
                    or pkv.conv_state.shape[0] != batch_size or pkv.recurrent_state.shape[0] != batch_size
                    or pkv.recurrent_state.dtype != torch.float32
                ):
                    return None
                kv_sig.append((
                    "gdn",
                    int(pkv.conv_state.data_ptr()),
                    int(pkv.recurrent_state.data_ptr()),
                ))

            if layer.has_ple:
                if (
                    ple_state is None
                    or ple_state.conv_state is None
                    or ple_state.conv_state.shape[0] != batch_size
                    or ple_state.conv_state.is_meta
                    or ple_state.conv_state.device != device
                ):
                    return None
                kv_sig.append(("ple", int(ple_state.conv_state.data_ptr()), tuple(ple_state.conv_state.shape)))

            mlp = layer.mlp
            if isinstance(mlp, Qwen4SparseMoe):
                if mlp.experts.capacity or mlp.experts.tier_slots is not None or mlp.num_experts != 256 or mlp.top_k != 8:
                    return None
                if comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", device) is None:
                    return None
                gu_proj = mlp.experts.gate_up_proj
                dn_proj = mlp.experts.down_proj
                gu_nvfp4 = getattr(gu_proj, "nvfp4_bank", None)
                dn_nvfp4 = getattr(dn_proj, "nvfp4_bank", None)
                if gu_nvfp4 is not None and dn_nvfp4 is not None:
                    if comfy.ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_dp4a_ws", device) is None:
                        return None
                else:
                    if (
                        not isinstance(gu_proj.weight, torch.Tensor)
                        or not isinstance(dn_proj.weight, torch.Tensor)
                        or isinstance(gu_proj.weight, comfy.ops.QuantizedTensor)
                        or isinstance(dn_proj.weight, comfy.ops.QuantizedTensor)
                        or gu_proj.weight.ndim != 3
                        or dn_proj.weight.ndim != 3
                        or gu_proj.bias is not None
                        or dn_proj.bias is not None
                    ):
                        return None

        # Validate EVERY GPU submodule (excluding host-only PLE tables) is resident & unpatched.
        host_skip_ids: set[int] = set()
        for layer in self.layers:
            if layer.ple is not None:
                for hm in layer.ple.ple_embedding.modules():
                    host_skip_ids.add(id(hm))

        weight_sig: list[Any] = []
        for sub in self.modules():
            if id(sub) in host_skip_ids or getattr(sub, "_comfy_host_only", False):
                continue
            if len(getattr(sub, "weight_function", ())) > 0 or len(getattr(sub, "bias_function", ())) > 0:
                return None
            if getattr(sub, "weight_lowvram_function", None) is not None:
                return None
            if hasattr(sub, "_v"):
                return None
            if not _packed_graph_safe(sub, device, weight_sig):
                return None
            for p in sub._parameters.values():
                if p is None:
                    continue
                raw = p._qdata if isinstance(p, comfy.ops.QuantizedTensor) else p
                if raw.is_meta or raw.device != device:
                    return None
                weight_sig.append((int(raw.data_ptr()), _tensor_version_safe(raw)))
            for b in sub._buffers.values():
                if b is None:
                    continue
                if b.is_meta or b.device != device:
                    return None
                weight_sig.append((int(b.data_ptr()), _tensor_version_safe(b)))

        return (
            self._graph_generation,
            str(device),
            str(exec_dtype),
            kv_mode,
            kv_cap,
            tuple(kv_sig),
            tuple(weight_sig),
        )

    def _whole_graph_forward_body(
        self,
        static_tok_id: torch.Tensor,
        static_kv_pos: torch.Tensor,
        static_kv_seqlen: torch.Tensor,
        static_rope_pos: torch.Tensor,
        static_ple_emb: Optional[torch.Tensor],
        static_kv_arange: Optional[torch.Tensor],
        rope_table: torch.Tensor,
        past_key_values: list[Any],
        ple_state: Optional[PLEState],
        exec_dtype: torch.dtype,
        static_logits: torch.Tensor,
        static_next_tok: torch.Tensor,
    ) -> torch.Tensor:
        """Full 40-layer + lm_head + argmax decode step captured into a single CUDA Graph."""
        h_emb = self.embed_tokens(static_tok_id, out_dtype=exec_dtype)
        if h_emb.dtype != exec_dtype:
            h_emb = h_emb.to(exec_dtype)
        batch = h_emb.shape[0]
        res_hc = h_emb.unsqueeze(2).expand(batch, 1, self.config.hc_count, self.config.hidden_size).contiguous()
        step_rope_cs = rope_table.index_select(0, static_rope_pos.view(batch, 3)[:, 0])
        if batch == 1:
            step_rope_cs = step_rope_cs[0]

        for i, layer in enumerate(self.layers):
            res_hc, _ = layer(
                res_hc,
                attention_mask=None,
                freqs_cis=None,
                optimized_attention=None,
                past_key_value=past_key_values[i],
                position_ids=None,
                input_ids=None,
                ple_state=ple_state if layer.has_ple else None,
                pregathered_ple_emb=static_ple_emb if layer.has_ple else None,
                has_padding_mask=False,
                graph_kv_pos=static_kv_pos,
                graph_kv_seqlen=static_kv_seqlen,
                graph_rope_pos=static_rope_pos,
                graph_rope_cs=step_rope_cs,
                graph_kv_arange=static_kv_arange,
            )

        out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
        if self._screened_head is not None:
            static_next_tok.copy_(self._select_tokens(out[:, -1]))
            return res_hc
        if hasattr(self, "lm_head"):
            logits = self.lm_head(out)[:, -1]
        else:
            emb = self.embed_tokens
            if not getattr(emb, "comfy_cast_weights", False):
                logits = F.linear(out[:, -1], emb.weight.to(out), None)
            else:
                with comfy.ops.CastBiasWeightContext(emb, out[:, -1], offloadable=True) as (weight, _bias):
                    logits = F.linear(out[:, -1], weight, None)
        static_logits.copy_(logits)
        torch.argmax(logits, dim=-1, keepdim=True, out=static_next_tok)
        return res_hc

    @_serialized
    def _run_whole_model_graph_step(
        self,
        sig: tuple[Any, ...],
        host_tok_id: int,
        kv_pos: int,
        kv_seqlen: int,
        rope_pos_int: int,
        past_key_values: list[Any],
        ple_state: Optional[PLEState],
        exec_dtype: torch.dtype,
        kv_cap: int,
        counters: Optional[Any],
        sink_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one whole-model decode step: replay if captured, warm on 1st cold step, capture on 2nd."""
        dev = self.embed_tokens.weight.device
        ple_layer_idx = self.config.ple_layer_idx
        ple_mod = self.layers[ple_layer_idx].ple if ple_layer_idx >= 0 and ple_state is not None else None
        rope_table = self._get_rope_cos_sin_table(dev, max(kv_cap, rope_pos_int + 1))
        full_sig = (sig, int(rope_table.data_ptr()), int(rope_table.shape[0]))

        def _update_static_inputs(entry_dict: dict[str, Any]) -> None:
            hm = entry_dict["host_meta_i32"]
            hm[0] = int(host_tok_id)
            hm[1] = int(kv_pos)
            hm[2] = int(kv_seqlen)
            hm[3] = int(rope_pos_int)
            hm[4] = int(rope_pos_int)
            hm[5] = int(rope_pos_int)
            hm[6] = max(0, int(kv_seqlen) - int(sink_len))
            hm[7] = 0
            entry_dict["static_meta_gpu"].copy_(hm, non_blocking=True)
            if ple_mod is not None:
                ple_mod.prepare_host_embedding(
                    entry_dict["static_meta_gpu"][:1], ple_state, host_token_ids=[int(host_tok_id)], target_device=dev,
                    out_dtype=exec_dtype, out=entry_dict["static_ple_emb"],
                )

        # Fast path: whole-model CUDA Graph already captured for this exact signature!
        entry = self._whole_graph
        if entry is not None and entry["sig"] == full_sig:
            _update_static_inputs(entry)
            if resolve_moe_prefetch_mode() == "ring":
                ring_layers, ring_caches = self._get_ring_targets(past_key_values, include_tail=True)
                comfy.model_prefetch.prefetch_ring_begin(
                    ring_layers, dev, 1, ring_caches, require_malloc_graph=False,
                )
                try:
                    entry["graph"].replay()
                finally:
                    comfy.model_prefetch.prefetch_ring_end(dev)
            else:
                entry["graph"].replay()
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += 1
                counters.layers_executed += len(self.layers)
                for lt in self.config.layer_types:
                    if lt == "linear_attention":
                        counters.gdn_layers_executed += 1
                    else:
                        counters.qsa_layers_executed += 1
                if hasattr(counters, "whole_graph_replays"):
                    counters.whole_graph_replays += 1
                if hasattr(counters, "graph_block_replays"):
                    counters.graph_block_replays += len(self.layers)
                if self._screened_head is None and hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return entry["static_logits"], entry["static_next_tok"], entry["last_hc"]

        # Drop stale captured graph if signature changed.
        if entry is not None:
            _reset_cuda_graph_entry(entry)
            self._whole_graph = None
            self._whole_graph_warmed = None
            gc.collect()

        # Step 1 (Cold warmup): allocate static buffers & run the EXACT graph body eagerly once
        # to compile all NVRTC kernels and warm cuBLAS handles safely outside stream capture.
        warm = self._whole_graph_warmed
        if warm is None or warm["sig"] != full_sig:
            with torch.inference_mode(False), torch.no_grad():
                host_meta_i32 = torch.zeros((8,), dtype=torch.int32, device="cpu", pin_memory=True)
                static_meta_gpu = torch.zeros((8,), dtype=torch.int32, device=dev)
                static_ple_emb = (
                    torch.empty((1, 1, self.config.ple_n_heads * self.config.ple_head_dim), dtype=exec_dtype, device=dev)
                    if ple_mod is not None
                    else None
                )
                static_logits = torch.empty((1, 0 if self._screened_head else int(self.vocab_size)), dtype=exec_dtype, device=dev)
                static_next_tok = torch.empty((1, 1), dtype=torch.long, device=dev)
                need_arange = any(
                    layer.layer_type != "linear_attention"
                    and (
                        layer.self_attn.head_dim != 256
                        or comfy_kitchen is None
                        or not comfy_kitchen.flash_attention_decode_gqa_is_available(dev, exec_dtype)
                    )
                    for layer in self.layers
                )
                static_kv_arange = (
                    torch.arange(kv_cap, dtype=torch.int32, device=dev).view(1, 1, 1, kv_cap)
                    if (need_arange and kv_cap > 0)
                    else None
                )
            warm = {
                "sig": full_sig,
                "host_meta_i32": host_meta_i32,
                "static_meta_gpu": static_meta_gpu,
                "static_ple_emb": static_ple_emb,
                "static_logits": static_logits,
                "static_next_tok": static_next_tok,
                "static_kv_arange": static_kv_arange,
            }
            self._whole_graph_warmed = warm
            _update_static_inputs(warm)
            sm = warm["static_meta_gpu"]
            last_hc = self._whole_graph_forward_body(
                sm[0:1].view(1, 1),
                sm[1:2],
                sm[2:3],
                sm[3:6],
                warm["static_ple_emb"],
                warm["static_kv_arange"],
                rope_table,
                past_key_values,
                ple_state,
                exec_dtype,
                warm["static_logits"],
                warm["static_next_tok"],
            )
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += 1
                counters.layers_executed += len(self.layers)
                if self._screened_head is None and hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return warm["static_logits"], warm["static_next_tok"], last_hc

        # Step 2: Capture the entire 40-layer + lm_head + argmax graph ONCE, then replay once for this step!
        _update_static_inputs(warm)
        sm = warm["static_meta_gpu"]
        # Ensure ring state is initialized BEFORE capture so consumer_state_ptr(dev) != 0 is baked into NVRTC launches.
        if resolve_moe_prefetch_mode() == "ring":
            comfy.model_prefetch._prefetch_ring_is_available(dev)
        # Atomically retire live issuers and block concurrent launches across CUDA graph capture.
        cap_stream = self._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
        with comfy.model_prefetch.graph_capture_scope(dev):
            torch.cuda.synchronize(dev)
            cap_stream.wait_stream(cur_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                last_hc = self._whole_graph_forward_body(
                    sm[0:1].view(1, 1),
                    sm[1:2],
                    sm[2:3],
                    sm[3:6],
                    warm["static_ple_emb"],
                    warm["static_kv_arange"],
                    rope_table,
                    past_key_values,
                    ple_state,
                    exec_dtype,
                    warm["static_logits"],
                    warm["static_next_tok"],
                )
            cur_stream.wait_stream(cap_stream)
        graph.replay()
        self._whole_graph = {**warm, "graph": graph, "last_hc": last_hc}
        if counters is not None:
            counters.forward_calls += 1
            counters.tokens_processed += 1
            counters.layers_executed += len(self.layers)
            if hasattr(counters, "whole_graph_captures"):
                counters.whole_graph_captures += 1
            if hasattr(counters, "graph_block_captures"):
                counters.graph_block_captures += len(self.layers)
            if self._screened_head is None and hasattr(self, "lm_head"):
                counters.dense_lm_head_calls += 1
        return warm["static_logits"], warm["static_next_tok"], last_hc

    def _whole_verify_forward_body(
        self,
        verify_m: int,
        static_tok_ids: torch.Tensor,
        static_kv_pos: torch.Tensor,
        static_kv_seqlen: torch.Tensor,
        static_rope_pos: torch.Tensor,
        static_ple_emb: Optional[torch.Tensor],
        static_ple_padded: Optional[torch.Tensor],
        static_kv_arange: Optional[torch.Tensor],
        rope_table: torch.Tensor,
        past_key_values: list[Any],
        ple_state: Optional[PLEState],
        exec_dtype: torch.dtype,
        gdn_commits: list,
        static_logits: torch.Tensor,
        static_next_tok: torch.Tensor,
        static_last_hc: torch.Tensor,
        static_last_out: torch.Tensor,
        static_tap_outs: dict[int, torch.Tensor],
        draft_tail=None,
    ) -> None:
        """Full 40-layer + lm_head + argmax M-token speculative verify step with deferred GDN/PLE commit."""
        h_emb = self.embed_tokens(static_tok_ids, out_dtype=exec_dtype)
        if h_emb.dtype != exec_dtype:
            h_emb = h_emb.to(exec_dtype)
        res_hc = h_emb.unsqueeze(2).expand(1, verify_m, self.config.hc_count, self.config.hidden_size).contiguous()
        half_rot = int(rope_table.shape[-1])
        step_rope_cs = rope_table.index_select(0, static_rope_pos[:, 0]).view(verify_m, 2, half_rot)

        for i, layer in enumerate(self.layers):
            res_hc, _ = layer(
                res_hc,
                attention_mask=None,
                freqs_cis=None,
                optimized_attention=None,
                past_key_value=past_key_values[i],
                position_ids=None,
                input_ids=None,
                ple_state=ple_state if layer.has_ple else None,
                pregathered_ple_emb=static_ple_emb if layer.has_ple else None,
                has_padding_mask=False,
                graph_kv_pos=static_kv_pos,
                graph_kv_seqlen=static_kv_seqlen,
                graph_rope_pos=static_rope_pos,
                graph_rope_cs=step_rope_cs,
                graph_kv_arange=static_kv_arange,
                gdn_commits=gdn_commits,
                spec_ple_padded_out=static_ple_padded if layer.has_ple else None,
                # Checkpoint layer k denotes the normalized attention input of block k + 1.
                attention_input_out=static_tap_outs.get(i - 1),
            )

        static_last_hc.copy_(res_hc)
        out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
        static_last_out.copy_(out)
        if self._screened_head is not None:
            static_next_tok.copy_(self._select_tokens(out[0]).flatten())
        else:
            if hasattr(self, "lm_head"):
                logits = self.lm_head(out)[0]
            else:
                emb = self.embed_tokens
                if not getattr(emb, "comfy_cast_weights", False):
                    logits = F.linear(out[0], emb.weight.to(out), None)
                else:
                    with comfy.ops.CastBiasWeightContext(emb, out[0], offloadable=True) as (weight, _bias):
                        logits = F.linear(out[0], weight, None)
            static_logits.copy_(logits)
            torch.argmax(logits, dim=-1, out=static_next_tok)

        if draft_tail is not None:
            draft_tail(static_tok_ids, static_next_tok, static_tap_outs, static_kv_pos[:1])

    @_serialized
    def _run_whole_verify_graph_step(
        self,
        sig: tuple[Any, ...],
        cand_tok_ids: list[int] | torch.Tensor,
        kv_pos_start: int,
        rope_pos_start: int,
        past_key_values: list[Any],
        ple_state: Optional[PLEState],
        exec_dtype: torch.dtype,
        kv_cap: int,
        counters: Optional[Any],
        sink_len: int = 0,
        tap_layer_indices: tuple[int, ...] = (),
        draft_tail=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[int, torch.Tensor], Any]:
        """Run one M-token whole-model verify step via CUDA Graph (with accepted-prefix commit graphs)."""
        verify_m = len(cand_tok_ids)
        assert 2 <= verify_m <= 8
        dev = self.embed_tokens.weight.device
        ple_layer_idx = self.config.ple_layer_idx
        ple_mod = self.layers[ple_layer_idx].ple if ple_layer_idx >= 0 and ple_state is not None else None
        if ple_mod is not None:
            ple_mod.prefetch_tokens(cand_tok_ids, ple_state, out_dtype=exec_dtype, pin=True)
        rope_table = self._get_rope_cos_sin_table(dev, max(kv_cap, rope_pos_start + verify_m + 1))
        cache_key = (verify_m, tap_layer_indices)
        full_sig = (sig, verify_m, tap_layer_indices, id(draft_tail), int(rope_table.data_ptr()), int(rope_table.shape[0]))

        def _update_static_inputs(entry_dict: dict[str, Any]) -> None:
            hm = entry_dict["host_meta_i32"]
            for s in range(verify_m):
                if not isinstance(cand_tok_ids, torch.Tensor):
                    hm[s] = cand_tok_ids[s]
                hm[verify_m + s] = int(kv_pos_start + s)
                hm[2 * verify_m + s] = int(kv_pos_start + s + 1)
                rp = int(rope_pos_start + s)
                hm[3 * verify_m + 3 * s] = rp
                hm[3 * verify_m + 3 * s + 1] = rp
                hm[3 * verify_m + 3 * s + 2] = rp
                hm[6 * verify_m + s] = max(0, int(kv_pos_start + s + 1) - int(sink_len))
            entry_dict["static_meta_gpu"].copy_(hm, non_blocking=True)
            if isinstance(cand_tok_ids, torch.Tensor):
                entry_dict["static_meta_gpu"][:verify_m].copy_(cand_tok_ids)

            if ple_mod is not None:
                ple_mod.prepare_host_embedding(
                    entry_dict["static_meta_gpu"][:verify_m], ple_state, host_token_ids=cand_tok_ids, target_device=dev,
                    out_dtype=exec_dtype, out=entry_dict["static_ple_emb"], update_history=False,
                )

        gdn_commits = []

        def _make_commit_fn(entry_dict):
            def _commit(n_acc):
                if not 1 <= n_acc <= verify_m:
                    raise ValueError("Invalid accepted prefix length")
                graphs = entry_dict["commit_graphs"]
                if graphs is None:
                    _commit_prefix(gdn_commits, ple_state, entry_dict["static_ple_padded"], n_acc, dev)
                else:
                    graphs[n_acc - 1].replay()
                _advance_verified_prefix(past_key_values, ple_state, cand_tok_ids, n_acc, self.config.ngram_size, dev)

            return self._locked_commit(_commit)

        entry = self._whole_verify_graphs.get(cache_key)
        if entry is not None and entry["sig"] == full_sig:
            _update_static_inputs(entry)
            if resolve_moe_prefetch_mode() == "ring" and draft_tail is None:
                ring_layers, ring_caches = self._get_ring_targets(past_key_values, include_tail=True)
                comfy.model_prefetch.prefetch_ring_begin(
                    ring_layers, dev, verify_m, ring_caches, require_malloc_graph=False,
                )
                try:
                    entry["graph"].replay()
                finally:
                    comfy.model_prefetch.prefetch_ring_end(dev)
            else:
                entry["graph"].replay()
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += verify_m
                counters.layers_executed += len(self.layers)
                for lt in self.config.layer_types:
                    if lt == "linear_attention":
                        counters.gdn_layers_executed += 1
                    else:
                        counters.qsa_layers_executed += 1
                if hasattr(counters, "whole_graph_replays"):
                    counters.whole_graph_replays += 1
                if hasattr(counters, "graph_block_replays"):
                    counters.graph_block_replays += len(self.layers)
                if self._screened_head is None and hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return (
                entry["static_logits"],
                entry["static_next_tok"],
                entry["static_last_hc"],
                entry["static_last_out"],
                entry["static_tap_outs"],
                _make_commit_fn(entry),
            )

        if entry is not None:
            _reset_cuda_graph_entry(entry)
            self._whole_verify_graphs.pop(cache_key, None)
            self._whole_verify_warmed.pop(cache_key, None)
            gc.collect()

        warm = self._whole_verify_warmed.get(cache_key)
        if warm is None or warm["sig"] != full_sig:
            with torch.inference_mode(False), torch.no_grad():
                meta_len = ((7 * verify_m + 7) // 8) * 8
                host_meta_i32 = torch.zeros((meta_len,), dtype=torch.int32, device="cpu", pin_memory=True)
                static_meta_gpu = torch.zeros((meta_len,), dtype=torch.int32, device=dev)
                static_ple_emb = (
                    torch.empty((1, verify_m, self.config.ple_n_heads * self.config.ple_head_dim), dtype=exec_dtype, device=dev)
                    if ple_mod is not None
                    else None
                )
                ple_hist_len = (
                    int(ple_state.conv_state.shape[-1])
                    if (ple_layer_idx >= 0 and ple_state is not None and ple_state.conv_state is not None)
                    else 0
                )
                static_ple_padded = (
                    torch.empty(
                        (1, int(ple_state.conv_state.shape[1]), ple_hist_len + verify_m),
                        dtype=ple_state.conv_state.dtype,
                        device=dev,
                    )
                    if ple_hist_len > 0
                    else None
                )
                static_logits = torch.empty((verify_m, 0 if self._screened_head else int(self.vocab_size)), dtype=exec_dtype, device=dev)
                static_next_tok = torch.empty((verify_m,), dtype=torch.long, device=dev)
                static_last_hc = torch.empty(
                    (1, verify_m, int(self.config.hc_count), int(self.config.hidden_size)),
                    dtype=exec_dtype,
                    device=dev,
                )
                static_last_out = torch.empty(
                    (1, verify_m, int(self.config.hidden_size)),
                    dtype=exec_dtype,
                    device=dev,
                )
                static_tap_outs = {
                    int(ti): torch.empty((1, verify_m, int(self.config.hidden_size)), dtype=exec_dtype, device=dev)
                    for ti in tap_layer_indices
                }
                need_arange = any(
                    layer.layer_type != "linear_attention"
                    and (
                        layer.self_attn.head_dim != 256
                        or comfy_kitchen is None
                        or not comfy_kitchen.flash_attention_decode_gqa_is_available(dev, exec_dtype)
                    )
                    for layer in self.layers
                )
                static_kv_arange = (
                    torch.arange(kv_cap, dtype=torch.int32, device=dev).view(1, 1, 1, kv_cap)
                    if (need_arange and kv_cap > 0)
                    else None
                )
            warm = {
                "sig": full_sig,
                "host_meta_i32": host_meta_i32,
                "static_meta_gpu": static_meta_gpu,
                "static_ple_emb": static_ple_emb,
                "static_ple_padded": static_ple_padded,
                "static_logits": static_logits,
                "static_next_tok": static_next_tok,
                "static_last_hc": static_last_hc,
                "static_last_out": static_last_out,
                "static_tap_outs": static_tap_outs,
                "static_kv_arange": static_kv_arange,
                "commit_graphs": None,
            }
            self._whole_verify_warmed[cache_key] = warm
            _update_static_inputs(warm)
            sm = warm["static_meta_gpu"]
            self._whole_verify_forward_body(
                verify_m,
                sm[0:verify_m].view(1, verify_m),
                sm[verify_m : 2 * verify_m],
                sm[2 * verify_m : 3 * verify_m],
                sm[3 * verify_m : 6 * verify_m].view(verify_m, 3),
                warm["static_ple_emb"],
                warm["static_ple_padded"],
                warm["static_kv_arange"],
                rope_table,
                past_key_values,
                ple_state,
                exec_dtype,
                gdn_commits,
                warm["static_logits"],
                warm["static_next_tok"],
                warm["static_last_hc"],
                warm["static_last_out"],
                warm["static_tap_outs"],
                draft_tail,
            )
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += verify_m
                counters.layers_executed += len(self.layers)
                if self._screened_head is None and hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return (
                warm["static_logits"],
                warm["static_next_tok"],
                warm["static_last_hc"],
                warm["static_last_out"],
                warm["static_tap_outs"],
                _make_commit_fn(warm),
            )

        _update_static_inputs(warm)
        sm = warm["static_meta_gpu"]
        # Ensure ring state is initialized BEFORE capture so consumer_state_ptr(dev) != 0 is baked into NVRTC launches.
        if resolve_moe_prefetch_mode() == "ring" and draft_tail is None:
            comfy.model_prefetch._prefetch_ring_is_available(dev)
        # Atomically retire live issuers and block concurrent launches across CUDA graph capture.
        cap_stream = self._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
        with comfy.model_prefetch.graph_capture_scope(dev):
            torch.cuda.synchronize(dev)
            cap_stream.wait_stream(cur_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                self._whole_verify_forward_body(
                    verify_m,
                    sm[0:verify_m].view(1, verify_m),
                    sm[verify_m : 2 * verify_m],
                    sm[2 * verify_m : 3 * verify_m],
                    sm[3 * verify_m : 6 * verify_m].view(verify_m, 3),
                    warm["static_ple_emb"],
                    warm["static_ple_padded"],
                    warm["static_kv_arange"],
                    rope_table,
                    past_key_values,
                    ple_state,
                    exec_dtype,
                    gdn_commits,
                    warm["static_logits"],
                    warm["static_next_tok"],
                    warm["static_last_hc"],
                    warm["static_last_out"],
                    warm["static_tap_outs"],
                    draft_tail,
                )
            commit_graphs = []
            for n_acc in range(1, verify_m + 1):
                commit_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(commit_graph, stream=cap_stream):
                    _commit_prefix(gdn_commits, ple_state, warm["static_ple_padded"], n_acc, dev)
                commit_graphs.append(commit_graph)
        cur_stream.wait_stream(cap_stream)
        graph.replay()
        captured_entry = {**warm, "graph": graph, "commit_graphs": commit_graphs}
        self._whole_verify_graphs[cache_key] = captured_entry
        if counters is not None:
            counters.forward_calls += 1
            counters.tokens_processed += verify_m
            counters.layers_executed += len(self.layers)
            if hasattr(counters, "whole_graph_captures"):
                counters.whole_graph_captures += 1
            if hasattr(counters, "graph_block_captures"):
                counters.graph_block_captures += len(self.layers)
            if self._screened_head is None and hasattr(self, "lm_head"):
                counters.dense_lm_head_calls += 1
        return (
            captured_entry["static_logits"],
            captured_entry["static_next_tok"],
            captured_entry["static_last_hc"],
            captured_entry["static_last_out"],
            captured_entry["static_tap_outs"],
            _make_commit_fn(captured_entry),
        )

    def _locked_commit(self, commit):
        generation = self._graph_generation

        def run(n_acc):
            with self._exec_lock:
                if generation != self._graph_generation:
                    raise RuntimeError("Verification state was invalidated before commit")
                commit(n_acc)
        return run

    @_serialized
    def _commit_block_prefix(self, shared, commits, ple, count, device):
        padded = shared["padded"]
        with contextlib.ExitStack() as stack:
            states = [kv for kv, _, _ in commits]
            if padded is not None:
                states.append(ple)
            addresses = []
            for state in states:
                if state.storage is not None:
                    for weight in state.storage.values():
                        if hasattr(weight, "_v"):
                            if not _is_vbar_module_resident(weight, device, require_pinned=True):
                                self._clear_prefix_graphs(shared)
                                stack.close()
                                return _commit_prefix(commits, ple, padded, count, device)
                            addresses.append(tuple(weight._v_signature))
                stack.enter_context(state.cast(device))
                addresses.append(state.conv_state.data_ptr())
                if state is not ple:
                    addresses.append(state.recurrent_state.data_ptr())
            if addresses != shared.get("commit_addresses"):
                self._clear_prefix_graphs(shared)
                shared["commit_addresses"] = addresses
            if "commit_graphs" not in shared:
                has_headroom, _ = _ensure_aimdo_capture_headroom(device, 128 << 20)
                if not has_headroom:
                    stack.close()
                    return _commit_prefix(commits, ple, padded, count, device)
                stream = self._get_graph_capture_stream(device)
                current = torch.cuda.current_stream(device)
                stream.wait_stream(current)
                graphs = []
                try:
                    for accepted in range(1, shared["positions"].numel() + 1):
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                            for kv, commit, inputs in commits:
                                commit(kv.conv_state, kv.recurrent_state, inputs, accepted)
                            if padded is not None:
                                ple.conv_state.copy_(padded[..., accepted:accepted + ple.conv_state.shape[-1]])
                        graphs.append(graph)
                except RuntimeError:
                    for graph in graphs:
                        _reset_cuda_graph_entry(graph)
                    self._finish_graph_eviction()
                    stack.close()
                    return _commit_prefix(commits, ple, padded, count, device)
                current.wait_stream(stream)
                shared["commit_graphs"] = graphs
            shared["commit_graphs"][count - 1].replay()

    @_serialized
    def _run_eager_verify_step(
        self,
        cand_tok_ids: list[int] | torch.Tensor,
        past_key_values: list[Any],
        ple_state: Optional[PLEState],
        device: torch.device,
        exec_dtype: torch.dtype,
        *,
        next_pos: Optional[int] = None,
        counters: Optional[Any] = None,
        tap_outs=None,
        draft_tail=None,
        device_tokens=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        """Run verification through the normal block prefetch and cache cast contexts."""
        verify_m = len(cand_tok_ids)
        assert 2 <= verify_m <= 8
        if device_tokens is not None:
            tok_ids_t = device_tokens.view(1, -1)
        elif isinstance(cand_tok_ids, torch.Tensor):
            tok_ids_t = cand_tok_ids.view(1, -1)
        else:
            tok_ids_t = torch.tensor([cand_tok_ids], dtype=torch.long, device=device)

        ple_layer_idx = self.config.ple_layer_idx
        ple_mod = self.layers[ple_layer_idx].ple if ple_layer_idx >= 0 else None
        if ple_mod is not None:
            ple_mod.prefetch_tokens(cand_tok_ids, ple_state, out_dtype=exec_dtype, pin=device.type == "cuda")
        embed = self.embed_tokens
        if (
            hasattr(embed, "_v")
            and embed.weight_lowvram_function is None
            and len(embed.weight_function) == 0
            and comfy.ops.vbar_above_watermark(embed)
        ):
            h_emb = embed.host_rows(tok_ids_t, out_dtype=exec_dtype)
        else:
            h_emb = embed(tok_ids_t).to(exec_dtype)

        past_len = int(past_key_values[0].index) if past_key_values else 0
        rope_pos_start = int(next_pos) if next_pos is not None else past_len
        step_pos_ids = torch.arange(
            rope_pos_start, rope_pos_start + verify_m, device=device, dtype=torch.long
        ).unsqueeze(0)
        ple_emb = None
        if ple_mod is not None:
            ple_emb = ple_mod.prepare_host_embedding(
                tok_ids_t, ple_state, host_token_ids=cand_tok_ids, target_device=device, out_dtype=exec_dtype, update_history=False
            )
        ple_padded = None
        if ple_mod is not None and ple_state is not None:
            # The backing tensor may be meta outside the cast context. Only its geometry is needed.
            conv = ple_state.conv_state
            if conv is not None and conv.shape[-1]:
                ple_padded = torch.empty((*conv.shape[:-1], conv.shape[-1] + verify_m), dtype=conv.dtype, device=device)

        gdn_commits = []
        tag, result, _ = self.forward(
            None, embeds=h_emb, position_ids=step_pos_ids, past_key_values=past_key_values,
            input_ids=tok_ids_t, ple_state=ple_state, host_token_ids=cand_tok_ids,
            gdn_commits=gdn_commits, spec_ple_padded_out=ple_padded, tap_outs=tap_outs, pregathered_ple_emb=ple_emb,
            skip_final_pre_mix=True, run_fast_tail=True, tail_greedy_only=True, draft_tail=draft_tail,
        )
        tail = None
        res_hc = result
        if self._last_decode_tail_ctx is not None:
            slot, key, shared = self._last_decode_tail_ctx
            ple_padded = shared["padded"]
            if tag == "fast_tail":
                tail = result
                res_hc = shared["static_hc"][slot]
            else:
                tail = self._run_tail_step(
                    res_hc, greedy_only=True, counters=counters, tail_slot=slot,
                    shared_key=key, shared=shared, draft_tail=draft_tail,
                )
        if tail is None:
            logits, v_argmax = self._project_tail(res_hc, True)
            if self._screened_head is None and hasattr(self, "lm_head") and counters is not None:
                counters.dense_lm_head_calls += 1
            if draft_tail is not None:
                draft_tail(tok_ids_t, v_argmax.flatten(), tap_outs, past_len)
        else:
            logits, v_argmax = tail
        v_argmax = v_argmax.flatten()

        def _commit(n_acc: int) -> None:
            if not 1 <= n_acc <= verify_m:
                raise ValueError("Invalid accepted prefix length")
            scope = _prefetch_verify_commit(past_key_values, ple_state, device) if tag == "fast_tail" else contextlib.nullcontext()
            with scope:
                if tag == "fast_tail" and device.type == "cuda":
                    self._commit_block_prefix(shared, gdn_commits, ple_state, n_acc, device)
                else:
                    _commit_prefix(gdn_commits, ple_state, ple_padded, n_acc, device)
                _advance_verified_prefix(past_key_values, ple_state, cand_tok_ids, n_acc, self.config.ngram_size, device)

        return logits, v_argmax, res_hc, self._locked_commit(_commit)

    def _get_graph_capture_stream(self, device: torch.device):
        key = str(device)
        stream = self._graph_capture_streams.get(key)
        if stream is None:
            # Reuse one capture stream per device across graph invalidations so
            # PyTorch does not round-robin across its 32-stream pool and retain
            # a separate cuBLAS/cuBLASLt workspace on every cycle.
            stream = _GRAPH_CAPTURE_STREAMS.get(key)
            if stream is None:
                stream = torch.cuda.Stream(device=device)
                _GRAPH_CAPTURE_STREAMS[key] = stream
            with torch.cuda.device(device), torch.cuda.stream(stream):
                torch.cuda.current_blas_handle()
                one = torch.empty((2, 2), device=device, dtype=torch.float32)
                torch.addmm(one[0], one, one)
            self._graph_capture_streams[key] = stream
        return stream

    def _get_graph_pool(self, device: torch.device):
        key = str(device)
        pool = self._graph_pools.get(key)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self._graph_pools[key] = pool
        return pool

    def _get_decode_graph_buffers(self, res_hc, freqs_cis, decode, ple_emb, ple_padded, taps, verifying):
        """Stage one set of device inputs for every block in a decode or verify step."""
        device = res_hc.device
        freqs = (freqs_cis,) if torch.is_tensor(freqs_cis) else freqs_cis
        key = (
            device, res_hc.shape, res_hc.dtype, verifying,
            tuple((t.shape, t.dtype) for t in freqs),
            tuple((name, t.shape, t.dtype) for name, t in decode.items()),
            tuple((t.shape, t.dtype) if t is not None else None for t in (ple_emb, ple_padded)),
            tuple((i, t.shape, t.dtype) for i, t in taps.items()),
        )
        shared = self._decode_graph_buffers.get(key)
        if shared is None:
            with torch.inference_mode(False), torch.no_grad():
                shared = {
                    "static_hc": (torch.empty_like(res_hc), torch.empty_like(res_hc)),
                    "static_freqs": tuple(torch.empty_like(t) for t in freqs),
                    "decode": {name: torch.empty_like(t) for name, t in decode.items()},
                    "positions": torch.empty(res_hc.shape[1], dtype=torch.long, device=device),
                    "arange": {},
                    "ple": torch.empty_like(ple_emb) if ple_emb is not None else None,
                    "padded": torch.empty_like(ple_padded) if ple_padded is not None else None,
                    "taps": {i: torch.empty_like(t) for i, t in taps.items()},
                    "ids": torch.empty(res_hc.shape[:2], dtype=torch.long, device=device) if taps else None,
                    "commit_buffers": {},
                }
            self._decode_graph_buffers[key] = shared
        for dst, src in zip(shared["static_freqs"], freqs):
            dst.copy_(src)
        for name, t in decode.items():
            shared["decode"][name].copy_(t)
        if ple_emb is not None:
            shared["ple"].copy_(ple_emb)
        return key, shared

    def _group_kv_fast_key(
        self,
        layer_indices: tuple[int, ...],
        past_key_values: Any,
        ple_state: Optional[PLEState] = None,
    ) -> Optional[tuple[tuple[int, ...], int]]:
        """Return ``(kv_ptrs, min_kv_limit)`` for O(1) fast-path validation, or None if unavailable."""
        if past_key_values is None:
            return None

        def _resolve_kv_tensor(storage: Any, storage_key: str, fallback: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if storage is not None and storage_key in storage:
                ww = storage[storage_key]
                if getattr(ww, "comfy_cast_weights", False):
                    if getattr(ww, "_v_signature", None) is None:
                        return None
                    return getattr(ww, "_v_weight", None)
                return getattr(ww, "weight", fallback)
            return fallback

        ptrs: list[int] = []
        kv_limit = 1 << 60
        for idx in layer_indices:
            layer = self.layers[idx]
            pkv = past_key_values[idx]
            if pkv is None:
                return None
            if layer.has_ple and ple_state is None:
                return None
            for cache in ((pkv, ple_state) if layer.has_ple else (pkv,)):
                for name, (owner, attr) in cache.state_tensors().items():
                    tensor = _resolve_kv_tensor(cache.storage, name, getattr(owner, attr))
                    if tensor is None or tensor.is_meta:
                        return None
                    ptrs.append(tensor.data_ptr())
            if layer.layer_type != "linear_attention":
                if pkv.tail is not None and pkv.index < pkv.key.shape[2]:
                    return None
                kv_limit = min(kv_limit, pkv.capacity)
        return tuple(ptrs), kv_limit

    def _snapshot_vbar_residency(self) -> dict[int, tuple[Any, list[int], int]]:
        """Take one residency + loaded_size snapshot per VBAR referenced by captured graphs."""
        snap: dict[int, tuple[Any, list[int], int]] = {}
        entries = list(self._block_graphs.values())
        if self._tail_graph is not None:
            entries.append(self._tail_graph)
        for entry in entries:
            vp = entry.get("vbar_pages")
            if not vp:
                continue
            for vid, (vb, _) in vp.items():
                if vid in snap:
                    continue
                if hasattr(vb, "_ptr") and vb._ptr is None:
                    snap[vid] = (vb, [], 0)
                    continue
                get_res = getattr(vb, "get_residency", None)
                res = get_res() if callable(get_res) else []
                ls_fn = getattr(vb, "loaded_size", None)
                ls = int(ls_fn()) if callable(ls_fn) else len(res) * _VBAR_PAGE_SIZE
                snap[vid] = (vb, res, ls)
        return snap

    @staticmethod
    def _entry_pages_resident(
        entry: dict[str, Any],
        snap: dict[int, tuple[Any, list[int], int]],
        required_mask: int = 1,
    ) -> bool:
        """Check whether every VBAR page recorded on ``entry`` is resident in ``snap``."""
        vp = entry.get("vbar_pages")
        if not vp:
            return True
        for vid, (_, pages) in vp.items():
            if not pages:
                continue
            item = snap.get(vid)
            if item is None:
                return False
            _, res, loaded = item
            if loaded < len(pages) * _VBAR_PAGE_SIZE:
                return False
            n = len(res)
            for p in pages:
                if p < 0 or p >= n or (int(res[p]) & required_mask) != required_mask:
                    return False
        return True

    @staticmethod
    def _entry_has_patches(entry: dict[str, Any]) -> bool:
        """Return True if any module captured by ``entry`` acquired weight/bias hooks or lowvram functions."""
        for m in entry.get("patch_modules", ()):
            if (
                m.weight_function
                or m.bias_function
                or getattr(m, "weight_lowvram_function", None) is not None
                or getattr(m, "bias_lowvram_function", None) is not None
            ):
                return True
        return False

    def _execute_fast_token_plan(
        self,
        fast_entries: list[dict[str, Any]],
        tail_entry: Optional[dict[str, Any]],
        res_hc: torch.Tensor,
        shared: dict[str, Any],
        past_key_values: list[Any],
        next_key_values: list[Any],
        gdn_commits: list[Any],
        ple_state: Optional[PLEState],
        *,
        seq_len: int,
        verifying: bool,
        counters: Optional[Any],
    ) -> tuple[bool, Any]:
        """Pin contiguous VBAR spans, run fast-token replays (wrapped in continuous ring when `mode == "ring"`), and unpin."""
        tail_ok = tail_entry is not None
        spans = self._get_fast_token_plan(fast_entries, tail_entry)
        pinned: list[tuple[Any, int, int]] = []
        stale = None
        fast_done = False
        try:
            for vb, p0, p1, alloc, size, expected in spans:
                sig = vb.fault(alloc, size)
                if sig is None:
                    stale = (id(vb), range(p0, p1))
                    break
                pinned.append((vb, alloc, size))
                for offset, serial in expected:
                    if int(sig[offset]) != serial:
                        stale = (id(vb), {p0 + i for i, s in expected if int(sig[i]) != s})
                        break
                if stale is not None:
                    break
            if stale is None:
                shared["static_hc"][0].copy_(res_hc)
                mode = resolve_moe_prefetch_mode()
                is_slabbed = any(e.get("post_graph") is not None for e in fast_entries)
                use_ring = (
                    mode == "ring"
                    and not is_slabbed
                    and (not tail_ok or tail_entry.get("draft_tail") is None)
                )
                if use_ring:
                    ring_layers, ring_caches = self._get_ring_targets(
                        past_key_values, include_tail=tail_ok,
                    )
                    comfy.model_prefetch.prefetch_ring_begin(
                        ring_layers, res_hc.device, seq_len, ring_caches, require_malloc_graph=False,
                    )
                    try:
                        for replay in self._fast_token_plan["replays"]:
                            replay()
                    finally:
                        comfy.model_prefetch.prefetch_ring_end(res_hc.device)
                elif mode in ("tail", "spine_tail"):
                    try:
                        for replay in self._fast_token_plan["replays"]:
                            replay()
                    finally:
                        comfy.model_prefetch.prefetch_ring_end(res_hc.device)
                else:
                    for replay in self._fast_token_plan["replays"]:
                        replay()
                for idx, commit, inputs in self._fast_token_plan["updates"]:
                    gdn_commits.append((past_key_values[idx], commit, inputs))
                if not verifying:
                    for kv in next_key_values:
                        kv.advance(seq_len)
                    if ple_state is not None and self.config.ple_layer_idx >= 0:
                        ple_state.advance(seq_len)
                if counters is not None:
                    counters.layers_executed += len(self.layers)
                    for lt in self.config.layer_types:
                        if lt == "linear_attention":
                            counters.gdn_layers_executed += 1
                        else:
                            counters.qsa_layers_executed += 1
                    if hasattr(counters, "graph_block_replays"):
                        counters.graph_block_replays += len(fast_entries)
                    if tail_ok:
                        if hasattr(counters, "tail_graph_replays"):
                            counters.tail_graph_replays += 1
                        if self._screened_head is None and hasattr(self, "lm_head"):
                            counters.dense_lm_head_calls += 1
                fast_done = True
        finally:
            for vb, alloc, size in pinned:
                vb.unpin(alloc, size)
        return fast_done, stale

    def _get_fast_token_plan(
        self,
        fast_entries: list[dict[str, Any]],
        tail_entry: Optional[dict[str, Any]],
    ) -> list[tuple[Any, int, int, int, int, tuple[tuple[int, int], ...]]]:
        """Return cached contiguous VBAR pin spans + expected page serials for a fully-resident decode step."""
        plan_key = (
            self._graph_generation,
            tuple(id(e) for e in fast_entries),
            id(tail_entry) if tail_entry is not None else 0,
        )
        cached = self._fast_token_plan
        if cached is not None and cached["key"] == plan_key:
            return cached["spans"]

        by_vbar: dict[int, tuple[Any, dict[int, set[int]]]] = {}
        all_entries = fast_entries + ([tail_entry] if tail_entry is not None else [])
        for entry in all_entries:
            vp = entry.get("vbar_pages") or {}
            vs = entry.get("vbar_page_serials") or {}
            for vid, (vb, pages) in vp.items():
                if not pages:
                    continue
                # Adjacent blocks can share a page. After a partial reload both
                # captures must match the pinned serial before either can run.
                _, serials = by_vbar.setdefault(vid, (vb, {}))
                captured = vs.get(vid, {})
                for page in pages:
                    serials.setdefault(page, set()).add(captured.get(page, -1))

        spans: list[tuple[Any, int, int, int, int, tuple[tuple[int, int], ...]]] = []
        for vb, serials in by_vbar.values():
            base = int(vb.base_addr)
            for p0, p1 in _contiguous_page_runs(set(serials)):
                alloc = base + p0 * _VBAR_PAGE_SIZE
                size = (p1 - p0) * _VBAR_PAGE_SIZE
                expected = tuple((p - p0, serial) for p in range(p0, p1) for serial in serials[p])
                spans.append((vb, p0, p1, alloc, size, expected))
        self._clear_fast_token_plan()
        self._fast_token_plan = {
            "key": plan_key, "spans": spans,
            "replays": tuple(partial(self._replay_fast_entry, e) for e in all_entries),
            "updates": tuple(update for e in fast_entries for update in e["updates"]),
        }
        return spans

    def _moe_prefetch_spine_once(self, layer_idx: int, device: torch.device, seq_len: int, *, phase: str) -> bool:
        """Launch bounded finite `prefetch_once` over VBAR-resident dense spine of `layers[layer_idx]`.

        Pre-stages ALL blocks' dense spine regions ONCE per stable generation into immutable
        disjoint slices of the per-device pool (`StagedPrefetchOnceTable`), so steady-state
        decode executes in O(1) with ZERO residency walks, ZERO H2D copies, ZERO Event.synchronize(),
        and ZERO per-layer retire. Rebuilds/invalidates automatically on PREFETCH_RING_GENERATION
        or GRAPH_MUTATION_GENERATION bumps, refuses to launch inside `graph_capture_scope(device)`,
        and skips launching when lookahead policy resolves to `<= 0` (e.g.
        `COMFY_PREFETCH_RING_LOOKAHEAD_MIB=0` or unmeasured L2 default `0`) instead of passing
        `max_bytes=0` (unlimited). Strictly excludes routed experts / CLOCK slabs so host-pinned
        slab fills and eviction slots are never touched.
        """
        if layer_idx < 0 or layer_idx >= len(self.layers):
            return False
        mode = resolve_moe_prefetch_mode()
        if mode in ("off", "ring"):
            return False
        if phase == "spine" and (mode != "spine_tail" and not (mode == "tail" and layer_idx == 0)):
            return False
        dev = comfy.model_prefetch._normalize_cuda_device(device)
        raw_env = os.environ.get("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "")
        table = getattr(self, "_moe_prefetch_table", None)
        if (
            table is not None
            and table.device == dev
            and table.seq_len == seq_len
            and table.lookahead_env == raw_env
        ):
            res = comfy.model_prefetch.launch_prefetch_once_block(table, layer_idx)
            if res is not None:
                if res:
                    counters = getattr(self, "execution_counters", None)
                    if counters is not None:
                        if phase == "spine":
                            counters.moe_prefetch_spine_launches += 1
                        else:
                            counters.moe_prefetch_tail_launches += 1
                return res
        env_override = comfy.model_prefetch._env_prefetch_ring_lookahead_mib()
        if env_override is not None and env_override[0] <= 0:
            self._moe_prefetch_table = None
            return False
        lookahead_bytes, _ = comfy.model_prefetch.prefetch_ring_lookahead(dev)
        if dev.type == "cuda" and lookahead_bytes <= 0:
            self._moe_prefetch_table = None
            return False
        table = comfy.model_prefetch.build_prefetch_once_table(
            [layer.spine_prefetch_modules() for layer in self.layers],
            dev,
            seq_len=seq_len,
            max_bytes=lookahead_bytes,
            lookahead_env=raw_env,
        )
        if table is not None:
            self._moe_prefetch_table = table
            ok = comfy.model_prefetch.launch_prefetch_once_block(table, layer_idx) is True
        else:
            self._moe_prefetch_table = None
            if comfy.model_prefetch._is_target_device_capturing(dev):
                return False
            ok = comfy.model_prefetch.prefetch_once_modules(
                self.layers[layer_idx].spine_prefetch_modules(), dev, seq_len=seq_len, max_bytes=lookahead_bytes,
            )
        if ok:
            counters = getattr(self, "execution_counters", None)
            if counters is not None:
                if phase == "spine":
                    counters.moe_prefetch_spine_launches += 1
                else:
                    counters.moe_prefetch_tail_launches += 1
        return ok

    def _replay_fast_entry(self, entry):
        """Replay one fast-token entry with bounded Phase A (spine) -> barrier -> Phase B (slab) -> Phase C (next spine)."""
        if entry.get("post_graph") is not None:
            return self._replay_slab(entry)
        buf_out = entry.get("buf_out")
        if "layer_idx" not in entry or buf_out is None:
            return entry["graph"].replay()
        mode = resolve_moe_prefetch_mode()
        if mode in ("off", "ring"):
            return entry["graph"].replay()
        layer_indices = entry.get("layer_indices")
        idx = layer_indices[0] if layer_indices else entry["layer_idx"]
        next_idx = (layer_indices[-1] + 1) if layer_indices else (idx + 1)
        dev = buf_out.device
        seq_len = int(buf_out.shape[1]) if buf_out.ndim >= 2 else 1
        self._moe_prefetch_spine_once(idx, dev, seq_len, phase="spine")
        entry["graph"].replay()
        self._moe_prefetch_spine_once(next_idx, dev, seq_len, phase="tail")

    def _decode_layer_groups(
        self,
        *,
        fixed_kv: bool,
        batch_size: int,
        seq_len: int,
        has_padding_mask: bool,
        all_intermediate: Any,
        intermediate_output: Any,
        allow_ple_in_group: bool = False,
        verifying: bool = False,
    ) -> list[tuple[int, ...]]:
        """Partition decoder layers into single blocks (default) or contiguous graph groups."""
        group_size = min(8, max(1, int(self.graph_block_group_size)))
        can_group = (
            1 < group_size < len(self.layers)
            and not any(isinstance(layer.mlp, Qwen4SparseMoe) and layer.mlp.experts.capacity for layer in self.layers)
            and fixed_kv
            and batch_size == 1
            and (seq_len == 1 or verifying)
            and not has_padding_mask
            and self.enable_block_cuda_graphs
            and not comfy.model_management.args.disable_cuda_graphs
            and all_intermediate is None
            and intermediate_output is None
        )
        if not can_group:
            return [(i,) for i in range(len(self.layers))]
        groups: list[tuple[int, ...]] = []
        cur_grp: list[int] = []
        for i, layer in enumerate(self.layers):
            if layer.has_ple and not allow_ple_in_group:
                if cur_grp:
                    groups.append(tuple(cur_grp))
                    cur_grp = []
                groups.append((i,))
            else:
                cur_grp.append(i)
                if len(cur_grp) >= group_size:
                    groups.append(tuple(cur_grp))
                    cur_grp = []
        if cur_grp:
            groups.append(tuple(cur_grp))
        return groups

    def _build_block_group_graph_signature_with_pages(
        self,
        layer_indices: tuple[int, ...],
        res_hc: torch.Tensor,
        past_key_values: Any,
        freqs_cis: Any,
        has_padding_mask: bool,
        *,
        ple_state: Optional[PLEState] = None,
    ) -> tuple[Optional[tuple[Any, ...]], dict[str, Any]]:
        """Validate GPU/VBAR residency & graph safety for one decode block or contiguous block group."""
        freqs_tensors = (
            (freqs_cis,)
            if torch.is_tensor(freqs_cis)
            else (
                tuple(freqs_cis)
                if isinstance(freqs_cis, tuple) and len(freqs_cis) > 0 and all(torch.is_tensor(t) for t in freqs_cis)
                else None
            )
        )
        if (
            not self.enable_block_cuda_graphs
            or comfy.model_management.args.disable_cuda_graphs
            or not layer_indices
            or not res_hc.is_cuda
            or not 1 <= res_hc.shape[0] <= 16
            or not 1 <= res_hc.shape[1] <= 8
            or has_padding_mask
            or past_key_values is None
            or freqs_tensors is None
        ):
            return None, {}

        dev = res_hc.device
        kv_sigs: list[Any] = []
        storage_sig: list[Any] = []
        vbar_sig: list[Any] = []
        vbar_pages: dict[int, tuple[Any, set[int]]] = {}
        vbar_page_serials: dict[int, dict[int, int]] = {}
        vbar_modules: list[nn.Module] = []
        patch_modules: list[nn.Module] = []

        def _record_vbar_mod(mod: nn.Module) -> None:
            vbar, _, _ = mod._v
            p0, p1 = _vbar_page_range(mod._v)
            vid = id(vbar)
            if vid not in vbar_pages:
                vbar_pages[vid] = (vbar, set())
                vbar_page_serials[vid] = {}
            vbar_pages[vid][1].update(range(p0, p1))
            vs_arr = mod._v_signature
            for k in range(p1 - p0):
                vbar_page_serials[vid][p0 + k] = int(vs_arr[k])
            vbar_modules.append(mod)

        for layer_idx in layer_indices:
            layer = self.layers[layer_idx]
            past_kv = past_key_values[layer_idx]
            if layer.has_ple:
                if ple_state is None or ple_state.conv_state.device != dev:
                    return None, {}
                kv_sigs.append(("ple", ple_state.conv_state.data_ptr()))
            if past_kv is None or int(getattr(past_kv, "index", 0)) <= 0:
                return None, {}

            if layer.layer_type != "linear_attention":
                if past_kv.key is None or past_kv.value is None or past_kv.key.device != dev or past_kv.value.device != dev:
                    return None, {}
                if past_kv.index + res_hc.shape[1] > past_kv.capacity or past_kv.key.shape[0] != res_hc.shape[0]:
                    return None, {}
                if res_hc.shape[0] > 1 or layer.self_attn.indexer is not None or past_kv.k_sink is not None or past_kv.tail is not None:
                    if res_hc.dtype != torch.bfloat16:
                        return None, {}
                    cache_sig = layer.self_attn.graph_cache_signature(past_kv, dev)
                    if cache_sig is None:
                        return None, {}
                    kv_sigs.append(cache_sig)
                else:
                    kv_sigs.append(("dense", layer_idx, past_kv.key.data_ptr(), past_kv.value.data_ptr(),
                                    tuple(past_kv.key.shape), past_kv.key.dtype, past_kv.value.dtype))
            else:
                if (
                    past_kv.conv_state is None
                    or past_kv.recurrent_state is None
                    or past_kv.conv_state.device != dev
                    or past_kv.recurrent_state.device != dev
                ):
                    return None, {}
                kv_sigs.append((
                    "gdn",
                    layer_idx,
                    int(past_kv.conv_state.data_ptr()),
                    tuple(past_kv.conv_state.shape),
                    str(past_kv.conv_state.dtype),
                    int(past_kv.recurrent_state.data_ptr()),
                    tuple(past_kv.recurrent_state.shape),
                    str(past_kv.recurrent_state.dtype),
                ))

            # Verify MoE path is zero-sync CUDA Graph safe (Fast Path 1 grouped NVFP4 OR Fast Path 2 dense BMM).
            mlp = layer.mlp
            if isinstance(mlp, Qwen4SparseMoe) and not mlp.experts.capacity:
                if mlp.experts.tier_slots is not None or mlp.num_experts != 256 or mlp.top_k != 8:
                    return None, {}
                if comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", dev) is None:
                    return None, {}
                gu_proj = mlp.experts.gate_up_proj
                dn_proj = mlp.experts.down_proj
                gu_nvfp4 = getattr(gu_proj, "nvfp4_bank", None)
                dn_nvfp4 = getattr(dn_proj, "nvfp4_bank", None)
                if gu_nvfp4 is not None and dn_nvfp4 is not None:
                    if comfy.ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_dp4a_ws", dev) is None:
                        return None, {}
                else:
                    if (
                        not isinstance(gu_proj.weight, torch.Tensor)
                        or not isinstance(dn_proj.weight, torch.Tensor)
                        or isinstance(gu_proj.weight, comfy.ops.QuantizedTensor)
                        or isinstance(dn_proj.weight, comfy.ops.QuantizedTensor)
                        or gu_proj.weight.ndim != 3
                        or dn_proj.weight.ndim != 3
                        or gu_proj.bias is not None
                        or dn_proj.bias is not None
                    ):
                        return None, {}

            # The PLE table is gathered on the host before graph replay.
            host_modules = set(layer.ple.ple_embedding.modules()) if layer.has_ple else set()
            for sub in layer.modules():
                if sub in host_modules or getattr(sub, "_comfy_host_only", False):
                    continue
                if hasattr(sub, "weight_function"):
                    patch_modules.append(sub)
                if len(getattr(sub, "weight_function", ())) > 0 or len(getattr(sub, "bias_function", ())) > 0:
                    return None, {}
                if getattr(sub, "weight_lowvram_function", None) is not None or getattr(sub, "bias_lowvram_function", None) is not None:
                    return None, {}
                is_vbar_cast = hasattr(sub, "_v") and getattr(sub, "comfy_cast_weights", False)
                if is_vbar_cast:
                    if not _is_vbar_module_resident(sub, dev, require_pinned=True):
                        return None, {}
                    _, v_addr, _ = sub._v
                    _record_vbar_mod(sub)
                    v_w = _resolve_vbar_module_weight(sub)
                    raw_vw = v_w._qdata if isinstance(v_w, comfy.ops.QuantizedTensor) else v_w
                    vs = tuple(int(x) for x in sub._v_signature)
                    v_b = getattr(sub, "_v_bias", None) if getattr(sub, "bias", None) is not None else None
                    vbar_sig.append((
                        layer_idx,
                        int(v_addr),
                        vs,
                        int(raw_vw.data_ptr()),
                        tuple(raw_vw.shape),
                        str(raw_vw.dtype),
                        _tensor_version_safe(raw_vw),
                        int(v_b.data_ptr()) if v_b is not None else 0,
                    ))
                elif hasattr(sub, "_v"):
                    vs_raw = getattr(sub, "_v_signature", None)
                    if vs_raw is None:
                        return None, {}
                    vbar_sig.append((layer_idx, int(sub._v[1]), tuple(int(x) for x in vs_raw)))
                if not _packed_graph_safe(sub, dev, storage_sig):
                    return None, {}
                for pname, p in sub._parameters.items():
                    if p is None or (is_vbar_cast and pname in ("weight", "bias")):
                        continue
                    raw = p._qdata if isinstance(p, comfy.ops.QuantizedTensor) else p
                    if raw.is_meta or raw.device != dev:
                        return None, {}
                    storage_sig.append((int(raw.data_ptr()), tuple(raw.shape), str(raw.dtype), _tensor_version_safe(raw)))
                for b in sub._buffers.values():
                    if b is None:
                        continue
                    if b.is_meta or b.device != dev:
                        return None, {}
                    storage_sig.append((int(b.data_ptr()), tuple(b.shape), str(b.dtype), _tensor_version_safe(b)))

            # Also track KV WritableWeight VBAR pages so partial KV eviction invalidates affected block graphs.
            for state in ((past_kv, ple_state) if layer.has_ple else (past_kv,)):
                storage = getattr(state, "storage", None)
                if storage is None:
                    continue
                for ww in storage.values():
                    if hasattr(ww, "_v") and getattr(ww, "comfy_cast_weights", False):
                        if not _is_vbar_module_resident(ww, dev, require_pinned=True):
                            return None, {}
                        _record_vbar_mod(ww)
                        vbar_sig.append((layer_idx, int(ww._v[1]), tuple(int(x) for x in ww._v_signature)))

        for vb, pages in vbar_pages.values():
            if not _vbar_pages_have_flags(vb, pages, 3):
                return None, {}

        freqs_sig = tuple((tuple(t.shape), str(t.dtype)) for t in freqs_tensors)
        sig = (
            self._graph_generation,
            layer_indices,
            str(dev),
            tuple(res_hc.shape),
            str(res_hc.dtype),
            freqs_sig,
            tuple(kv_sigs),
            tuple(vbar_sig),
            tuple(storage_sig),
        )
        return sig, {
            "vbar_pages": vbar_pages,
            "vbar_page_serials": vbar_page_serials,
            "vbar_modules": tuple(vbar_modules),
            "patch_modules": tuple(patch_modules),
        }

    @staticmethod
    def _storage_current(entry):
        for bank, generation, capacity in entry.get("storage_generation", ()):
            if bank.storage_generation != generation or bank.capacity != capacity:
                return False
        return True

    def _current_block(self, group_key):
        entry = self._block_graphs.get(group_key)
        if entry is not None and not self._storage_current(entry):
            self._invalidate_block_graph(group_key)
            return None
        return entry

    def _replay_slab(self, entry, *, allow_prefetch: bool = True):
        if not self._storage_current(entry):
            self._invalidate_block_graph(entry["group_key"])
            return False
        layer_indices = entry.get("layer_indices")
        idx = layer_indices[0] if layer_indices else entry["layer_idx"]
        next_idx = (layer_indices[-1] + 1) if layer_indices else (idx + 1)
        buf_out = entry.get("buf_out")
        dev = buf_out.device if buf_out is not None else None
        seq_len = int(buf_out.shape[1]) if (buf_out is not None and buf_out.ndim >= 2) else 1
        # Phase A: Bounded pre-expert dense spine prefetch (layer 0 only in `tail`, all layers in `spine_tail`).
        if allow_prefetch and dev is not None:
            self._moe_prefetch_spine_once(idx, dev, seq_len, phase="spine")
        entry["graph"].replay()
        if dev is not None:
            comfy.model_prefetch.prefetch_ring_end(dev)
        # Phase B: Routed experts via CLOCK slab (strictly no prefetch across miss/eviction/H2D fills).
        layer = self.layers[idx]
        mlp = layer.mlp
        route, shared = entry["slab_inputs"]
        _, offsets, ids, _, _, _, cap_w4 = route
        hot = cap_w4 if mlp.experts.tier_slots is not None else 0
        slab = mlp.experts.slab
        routes, _ = slab.read_routes(ids, offsets, hot)
        try:
            if len(routes) > slab.capacity:
                # A wider verify window can require multiple passes through a small slab.
                x, inject = entry["deferred_moe"]
                hc = (layer.mlp_hyper_connection, entry["buf_out"], inject)
                mlp._slab_graph_output(x, route, shared, hc, resolved=False)
                # Phase C: Expert-tail finite prefetch AFTER multi-pass H2D fallback.
                if allow_prefetch and dev is not None:
                    self._moe_prefetch_spine_once(next_idx, dev, seq_len, phase="tail")
                return
            slab.remap(ids, routes, hot, mlp._exec_counters)
        except Exception:
            self._drop_page_graphs(lambda graph: graph.get("layer_idx") == idx)
            mlp.experts.release_slab_storage()
            raise
        # Phase C: Expert-tail finite prefetch of next block's VBAR-resident spine/QKVZ.
        # Launched AFTER slab.remap() H2D and BEFORE post_graph.replay() so side-stream
        # prefetch overlaps 100% with routed NVFP4 expert compute + combine.
        if allow_prefetch and dev is not None:
            self._moe_prefetch_spine_once(next_idx, dev, seq_len, phase="tail")
        entry["post_graph"].replay()

    def _replay_block(self, entry, past_key_values, gdn_commits, *, allow_prefetch: bool = True):
        if entry.get("post_graph") is not None:
            if self._replay_slab(entry, allow_prefetch=allow_prefetch) is False:
                return False
        elif not self._storage_current(entry):
            self._invalidate_block_graph(entry["group_key"])
            return False
        elif entry.get("deferred_moe"):
            layer_indices = entry.get("layer_indices")
            idx = layer_indices[0] if layer_indices else entry["layer_idx"]
            next_idx = (layer_indices[-1] + 1) if layer_indices else (idx + 1)
            buf_out = entry.get("buf_out")
            dev = buf_out.device if buf_out is not None else None
            seq_len = int(buf_out.shape[1]) if (buf_out is not None and buf_out.ndim >= 2) else 1
            if allow_prefetch and dev is not None:
                self._moe_prefetch_spine_once(idx, dev, seq_len, phase="spine")
            entry["graph"].replay()
            if dev is not None:
                comfy.model_prefetch.prefetch_ring_end(dev)
            layer = self.layers[idx]
            mlp_in, inject = entry["deferred_moe"]
            residual = entry["buf_out"]
            output = layer.mlp(mlp_in, hc=(layer.mlp_hyper_connection, residual, inject))
            if output is not residual:
                residual.copy_(output)
            if allow_prefetch and dev is not None:
                self._moe_prefetch_spine_once(next_idx, dev, seq_len, phase="tail")
        else:
            layer_indices = entry.get("layer_indices")
            idx = layer_indices[0] if layer_indices else entry.get("layer_idx")
            next_idx = (layer_indices[-1] + 1) if layer_indices else ((idx + 1) if idx is not None else None)
            buf_out = entry.get("buf_out")
            dev = buf_out.device if (idx is not None and buf_out is not None) else None
            seq_len = int(buf_out.shape[1]) if (buf_out is not None and buf_out.ndim >= 2) else 1
            if allow_prefetch and dev is not None:
                self._moe_prefetch_spine_once(idx, dev, seq_len, phase="spine")
            entry["graph"].replay()
            if allow_prefetch and dev is not None and next_idx is not None:
                self._moe_prefetch_spine_once(next_idx, dev, seq_len, phase="tail")
        for idx, commit, inputs in entry["updates"]:
            gdn_commits.append((past_key_values[idx], commit, inputs))
        return True

    def _run_block_group_with_cuda_graph(
        self, group_key, layer_indices, res_hc, past_key_values, sig, vbar_meta, counters,
        *, g_idx, shared_key, shared, ple_state, gdn_commits,
    ):
        """Capture a block with shared input addresses and deferred speculative state updates."""
        dev = res_hc.device
        in_slot = g_idx & 1
        buf_in = shared["static_hc"][in_slot]
        buf_out = shared["static_hc"][1 - in_slot]
        banks = [self.layers[idx].mlp.experts for idx in layer_indices if isinstance(self.layers[idx].mlp, Qwen4SparseMoe)]
        routing_refs = tuple(bank.get_tier_slot(dev) for bank in banks)
        for bank in banks:
            if bank.capacity:
                bank.get_slab(dev)
        storage_generation = tuple((bank, bank.storage_generation, bank.capacity) for bank in banks)
        full_sig = (sig, in_slot, shared_key, storage_generation)
        entry = self._block_graphs.get(group_key)
        if entry is not None and entry["sig"] != full_sig:
            self._invalidate_block_graph(group_key)
            entry = None
        if self._block_graph_warmed.get(group_key) != full_sig:
            self._block_graph_warmed[group_key] = full_sig
            return None
        if res_hc.data_ptr() != buf_in.data_ptr():
            buf_in.copy_(res_hc)
        if entry is not None:
            if self._replay_block(entry, past_key_values, gdn_commits) is False:
                return None
            if counters is not None:
                counters.graph_block_replays += 1
            return buf_out

        # Slab blocks split capture at the host lookup between routing and projection.
        mlp = self.layers[layer_indices[0]].mlp
        deferred_moe = [] if isinstance(mlp, Qwen4SparseMoe) and mlp.experts.capacity else None
        layer_inputs = {}
        for idx in layer_indices:
            layer = self.layers[idx]
            kv = past_key_values[idx]
            inputs = {}
            if layer.layer_type != "linear_attention":
                if layer.self_attn.indexer is not None or kv.k_sink is not None or kv.tail is not None or res_hc.shape[0] > 1:
                    if not shared["decode"]:
                        return None
                    inputs.update(shared["decode"])
                else:
                    cap = kv.capacity
                    if cap not in shared["arange"]:
                        shared["arange"][cap] = torch.arange(cap, device=dev).view(1, 1, 1, cap)
                    inputs.update(graph_kv_pos=shared["positions"], graph_kv_arange=shared["arange"][cap])
            if layer.has_ple:
                inputs.update(ple_state=ple_state, pregathered_ple_emb=shared["ple"],
                              spec_ple_padded_out=shared["padded"])
            layer_inputs[idx] = inputs

        can_share_pool = gdn_commits is None or all(
            idx in shared["commit_buffers"]
            for idx in layer_indices
            if self.layers[idx].layer_type == "linear_attention"
        )
        pool_is_new = (not can_share_pool) or (str(dev) not in self._graph_pools)
        has_headroom, evicted = _ensure_aimdo_capture_headroom(dev, (384 << 20) if pool_is_new else (256 << 20))
        if not has_headroom or (
            evicted
            and any(
                not _vbar_pages_have_flags(vb, pages, 3)
                for vb, pages in (vbar_meta.get("vbar_pages") or {}).values()
            )
        ):
            if counters is not None:
                counters.graph_block_eager_fallbacks += 1
            return None

        # Ensure ring state is initialized BEFORE capture so consumer_state_ptr(dev) != 0 is baked into NVRTC launches.
        if resolve_moe_prefetch_mode() == "ring":
            comfy.model_prefetch._prefetch_ring_is_available(dev)
        # Atomically retire live issuers and block concurrent launches across CUDA graph capture.
        cap_stream = self._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
        # Copy verify commit payloads into static buffers outside the graph pool
        # so all verify blocks share one scratch pool instead of one PrivatePool per block.
        pool = self._get_graph_pool(dev) if can_share_pool else None
        graph = torch.cuda.CUDAGraph()
        post_graph = slab_inputs = None
        updates = []
        try:
            with comfy.model_prefetch.graph_capture_scope(dev):
                cap_stream.wait_stream(cur_stream)
                with torch.cuda.graph(graph, pool=pool, stream=cap_stream, capture_error_mode="thread_local"):
                    cur_hc = buf_in
                    for idx in layer_indices:
                        commits = [] if gdn_commits is not None else None
                        cur_hc, _ = self.layers[idx](
                            cur_hc, freqs_cis=shared["static_freqs"], past_key_value=past_key_values[idx],
                            attention_input_out=shared["taps"].get(idx - 1), gdn_commits=commits,
                            deferred_moe=deferred_moe, **layer_inputs[idx],
                        )
                        if commits:
                            for _, commit, inputs in commits:
                                if can_share_pool:
                                    dst = shared["commit_buffers"][idx]
                                    _copy_commit_buffers(dst, inputs)
                                    updates.append((idx, commit, dst))
                                else:
                                    updates.append((idx, commit, inputs))
                            del inputs
                        commits = None
                    buf_out.copy_(cur_hc)
                    cur_hc = None
                    if deferred_moe:
                        slab_inputs = mlp._slab_graph_inputs(deferred_moe[0])
                if slab_inputs is not None:
                    post_graph = torch.cuda.CUDAGraph()
                    x, inject = deferred_moe
                    hc = (self.layers[layer_indices[0]].mlp_hyper_connection, buf_out, inject)
                    with torch.cuda.graph(post_graph, pool=pool, stream=cap_stream, capture_error_mode="thread_local"):
                        mlp._slab_graph_output(x, *slab_inputs, hc, resolved=True)
        except RuntimeError:
            _reset_cuda_graph_entry({"post_graph": post_graph, "graph": graph})
            self._block_graph_warmed.pop(group_key, None)
            self._finish_graph_eviction()
            if counters is not None:
                counters.graph_block_eager_fallbacks += 1
            return None
        cur_stream.wait_stream(cap_stream)
        kv_fast = self._group_kv_fast_key(layer_indices, past_key_values, ple_state)
        entry = {
            **vbar_meta, "sig": full_sig, "graph": graph, "updates": updates,
            "post_graph": post_graph, "slab_inputs": slab_inputs,
            "group_key": group_key, "routing_refs": routing_refs, "storage_generation": storage_generation,
            "deferred_moe": deferred_moe, "layer_idx": layer_indices[0], "layer_indices": tuple(layer_indices),
            "graph_gen": self._graph_generation, "shared_key": shared_key,
            "in_slot": in_slot, "buf_in": buf_in, "buf_out": buf_out,
            "kv_ptrs": kv_fast[0] if kv_fast is not None else None,
            "kv_limit": kv_fast[1] if kv_fast is not None else 0,
        }
        self._block_graphs[group_key] = entry
        self._clear_fast_token_plan()
        # Skip building/launching MoE prefetch_once during capture-turn replay; build StagedPrefetchOnceTable
        # ONCE on the first steady-state replay step so multi-block capture never rebuilds per block.
        if self._replay_block(entry, past_key_values, gdn_commits, allow_prefetch=False) is False:
            self._invalidate_block_graph(group_key)
            if counters is not None:
                counters.graph_block_eager_fallbacks += 1
            return None
        if counters is not None:
            counters.graph_block_captures += 1
        return buf_out

    def _build_tail_graph_signature_with_pages(
        self,
        res_hc: torch.Tensor,
        *,
        greedy_only: bool,
        tail_roots,
    ) -> tuple[Optional[tuple[Any, ...]], dict[str, Any]]:
        """Validate GPU/VBAR residency & graph safety for the monolithic decode tail (HC pre_mix + LM head + argmax)."""
        if (
            not self.enable_block_cuda_graphs
            or comfy.model_management.args.disable_cuda_graphs
            or not res_hc.is_cuda
            or res_hc.shape[0] != 1
            or not 1 <= res_hc.shape[1] <= 8
        ):
            return None, {}

        dev = res_hc.device
        vbar_sig: list[Any] = []
        storage_sig: list[Any] = []
        vbar_pages: dict[int, tuple[Any, set[int]]] = {}
        vbar_page_serials: dict[int, dict[int, int]] = {}
        vbar_modules: list[nn.Module] = []
        patch_modules: list[nn.Module] = []

        def _record_vbar_mod(mod: nn.Module) -> None:
            vbar, _, _ = mod._v
            p0, p1 = _vbar_page_range(mod._v)
            vid = id(vbar)
            if vid not in vbar_pages:
                vbar_pages[vid] = (vbar, set())
                vbar_page_serials[vid] = {}
            vbar_pages[vid][1].update(range(p0, p1))
            vs_arr = mod._v_signature
            for k in range(p1 - p0):
                vbar_page_serials[vid][p0 + k] = int(vs_arr[k])
            vbar_modules.append(mod)

        for root in tail_roots:
            for sub in root.modules():
                if hasattr(sub, "weight_function"):
                    patch_modules.append(sub)
                if len(getattr(sub, "weight_function", ())) > 0 or len(getattr(sub, "bias_function", ())) > 0:
                    return None, {}
                if (
                    getattr(sub, "weight_lowvram_function", None) is not None
                    or getattr(sub, "bias_lowvram_function", None) is not None
                ):
                    return None, {}
                is_vbar_cast = hasattr(sub, "_v") and getattr(sub, "comfy_cast_weights", False)
                if is_vbar_cast:
                    if not _is_vbar_module_resident(sub, dev, require_pinned=True):
                        return None, {}
                    _, v_addr, _ = sub._v
                    _record_vbar_mod(sub)
                    v_w = _resolve_vbar_module_weight(sub)
                    raw_vw = v_w._qdata if isinstance(v_w, comfy.ops.QuantizedTensor) else v_w
                    vs = tuple(int(x) for x in sub._v_signature)
                    v_b = getattr(sub, "_v_bias", None) if getattr(sub, "bias", None) is not None else None
                    vbar_sig.append((
                        int(v_addr),
                        vs,
                        int(raw_vw.data_ptr()),
                        tuple(raw_vw.shape),
                        str(raw_vw.dtype),
                        _tensor_version_safe(raw_vw),
                        int(v_b.data_ptr()) if v_b is not None else 0,
                    ))
                elif hasattr(sub, "_v"):
                    vs_raw = getattr(sub, "_v_signature", None)
                    if vs_raw is None:
                        return None, {}
                    _record_vbar_mod(sub)
                    vbar_sig.append((int(sub._v[1]), tuple(int(x) for x in vs_raw)))
                if not _packed_graph_safe(sub, dev, storage_sig):
                    return None, {}
                for pname, p in sub._parameters.items():
                    if p is None or (is_vbar_cast and pname in ("weight", "bias")):
                        continue
                    raw = p._qdata if isinstance(p, comfy.ops.QuantizedTensor) else p
                    if raw.is_meta or raw.device != dev:
                        return None, {}
                    storage_sig.append((int(raw.data_ptr()), tuple(raw.shape), str(raw.dtype), _tensor_version_safe(raw)))
                for b in sub._buffers.values():
                    if b is None:
                        continue
                    if b.is_meta or b.device != dev:
                        return None, {}
                    storage_sig.append((int(b.data_ptr()), tuple(b.shape), str(b.dtype), _tensor_version_safe(b)))

        for vb, pages in vbar_pages.values():
            if not _vbar_pages_have_flags(vb, pages, 3):
                return None, {}

        sig = (
            self._graph_generation,
            "tail",
            str(dev),
            tuple(res_hc.shape),
            str(res_hc.dtype),
            bool(greedy_only),
            tuple(vbar_sig),
            tuple(storage_sig),
        )
        return sig, {
            "vbar_pages": vbar_pages,
            "vbar_page_serials": vbar_page_serials,
            "vbar_modules": tuple(vbar_modules),
            "patch_modules": tuple(patch_modules),
        }

    def _project_tail(self, res_hc, greedy_only):
        out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
        if self._screened_head is not None:
            return out.new_empty((out.shape[1], 0)), self._select_tokens(out[0])
        if hasattr(self, "lm_head"):
            logits = self.lm_head(out)[0]
        elif not getattr(self.embed_tokens, "comfy_cast_weights", False):
            logits = F.linear(out[0], self.embed_tokens.weight.to(out))
        else:
            with comfy.ops.CastBiasWeightContext(self.embed_tokens, out[0], offloadable=True) as (weight, _):
                logits = F.linear(out[0], weight)
        return logits, logits.argmax(-1, keepdim=True) if greedy_only else None

    def _run_tail_step(
        self,
        res_hc: torch.Tensor,
        *,
        greedy_only: bool,
        counters: Optional[Any],
        tail_slot: Optional[int] = None,
        shared_key: Optional[tuple[Any, ...]] = None,
        shared: Optional[dict[str, Any]] = None,
        draft_tail=None,
    ) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Run the monolithic decode tail (HC pre_mix + LM head + optional argmax) via CUDA Graph when resident."""
        if (
            not self.enable_block_cuda_graphs
            or comfy.model_management.args.disable_cuda_graphs
            or not res_hc.is_cuda
            or res_hc.shape[0] != 1
            or not 1 <= res_hc.shape[1] <= 8
        ):
            return None

        dev = res_hc.device
        head = self.lm_head if hasattr(self, "lm_head") else self.embed_tokens
        tail_roots = (self.hyper_connection_mixer, head)
        if draft_tail is not None:
            tail_roots += (self.embed_tokens, draft_tail.draft)
        tail_queue = comfy.model_prefetch.make_prefetch_queue(
            [tail_roots],
            dev,
            {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars},
        )
        result: list[Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]] = [None]
        shared_tail_in = shared["static_hc"][tail_slot] if (shared is not None and tail_slot is not None) else None

        def tail_core() -> None:
            sig, vbar_meta = self._build_tail_graph_signature_with_pages(
                res_hc, greedy_only=greedy_only, tail_roots=tail_roots,
            )
            if sig is None:
                if self._tail_graph is not None:
                    tail_vp = self._tail_graph.get("vbar_pages") or {}
                    if tail_vp and any(not _vbar_pages_have_flags(vb, pages, 1) for vb, pages in tail_vp.values()):
                        _reset_cuda_graph_entry(self._tail_graph)
                        self._tail_graph = None
                        self._tail_graph_warmed = None
                        self._clear_fast_token_plan()
                        self._finish_graph_eviction()
                return

            full_sig = (
                sig, draft_tail, shared_key,
                tail_slot,
                int(shared_tail_in.data_ptr()) if shared_tail_in is not None else None,
            )
            entry = self._tail_graph
            if entry is not None and entry["sig"] == full_sig:
                if res_hc.data_ptr() != entry["static_in"].data_ptr():
                    entry["static_in"].copy_(res_hc)
                entry["graph"].replay()
                if counters is not None:
                    if hasattr(counters, "tail_graph_replays"):
                        counters.tail_graph_replays += 1
                    if self._screened_head is None and hasattr(self, "lm_head"):
                        counters.dense_lm_head_calls += 1
                result[0] = (entry["static_logits"], entry["static_next_tok"])
                return

            if entry is not None:
                _reset_cuda_graph_entry(entry)
                self._tail_graph = None
                self._clear_fast_token_plan()
                self._finish_graph_eviction()

            if self._tail_graph_warmed != full_sig:
                self._tail_graph_warmed = full_sig
                return

            need_bytes = 384 << 20
            has_headroom, evicted = _ensure_aimdo_capture_headroom(dev, need_bytes)
            if not has_headroom or (
                evicted
                and any(
                    not _vbar_pages_have_flags(vb, pages, 3)
                    for vb, pages in (vbar_meta.get("vbar_pages") or {}).values()
                )
            ):
                return

            cap_stream = self._get_graph_capture_stream(dev)
            with torch.inference_mode(False), torch.no_grad():
                if shared_tail_in is not None:
                    static_in = shared_tail_in
                    if res_hc.data_ptr() != static_in.data_ptr():
                        static_in.copy_(res_hc)
                else:
                    static_in = res_hc.detach().clone()

            if resolve_moe_prefetch_mode() == "ring":
                comfy.model_prefetch._prefetch_ring_is_available(dev)
            cur_stream = torch.cuda.current_stream(dev)
            # Keep DFlash2 tail captures in their own graph pool so resetting a
            # request-scoped draft_tail releases its private pool immediately
            # without growing the shared block-graph pool across cycles.
            graph_pool = None if draft_tail is not None else self._get_graph_pool(dev)
            graph = torch.cuda.CUDAGraph()
            try:
                with comfy.model_prefetch.graph_capture_scope(dev):
                    torch.cuda.synchronize(dev)
                    cap_stream.wait_stream(cur_stream)
                    graph_ctx = (
                        torch.cuda.graph(graph, stream=cap_stream, capture_error_mode="thread_local")
                        if graph_pool is None
                        else torch.cuda.graph(
                            graph,
                            pool=graph_pool,
                            stream=cap_stream,
                            capture_error_mode="thread_local",
                        )
                    )
                    with graph_ctx:
                        static_logits, static_next_tok = self._project_tail(static_in, greedy_only)
                        if draft_tail is not None:
                            draft_tail(shared["ids"], static_next_tok.flatten(), shared["taps"], shared["positions"][:1])
            except RuntimeError:
                _reset_cuda_graph_entry(graph)
                self._finish_graph_eviction()
                self._tail_graph_warmed = None
                return

            cur_stream.wait_stream(cap_stream)
            graph.replay()
            raw_vp = vbar_meta.get("vbar_pages") or {}
            raw_vs = vbar_meta.get("vbar_page_serials") or {}
            self._tail_graph = {
                "sig": full_sig,
                "graph": graph,
                "graph_gen": self._graph_generation,
                "shared_key": shared_key,
                "tail_slot": tail_slot,
                "draft_tail": draft_tail,
                "greedy_only": bool(greedy_only),
                "static_in": static_in,
                "static_logits": static_logits,
                "static_next_tok": static_next_tok,
                "vbar_pages": {vid: (vb, set(pages)) for vid, (vb, pages) in raw_vp.items()},
                "vbar_page_serials": {vid: dict(ps) for vid, ps in raw_vs.items()},
                "vbar_modules": vbar_meta.get("vbar_modules", ()),
                "patch_modules": vbar_meta.get("patch_modules", ()),
            }
            self._clear_fast_token_plan()
            if counters is not None:
                if hasattr(counters, "tail_graph_captures"):
                    counters.tail_graph_captures += 1
                if self._screened_head is None and hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            result[0] = (static_logits, static_next_tok)

        comfy.model_prefetch.prefetch_queue_pop(
            tail_queue, dev, head, res_hc.dtype, core=tail_core, enable_graph=False, malloc_scope="tail"
        )
        comfy.model_prefetch.prefetch_queue_pop(tail_queue, dev, None, malloc_scope="tail")
        return result[0]

    def get_dynamic_vram__units(self):
        return list(self.layers), []

    def get_past_len(self, past_key_values):
        return past_key_values[0].index

    def compute_freqs_cis(self, position_ids, device):
        rotary_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
        return precompute_freqs_cis(
            rotary_dim,
            position_ids,
            self.config.rope_theta,
            rope_dims=self.config.mrope_section,
            interleaved_mrope=True,
            device=device,
        )

    @_serialized
    def forward(
        self,
        x,
        attention_mask=None,
        embeds=None,
        num_tokens=None,
        intermediate_output=None,
        final_layer_norm_intermediate=True,
        dtype=None,
        position_ids=None,
        embeds_info=None,
        past_key_values=None,
        input_ids=None,
        ple_state: Optional[PLEState] = None,
        return_hc_hidden: bool = False,
        seq_lens: Optional[torch.Tensor] = None,

        tap_outs=None,
        **kwargs,
    ):
        if embeds is not None:
            h_emb = embeds
        else:
            if input_ids is None and torch.is_tensor(x):
                input_ids = x
            h_emb = self.embed_tokens(x, out_dtype=dtype)

        batch_size, seq_len, hidden = h_emb.shape
        ple_emb = kwargs.get("pregathered_ple_emb")
        host_token_ids = kwargs.get("host_token_ids")
        ple_mod = None
        if ple_emb is None and host_token_ids is not None and self.config.ple_layer_idx >= 0 and h_emb.is_cuda:
            ple_mod = self.layers[self.config.ple_layer_idx].ple
            ple_mod.prefetch_tokens(host_token_ids, ple_state, out_dtype=h_emb.dtype, pin=True)
        past_len = self.get_past_len(past_key_values) if (past_key_values is not None and len(past_key_values) > 0) else 0
        fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)

        independent = seq_lens is not None
        decode = {}
        if independent:
            if (not fixed_kv or seq_len != 1 or attention_mask is not None or not 1 <= batch_size <= 16
                    or seq_lens.shape != (batch_size,) or seq_lens.device != h_emb.device
                    or seq_lens.dtype not in (torch.int32, torch.int64)):
                raise ValueError("Expected one device length per unpadded decode slot with a fixed cache")
            # All attention layers share the length tensor. Preserve the per-slot
            # lengths through prepare(), which normally broadcasts one host index.
            for cache in past_key_values:
                if isinstance(cache, QSAKVCache):
                    cache.tracker["step"] = None
                    cache.seqlen.copy_(seq_lens)
                    break
            slot_positions = kwargs.get("slot_positions")
            if slot_positions is None:
                slot_positions = seq_lens - 1
            if position_ids is None:
                position_ids = slot_positions[:, None]
            freqs_cis = precompute_freqs_cis(
                int(self.config.head_dim * self.config.partial_rotary_factor), position_ids,
                self.config.rope_theta, device=h_emb.device,
            )
            rope_pos = position_ids.expand(batch_size, 3)
        else:
            if position_ids is None:
                position_ids = torch.arange(past_len, past_len + seq_len, device=h_emb.device).unsqueeze(0)
            freqs_cis = self.compute_freqs_cis(position_ids, h_emb.device)
            if (fixed_kv and seq_len == 1 and attention_mask is None and 1 <= batch_size <= 16
                    and past_len > 0 and h_emb.dtype == torch.bfloat16 and h_emb.device.type in ("cuda", "cpu")):
                seq_lens = torch.full((batch_size,), past_len + 1, device=h_emb.device, dtype=torch.int32)
                rope_pos = position_ids.reshape(1, -1).expand(batch_size, 3)

        if (fixed_kv and kwargs.get("gdn_commits") is not None and batch_size == 1
                and h_emb.dtype == torch.bfloat16 and attention_mask is None):
            # Match single-token normalization, rotary rounding and indexer updates during verification.
            seq_lens = torch.arange(past_len + 1, past_len + seq_len + 1, device=h_emb.device, dtype=torch.int32)
            rope_pos = position_ids.reshape(-1, 1).expand(seq_len, 3)
        if seq_lens is not None:
            cos, sin, _ = freqs_cis
            half = sin.shape[-1]
            cs = torch.stack((cos[..., :half], sin), -2).reshape(-1, 2, half)
            decode = dict(graph_kv_pos=slot_positions if independent else seq_lens - 1, graph_kv_seqlen=seq_lens,
                          graph_rope_pos=rope_pos.contiguous(), graph_rope_cs=cs.expand(batch_size * seq_len, -1, -1).contiguous())

        has_padding_mask = attention_mask is not None
        mask = None
        if attention_mask is not None:
            mask = 1.0 - attention_mask.to(h_emb.dtype).reshape(
                (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
            ).expand(attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1])
            mask = mask.masked_fill(mask.to(torch.bool), torch.finfo(h_emb.dtype).min / 4)

        if seq_len > 1:
            total_len = past_len + seq_len
            q_pos = torch.arange(past_len, total_len, device=h_emb.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=h_emb.device).unsqueeze(0)
            causal_mask = torch.zeros((seq_len, total_len), dtype=h_emb.dtype, device=h_emb.device)
            causal_mask.masked_fill_(k_pos > q_pos, torch.finfo(h_emb.dtype).min / 4)
            mask = mask + causal_mask if mask is not None else causal_mask

        optimized_attention = optimized_attention_for_device(h_emb.device, mask=mask is not None, small_input=True)

        # Initialize multi-stream HC residual: replicate [B, S, d] -> [B, S, C, d]
        res_hc = h_emb.unsqueeze(2).expand(batch_size, seq_len, self.config.hc_count, hidden).contiguous()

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

        gdn_commits = kwargs.get("gdn_commits")
        verifying = gdn_commits is not None
        ple_padded = kwargs.get("spec_ple_padded_out")
        self._last_decode_tail_ctx = None
        layer_groups = self._decode_layer_groups(
            fixed_kv=fixed_kv,
            batch_size=batch_size,
            seq_len=seq_len,
            has_padding_mask=has_padding_mask,
            all_intermediate=all_intermediate,
            intermediate_output=intermediate_output,
            allow_ple_in_group=ple_state is not None and (ple_emb is not None or ple_mod is not None),
            verifying=verifying,
        )

        graph_step = (
            fixed_kv and past_len > 0 and not has_padding_mask and res_hc.is_cuda
            and self.enable_block_cuda_graphs and not comfy.model_management.args.disable_cuda_graphs
            and all_intermediate is None and intermediate_output is None
            and ((seq_len == 1 and 1 <= batch_size <= 16) or (verifying and batch_size == 1 and 2 <= seq_len <= 8))
            and (not tap_outs or verifying)
            and (batch_size == 1 or bool(decode))
        )
        if graph_step and self.config.ple_layer_idx >= 0:
            if ple_state is None or (ple_emb is None and input_ids is None and host_token_ids is None):
                graph_step = False
            elif ple_emb is None:
                ple_mod = self.layers[self.config.ple_layer_idx].ple
        if ple_mod is not None:
            ple_emb = ple_mod.prepare_host_embedding(
                input_ids, ple_state, host_token_ids=host_token_ids, target_device=h_emb.device,
                out_dtype=h_emb.dtype, update_history=not verifying,
            )
        next_key_values = list(past_key_values) if past_key_values is not None else []
        streaming_vbars = (
            hasattr(self.embed_tokens, "_v")
            and comfy.ops.vbar_above_watermark(self.embed_tokens)
        )
        counters = getattr(self, "execution_counters", None)
        if counters is not None:
            counters.forward_calls += 1
            counters.tokens_processed += int(batch_size * seq_len)
            if streaming_vbars and fixed_kv and past_len > 0:
                counters.streaming_vbars_suppressed += 1
                if counters.streaming_vbars_suppressed == 1:
                    logging.info("Qwen4 decode: streaming_vbars active (above VBAR watermark); block graphs/prefetch may fall back to eager")

        fast_done = False
        shared = None
        if graph_step:
            shared_key, shared = self._get_decode_graph_buffers(
                res_hc, freqs_cis, decode, ple_emb, ple_padded, tap_outs or {}, verifying,
            )
            self._last_decode_tail_ctx = (len(layer_groups) & 1, shared_key, shared)
            ple_padded = shared["padded"]
            if tap_outs:
                shared["ids"].copy_(input_ids)
                tap_outs.update(shared["taps"])
            if decode and batch_size == 1:
                shared["positions"].copy_(decode["graph_kv_pos"])
            elif not independent:
                torch.arange(past_len, past_len + seq_len, out=shared["positions"])
            self._select_tail_width(seq_len)
            vbar_snap = self._snapshot_vbar_residency()

            # Token-scoped fast path: when all block groups (and optional tail) are captured & resident,
            # pin each contiguous VBAR span once, verify page serials, and replay without per-block prefetch overhead.
            fast_entries: list[dict[str, Any]] = []
            if len(self._block_graphs) >= len(layer_groups):
                for g_idx, grp in enumerate(layer_groups):
                    group_key = ("verify", seq_len, grp) if verifying else grp[0] if len(grp) == 1 else grp
                    entry = self._current_block(group_key)
                    if (
                        entry is None
                        or (entry.get("deferred_moe") and entry.get("post_graph") is None)
                        or entry.get("graph_gen") != self._graph_generation
                        or entry.get("shared_key") != shared_key
                        or entry.get("in_slot") != (g_idx & 1)
                        or past_len + seq_len > entry.get("kv_limit", 0)
                        or not self._entry_pages_resident(entry, vbar_snap, 1)
                        or self._entry_has_patches(entry)
                    ):
                        fast_entries = []
                        break
                    kv_fast = self._group_kv_fast_key(grp, past_key_values, ple_state=ple_state)
                    if kv_fast is None or kv_fast[0] != entry.get("kv_ptrs"):
                        fast_entries = []
                        break
                    fast_entries.append(entry)

            if len(fast_entries) == len(layer_groups) and fast_entries:
                run_fast_tail = bool(kwargs.get("run_fast_tail", False))
                tail_entry = self._tail_graph
                tail_ok = (
                    run_fast_tail
                    and tail_entry is not None
                    and tail_entry.get("draft_tail") is kwargs.get("draft_tail")
                    and tail_entry.get("graph_gen") == self._graph_generation
                    and tail_entry.get("shared_key") == shared_key
                    and tail_entry.get("tail_slot") == (len(layer_groups) & 1)
                    and tail_entry.get("greedy_only") == bool(kwargs.get("tail_greedy_only", False))
                    and self._entry_pages_resident(tail_entry, vbar_snap, 1)
                    and not self._entry_has_patches(tail_entry)
                )
                fast_done, stale = self._execute_fast_token_plan(
                    fast_entries,
                    tail_entry if tail_ok else None,
                    res_hc,
                    shared,
                    past_key_values,
                    next_key_values,
                    gdn_commits,
                    ple_state,
                    seq_len=seq_len,
                    verifying=verifying,
                    counters=counters,
                )

                if fast_done:
                    if tail_ok and tail_entry is not None:
                        return "fast_tail", (tail_entry["static_logits"], tail_entry["static_next_tok"]), next_key_values
                    res_hc = shared["static_hc"][len(layer_groups) & 1]
                    if kwargs.get("skip_final_pre_mix", False):
                        return None, res_hc, next_key_values
                else:
                    vid, pages = stale

                    def affected(entry):
                        captured = entry.get("vbar_pages", {}).get(vid)
                        return captured is not None and not captured[1].isdisjoint(pages)

                    self._drop_page_graphs(affected)
                    vbar_snap = self._snapshot_vbar_residency()

        if not fast_done:
            prefetch_modules = []
            for grp in layer_groups:
                mods: list[Any] = [self.layers[idx] for idx in grp]
                if fixed_kv:
                    for idx in grp:
                        if past_key_values[idx].storage is not None:
                            mods.append(past_key_values[idx].storage)
                        if self.layers[idx].has_ple and ple_state is not None and ple_state.storage is not None:
                            mods.append(ple_state.storage)
                prefetch_modules.append(tuple(mods) if len(mods) > 1 else mods[0])
            prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
                prefetch_modules,
                res_hc.device,
                {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars and fixed_kv},
            )

            for g_idx, grp in enumerate(layer_groups):
                group_key = ("verify", seq_len, grp) if verifying else grp[0] if len(grp) == 1 else grp
                if counters is not None:
                    for idx in grp:
                        counters.layers_executed += 1
                        if self.config.layer_types[idx] == "linear_attention":
                            counters.gdn_layers_executed += 1
                        else:
                            counters.qsa_layers_executed += 1
                if len(grp) == 1 and all_intermediate is not None and (only_layers is None or grp[0] in only_layers):
                    collapsed, _ = self.hyper_connection_mixer.pre_mix(res_hc)
                    all_intermediate.append(collapsed.unsqueeze(1).clone())

                if fixed_kv and not independent:
                    for idx in grp:
                        past_key_values[idx].prepare(seq_len)

                def core():
                    nonlocal res_hc
                    with contextlib.ExitStack() as kv_stack:
                        if fixed_kv:
                            for idx in grp:
                                kv_stack.enter_context(past_key_values[idx].cast(res_hc.device))
                                if self.layers[idx].has_ple and ple_state is not None:
                                    kv_stack.enter_context(ple_state.cast(res_hc.device))

                        graph_out = None
                        if graph_step:
                            entry = self._current_block(group_key)
                            if (
                                entry is not None
                                and entry.get("graph_gen") == self._graph_generation
                                and entry.get("shared_key") == shared_key
                                and entry.get("in_slot") == (g_idx & 1)
                                and past_len + seq_len <= entry.get("kv_limit", 0)
                                and self._entry_pages_resident(entry, vbar_snap, 1)
                                and not self._entry_has_patches(entry)
                            ):
                                kv_fast = self._group_kv_fast_key(grp, past_key_values, ple_state=ple_state)
                                if kv_fast is not None and kv_fast[0] == entry.get("kv_ptrs"):
                                    mods_ok = True
                                    page_serials = entry.get("vbar_page_serials") or {}
                                    for m in entry.get("vbar_modules", ()):
                                        pref = getattr(m, "_prefetch", None)
                                        vs = getattr(m, "_v_signature", None)
                                        if (
                                            pref is None
                                            or not pref.get("resident")
                                            or pref.get("signature") is None
                                            or vs is None
                                        ):
                                            mods_ok = False
                                            break
                                        if comfy_aimdo_vbar is not None and not comfy_aimdo_vbar.vbar_signature_compare(
                                            pref["signature"], vs
                                        ):
                                            mods_ok = False
                                            break
                                        vb_m = m._v[0]
                                        p0_m, p1_m = _vbar_page_range(m._v)
                                        exp_map = page_serials.get(id(vb_m))
                                        if exp_map is None or any(
                                            int(vs[k]) != exp_map.get(p0_m + k) for k in range(p1_m - p0_m)
                                        ):
                                            mods_ok = False
                                            break
                                    if mods_ok:
                                        buf_in = entry["buf_in"]
                                        if res_hc.data_ptr() != buf_in.data_ptr():
                                            buf_in.copy_(res_hc)
                                        if self._replay_block(entry, past_key_values, gdn_commits) is not False:
                                            if counters is not None and hasattr(counters, "graph_block_replays"):
                                                counters.graph_block_replays += 1
                                            graph_out = entry["buf_out"]

                            if graph_out is None:
                                gsig, vbar_meta = self._build_block_group_graph_signature_with_pages(
                                    grp,
                                    res_hc,
                                    past_key_values,
                                    freqs_cis,
                                    has_padding_mask,
                                    ple_state=ple_state,
                                )
                                if gsig is not None:
                                    graph_out = self._run_block_group_with_cuda_graph(
                                        group_key,
                                        grp,
                                        res_hc,
                                        past_key_values,
                                        gsig, vbar_meta, counters, g_idx=g_idx,
                                        shared_key=shared_key, shared=shared,
                                        ple_state=ple_state, gdn_commits=gdn_commits,
                                    )
                                else:
                                    if group_key in self._block_graphs:
                                        entry_vp = self._block_graphs[group_key].get("vbar_pages")
                                        if entry_vp and any(
                                            not _vbar_pages_have_flags(vb, pages, 1) for vb, pages in entry_vp.values()
                                        ):
                                            self._invalidate_block_graph(group_key)
                                    if counters is not None and hasattr(counters, "graph_block_eager_fallbacks"):
                                        counters.graph_block_eager_fallbacks += 1

                        if graph_out is not None:
                            res_hc = graph_out
                            if next_key_values:
                                for idx in grp:
                                    next_key_values[idx] = past_key_values[idx]
                            return

                        for idx in grp:
                            layer = self.layers[idx]
                            past_kv = past_key_values[idx] if (past_key_values is not None and len(past_key_values) > 0) else None
                            layer_ple = ple_state if layer.has_ple else None
                            inputs = {}
                            if decode and layer.layer_type != "linear_attention":
                                if layer.self_attn.graph_cache_signature(past_kv, res_hc.device) is not None:
                                    inputs.update(decode)
                                elif independent:
                                    raise ValueError("Independent QSA decode requires BF16 with the QSA backend")
                            if layer.has_ple and ple_emb is not None:
                                inputs["pregathered_ple_emb"] = ple_emb
                            commits_before = len(gdn_commits) if gdn_commits is not None else 0
                            out_hc, current_kv = layer(
                                res_hc,
                                attention_mask=mask,
                                freqs_cis=freqs_cis,
                                optimized_attention=optimized_attention,
                                past_key_value=past_kv,
                                position_ids=position_ids,
                                input_ids=input_ids,
                                ple_state=layer_ple,
                                has_padding_mask=has_padding_mask,
                                host_token_ids=host_token_ids if layer.has_ple else None,
                                gdn_commits=gdn_commits,
                                spec_ple_padded_out=ple_padded if layer.has_ple else None,
                                attention_input_out=tap_outs.get(idx - 1) if tap_outs else None,
                                **inputs,
                            )
                            if (
                                shared is not None
                                and gdn_commits is not None
                                and len(gdn_commits) > commits_before
                                and idx not in shared["commit_buffers"]
                            ):
                                with torch.inference_mode(False), torch.no_grad():
                                    shared["commit_buffers"][idx] = _alloc_commit_buffers(gdn_commits[-1][2])
                            res_hc = out_hc
                            if next_key_values:
                                next_key_values[idx] = current_kv

                comfy.model_prefetch.prefetch_queue_pop(
                    prefetch_queue,
                    res_hc.device,
                    self.layers[grp[0]],
                    res_hc.dtype,
                    core=core,
                    enable_graph=False,
                    malloc_scope="block",
                )
                if fixed_kv and gdn_commits is None:
                    for idx in grp:
                        next_key_values[idx].advance(seq_len)
                        if self.layers[idx].has_ple and ple_state is not None:
                            ple_state.advance(seq_len)

                if len(grp) == 1 and grp[0] == intermediate_output:
                    intermediate, _ = self.hyper_connection_mixer.pre_mix(res_hc)
                    intermediate = intermediate.clone()

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, res_hc.device, None, malloc_scope="block"
            )

        if kwargs.get("skip_final_pre_mix", False):
            return None, res_hc, next_key_values if next_key_values else None

        out, _ = self.hyper_connection_mixer.pre_mix(res_hc)

        if all_intermediate is not None:
            if only_layers is None or (len(self.layers) in only_layers):
                all_intermediate.append(out.unsqueeze(1).clone())
            intermediate = torch.cat(all_intermediate, dim=1)

        if return_hc_hidden:
            return out, res_hc, next_key_values if next_key_values else None
        if next_key_values:
            return out, intermediate, next_key_values
        return out, intermediate


class Qwen4MTPHead(nn.Module):
    """Eager HC + QSA Multi-Token Prediction head matching HF ``mtp.*`` keys."""

    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.pre_fc_norm_embedding = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.pre_fc_norm_hidden = GroupedRMSNorm(config.hc_count, config.hidden_size, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.fc_embedding = ops.Linear(config.hidden_size, config.hidden_size, bias=False, device=device, dtype=dtype)
        self.fc_hidden = ops.Linear(config.hidden_size, config.hidden_size, bias=False, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            Qwen4TransformerBlock(config, index=-1, layer_type="full_attention", device=device, dtype=dtype, ops=ops)
        ])
        self.layers[0].self_attn.kv_cache_mode = "bf16"
        self.hyper_connection_mixer = HyperConnection(config, has_inject=False, device=device, dtype=dtype, ops=ops)

    def forward(
        self,
        embeds: torch.Tensor,
        hidden_hc: torch.Tensor,
        freqs_cis,
        past_key_value=None,
        position_ids=None,
        *,
        graph_kv_pos: Optional[torch.Tensor] = None,
        graph_kv_seqlen: Optional[torch.Tensor] = None,
        graph_rope_pos: Optional[torch.Tensor] = None,
        graph_rope_cs: Optional[torch.Tensor] = None,
        graph_kv_arange: Optional[torch.Tensor] = None,
    ):
        e_norm = self.pre_fc_norm_embedding(embeds)  # [B, S, d]
        h_norm = self.pre_fc_norm_hidden(hidden_hc)  # [B, S, C, d]
        x = self.fc_embedding(e_norm).unsqueeze(2) + self.fc_hidden(h_norm)
        seq_len = embeds.shape[1]
        if graph_kv_pos is not None:
            x, _ = self.layers[0](
                x,
                attention_mask=None,
                freqs_cis=None,
                optimized_attention=None,
                past_key_value=past_key_value,
                position_ids=None,
                graph_kv_pos=graph_kv_pos,
                graph_kv_seqlen=graph_kv_seqlen,
                graph_rope_pos=graph_rope_pos,
                graph_rope_cs=graph_rope_cs,
                graph_kv_arange=graph_kv_arange,
            )
            out, _ = self.hyper_connection_mixer.pre_mix(x)
            return out, x
        mask = None
        if seq_len > 1:
            past_len = past_key_value.index if past_key_value is not None else 0
            total_len = past_len + seq_len
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            mask = torch.zeros((seq_len, total_len), dtype=x.dtype, device=x.device)
            mask.masked_fill_(k_pos > q_pos, torch.finfo(x.dtype).min / 4)
        attn = optimized_attention_for_device(x.device, mask=mask is not None, small_input=True)
        x, kv = self.layers[0](x, attention_mask=mask, freqs_cis=freqs_cis, optimized_attention=attn, past_key_value=past_key_value, position_ids=position_ids)
        if kv is not None:
            kv.advance(seq_len)
        out, _ = self.hyper_connection_mixer.pre_mix(x)
        return out, x


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


# ==============================================================================
# Top-Level Qwen4 Model Wrapper
# ==============================================================================

class _SpeculativeWidthPolicy:
    """Compare emitted tokens per millisecond within one generation."""

    def __init__(self, candidates):
        self.candidates = candidates
        self.width = candidates[0]
        self.tokens = {}
        self.step_ms = {}
        self.dwell = 0

    def record(self, width, emitted, step_ms):
        if step_ms <= 0 or emitted <= 0:
            return
        self.dwell += 1
        # Keep warmup and graph capture out of the first estimate for each width.
        if self.dwell <= 2 and width not in self.tokens:
            return
        self.tokens[width] = 0.85 * self.tokens.get(width, emitted) + 0.15 * emitted
        self.step_ms[width] = 0.85 * self.step_ms.get(width, step_ms) + 0.15 * step_ms

    def tokens_per_ms(self, width):
        return self.tokens[width] / self.step_ms[width]

    def choose(self, max_width=None):
        if self.dwell < 8:
            return self.width
        # Sample each width for a full window before comparing throughput.
        if len(self.tokens) < len(self.candidates):
            best = self.candidates[len(self.tokens)]
        else:
            eligible = (w for w in self.candidates if max_width is None or w <= max_width)
            best = max(eligible, key=self.tokens_per_ms)
            if self.tokens_per_ms(best) < 1.05 * self.tokens_per_ms(self.width):
                return self.width
            if best == 0:
                return None  # Ordinary decode won. Stop maintaining the draft cache.
        self.width = best
        self.dwell = 0
        return best


class Qwen4(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict: dict, dtype, device, operations=None, ops=None):
        super().__init__()
        self.persist_cuda_graphs: bool = False
        self._mtp_draft_graph: Optional[dict[str, Any]] = None
        self._mtp_draft_warmed: Optional[dict[str, Any]] = None
        self._mtp_sync_graph: Optional[dict[str, Any]] = None
        self._mtp_sync_warmed: Optional[dict[str, Any]] = None
        self._mtp_kv_pool: dict[Any, Any] = {}
        self._auto_slab = False
        if operations is None:
            operations = ops
        valid_fields = {f.name for f in Qwen4Config.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
        config = Qwen4Config(**filtered)
        self.num_layers = config.num_hidden_layers
        self.dflash2: Optional[Qwen4DFlash2Drafter] = None
        self.model = Qwen4Transformer(config, device=device, dtype=dtype, ops=operations)
        self._exec_lock = self.model._exec_lock
        self.mtp = Qwen4MTPHead(config, device=device, dtype=dtype, ops=operations) if config.mtp else None
        if self.mtp is not None and config.num_experts:
            # Draft weights stay eligible for the separate MTP graph.
            self.mtp.layers[0].mlp.experts._exec_lock = self._exec_lock
            self.mtp.layers[0].mlp.experts.budget = 0
            self.mtp.layers[0].mlp.experts.max_slots = None

        decode_units = [self.model.layers] + ([self.mtp] if self.mtp is not None else []) + ([self.model.lm_head] if config.lm_head else [])
        for unit in decode_units:
            for m in unit.modules():
                if isinstance(m, comfy.ops.MixedPrecisionOp) and not isinstance(m, getattr(operations, "MoEExperts", ())):
                    m.comfy_gemv_optimized = True
                    if getattr(m, "_combined_linear", None) is not None:
                        m._combined_linear.comfy_gemv_optimized = True

        if config.has_vision:
            v_cfg = {**QWEN35_VISION_DEFAULTS, **config.vision_config, "out_hidden_size": config.hidden_size}
            self.visual = Qwen35VisionModel(v_cfg, device=device, dtype=dtype, ops=operations)
        else:
            self.visual = None
        self.dtype = dtype

    @_serialized
    @_retire_graphs()
    def invalidate_cuda_graphs(self) -> int:
        """Reset and clear all MTP and transformer CUDA Graphs, KV pools, and helper buffers."""
        n = self._clear_mtp_graphs()
        self._mtp_kv_pool.clear()
        if self.mtp is not None:
            layer = self.mtp.layers[0]
            layer.self_attn._rope_inv_freq_cache.clear()
            if isinstance(layer.mlp, Qwen4SparseMoe):
                n += layer.mlp.invalidate_cuda_graphs()
        if hasattr(self, "model") and self.model is not None:
            n += self.model.invalidate_cuda_graphs()
        return n

    def _configure_screening(self, device, dtype, enabled, *, allow_quantized=False):
        head = getattr(self.model, "lm_head", None)
        signature = None
        if (
            enabled and head is not None and device.type in ("cpu", "cuda")
            and dtype == torch.bfloat16 and head.weight.device == device
            and not isinstance(head.weight, comfy.ops.QuantizedTensor) and head.weight.is_contiguous()
            and (head.bias is None or head.bias.device == device)
            and not getattr(head, "weight_function", ()) and not getattr(head, "bias_function", ())
            and getattr(head, "weight_lowvram_function", None) is None
            and getattr(head, "bias_lowvram_function", None) is None
            and getattr(head, "pre_quant_scale", None) is None
            and not head._forward_hooks and not head._forward_pre_hooks
            and not (hasattr(head, "_v") and (head.comfy_cast_weights or getattr(head, "_v_signature", None) is None))
        ):
            amax = getattr(head, "_dp4a_w_amax", None)
            # The CPU adapter dequantizes weights but does not quantize activations.
            g32 = (
                allow_quantized and device.type == "cuda" and head.weight.dtype == torch.int8
                and amax is not None and amax.device == device and amax.is_contiguous()
                and comfy.ops.is_g32_prequant_eligible(head, device)
            )
            if g32 or (amax is None and head.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)):
                weights = tuple(
                    (t.data_ptr(), _tensor_version_safe(t))
                    for t in (head.weight, amax, head.bias) if t is not None
                )
                reduced = device.type == "cuda" and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                signature = (weights, reduced)
        if signature == self.model._screened_signature and (
            signature is None or all(version >= 0 for _, version in signature[0])
        ):
            return
        # Drop captured addresses before replacing any proxy storage, including
        # when switching a persistent graph between greedy and full logits.
        if (
            self.model._screened_head is not None or self.model._whole_graph_warmed
            or self.model._whole_verify_warmed or self._mtp_draft_warmed or self.model._tail_graph_warmed
            or self.model._other_tails
        ):
            self.invalidate_cuda_graphs()
        if signature is None:
            return
        prepare = comfy.ops.resolve_comfy_kitchen_nvrtc_op("prepare_screened_lm_head", device)
        target = comfy.ops.resolve_comfy_kitchen_nvrtc_op("screened_lm_head_argmax", device)
        draft = comfy.ops.resolve_comfy_kitchen_nvrtc_op("draft_lm_head_argmax", device)
        if prepare is None or target is None or draft is None:
            return
        try:
            # Match the BF16 execution cast before computing bounds and exact rows.
            weight = head.weight if amax is not None else head.weight.to(dtype)
            proxy = prepare(weight, amax, head.bias)
        except torch.OutOfMemoryError:
            return
        self.model._screened_head = (proxy, target, draft)
        self.model._screened_signature = signature

    def load_dflash2_weights(self, path, *, dflash2_quant: str = "auto"):
        """Attach the optional draft checkpoint before patching, or detach it with None."""
        draft = load_dflash2_weights(path, dflash2_quant=dflash2_quant) if path is not None else None
        if draft is not None:
            cfg = self.model.config
            if (cfg.hidden_size != draft.config.hidden_size or cfg.vocab_size != draft.config.vocab_size
                    or not cfg.lm_head or self.num_layers <= max(draft.config.target_layer_ids) + 1):
                raise ValueError("DFlash2 requires the Qwen4-35B-A3B target architecture")
        self.invalidate_cuda_graphs()
        self.dflash2 = draft

    def _resolve_mtp_mode(self, mtp: Any) -> tuple[int, bool]:
        """Resolve ComfyUI ``TextGenerateV2`` / API ``mtp`` option into ``(draft_k, adaptive)``."""
        if self.mtp is None or mtp is False or mtp is None:
            return 0, False
        if mtp is True:
            return 3, True
        if isinstance(mtp, int):
            k = max(0, min(int(mtp), 7))
            return k, False
        raw = str(mtp).strip().lower()
        if raw in ("", "off", "false", "0", "none"):
            return 0, False
        if raw in ("auto", "true"):
            return 3, True
        if raw.isdigit():
            return max(0, min(int(raw), 7)), False
        if raw.startswith("k") and raw[1:].isdigit():
            return max(0, min(int(raw[1:]), 7)), False
        if raw.startswith("tree"):
            digits = ""
            for ch in raw[4:]:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if digits:
                return max(1, min(int(digits), 7)), False
            return 3, False
        return 3, True

    def _borrow_mtp_kv_cache(self, max_cache_len: int, device: torch.device, exec_dtype: torch.dtype) -> QSAKVCache:
        assert self.mtp is not None
        pool_key = (str(device), exec_dtype)
        cached = self._mtp_kv_pool.get(pool_key)
        if cached is not None and cached[0] >= int(max_cache_len):
            kv = cached[1]
            kv.index = 0
            if isinstance(kv.tracker, dict):
                kv.tracker["step"] = -1
            return kv
        self._mtp_kv_pool.clear()
        with torch.inference_mode(False), torch.no_grad():
            kv = self.mtp.layers[0].self_attn.init_kv_cache(
                1, max_cache_len, device, exec_dtype, {}, storage_device=device
            )
            kv.storage = None
        self._mtp_kv_pool[pool_key] = (int(max_cache_len), kv)
        return kv

    @contextlib.contextmanager
    def _mtp_tail(self, hidden, kv):
        """Keep the embedding, prediction head and output projection pinned through replay."""
        device = hidden.device
        if (device.type != "cuda" or hidden.dtype != torch.bfloat16 or not self.model.enable_block_cuda_graphs
                or comfy.model_management.args.disable_cuda_graphs):
            yield None
            return
        roots = (self.mtp, self.model.embed_tokens)
        if hasattr(self.model, "lm_head"):
            roots += (self.model.lm_head,)
        queue = comfy.model_prefetch.make_prefetch_queue(
            [roots], device, {"prefetch_dynamic_vbars": self.model.prefetch_dynamic_vbars},
        )
        comfy.model_prefetch.prefetch_queue_pop(queue, device, self.mtp, hidden.dtype, malloc_scope="tail")
        try:
            sig, pages = self.model._build_tail_graph_signature_with_pages(hidden, greedy_only=True, tail_roots=roots)
            layer = self.mtp.layers[0]
            cache_sig = layer.self_attn.graph_cache_signature(kv, device)
            mlp = layer.mlp
            if isinstance(mlp, Qwen4SparseMoe) and (
                mlp.experts.tier_slots is not None or mlp.num_experts != 256 or mlp.top_k != 8
                or comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", device) is None
            ):
                sig = None
            key = (sig, cache_sig, id(self.model._screened_head))
            if sig is None or cache_sig is None or any(
                entry is not None and entry["key"] != key for entry in (self._mtp_draft_warmed, self._mtp_sync_warmed)
            ):
                self._clear_mtp_graphs()
            yield (key, pages) if sig is not None and cache_sig is not None else None
        finally:
            comfy.model_prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="tail")

    def _mtp_draft_graph_body(
        self,
        static_tok_id: torch.Tensor,
        static_in_hc: torch.Tensor,
        static_kv_pos: torch.Tensor,
        static_kv_seqlen: torch.Tensor,
        static_rope_pos: torch.Tensor,
        static_kv_arange: Optional[torch.Tensor],
        rope_table: torch.Tensor,
        mtp_kv: QSAKVCache,
        exec_dtype: torch.dtype,
        static_logits: Optional[torch.Tensor],
        static_next_tok: Optional[torch.Tensor],
        static_out_hc: Optional[torch.Tensor],
    ) -> None:
        assert self.mtp is not None
        h_emb = self.model.embed_tokens(static_tok_id, out_dtype=exec_dtype)
        if h_emb.dtype != exec_dtype:
            h_emb = h_emb.to(exec_dtype)
        half_rot = int(rope_table.shape[-1])
        step_rope_cs = rope_table.index_select(0, static_rope_pos[0:1]).view(2, half_rot)
        out, out_hc = self.mtp(
            h_emb,
            static_in_hc,
            None,
            past_key_value=mtp_kv,
            graph_kv_pos=static_kv_pos,
            graph_kv_seqlen=static_kv_seqlen,
            graph_rope_pos=static_rope_pos,
            graph_rope_cs=step_rope_cs,
            graph_kv_arange=static_kv_arange,
        )
        if static_out_hc is None:
            return
        static_out_hc.copy_(out_hc)
        if self.model._screened_head is not None:
            static_next_tok.copy_(self.model._select_tokens(out[:, -1], draft=True))
            return
        if hasattr(self.model, "lm_head"):
            logits = self.model.lm_head(out)[:, -1]
        else:
            emb = self.model.embed_tokens
            if not getattr(emb, "comfy_cast_weights", False):
                logits = F.linear(out[:, -1], emb.weight.to(out), None)
            else:
                with comfy.ops.CastBiasWeightContext(emb, out[:, -1], offloadable=True) as (weight, _bias):
                    logits = F.linear(out[:, -1], weight, None)
        if static_logits is not None:
            static_logits.copy_(logits)
        torch.argmax(logits, dim=-1, keepdim=True, out=static_next_tok)

    def _run_mtp_graph(self, signature, token, hidden, rope_pos, kv, depth, counters, *, offset=None):
        """Depth zero writes the final accepted KV row without projecting logits."""
        key, pages = signature
        dev = hidden.device
        end = rope_pos + max(depth, 1) + (depth + 1 if offset is not None else 0)
        table = self.model._get_rope_cos_sin_table(dev, max(kv.capacity, end))
        sig = (key, depth, table.data_ptr())
        entry = self._mtp_draft_warmed if depth else self._mtp_sync_warmed
        cold = entry is None or entry["sig"] != sig
        if cold:
            if entry is not None and "graph" in entry:
                _reset_cuda_graph_entry(entry)
                gc.collect()
            with torch.inference_mode(False):
                entry = {
                    **pages, "key": key, "sig": sig, "table": table,
                    "ids": torch.empty(depth + 1, dtype=torch.long, device=dev),
                    "hidden": torch.empty_like(hidden),
                    "meta": torch.empty(5, dtype=torch.int32, device=dev),
                    "out": torch.empty_like(hidden) if depth else None,
                    "logits": hidden.new_empty((1, self.model.vocab_size)) if depth == 1 and self.model._screened_head is None else None,
                }
            if depth:
                self._mtp_draft_warmed = entry
                self._mtp_draft_graph = None
            else:
                self._mtp_sync_warmed = entry
                self._mtp_sync_graph = None

        ids, meta = entry["ids"], entry["meta"]
        ids[:1].copy_(token.reshape(1))
        entry["hidden"].copy_(hidden)
        meta[:1].fill_(kv.index)
        meta[1:2].fill_(kv.index + 1)
        meta[2:].fill_(rope_pos)
        if offset is not None:
            meta.add_(offset)

        def run():
            state = entry["hidden"]
            for i in range(max(depth, 1)):
                pos = meta + i if i else meta
                self._mtp_draft_graph_body(
                    ids[i:i+1].view(1, 1), state, pos[:1], pos[1:2], pos[2:], None, table, kv,
                    hidden.dtype, entry["logits"], ids[i+1:i+2].view(1, 1) if depth else None, entry["out"],
                )
                state = entry["out"]

        if cold:
            run()
        elif "graph" in entry:
            entry["graph"].replay()
            if depth and counters is not None:
                counters.mtp_draft_graph_replays += 1
        else:
            has_headroom, evicted = _ensure_aimdo_capture_headroom(dev, 384 << 20)
            if not has_headroom or (
                evicted
                and any(
                    not _vbar_pages_have_flags(vb, p, 3)
                    for vb, p in (pages.get("vbar_pages") or {}).values()
                )
            ):
                run()
            else:
                stream = self.model._get_graph_capture_stream(dev)
                current = torch.cuda.current_stream(dev)
                stream.wait_stream(current)
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                        run()
                except RuntimeError:
                    _reset_cuda_graph_entry(graph)
                    self.model._finish_graph_eviction()
                    run()
                else:
                    current.wait_stream(stream)
                    graph.replay()
                    entry["graph"] = graph
                    if depth:
                        self._mtp_draft_graph = entry
                        if counters is not None:
                            counters.mtp_draft_graph_captures += 1
                    else:
                        self._mtp_sync_graph = entry
        kv.advance(max(depth, 1))
        return entry["logits"], ids, entry["out"]

    def _draft_after_verify(self, window, predictions, hidden, count, kv, start, rope, counters):
        depth = len(window) - 1
        with self._mtp_tail(hidden[:, :1], kv) as signature:
            if signature is None:
                return None
            # Complete the last possible KV row. A shorter prefix overwrites it
            # during the next draft, whose starting position is still on device.
            kv.index = start + depth
            self._run_mtp_graph(signature, window[-1:], hidden[:, depth - 1:depth], rope + depth, kv, 0, counters)
            kv.index = start
            index = count - 1
            _, ids, _ = self._run_mtp_graph(
                signature, predictions.index_select(0, index), hidden.index_select(1, index),
                rope, kv, depth, counters, offset=count,
            )
            return ids

    def _run_eager_mtp_draft_step(
        self,
        token: torch.Tensor,
        in_hc: torch.Tensor,
        rope_pos_int: int,
        mtp_kv: QSAKVCache,
        device: torch.device,
        exec_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one eager MTP draft step (advances ``mtp_kv`` by 1)."""
        assert self.mtp is not None
        h_emb = self.model.embed_tokens(token).to(exec_dtype)
        pos_t = torch.full((1, 1), rope_pos_int, dtype=torch.long, device=device)
        freqs = self.model.compute_freqs_cis(pos_t, device)
        out, out_hc = self.mtp(h_emb, in_hc, freqs, past_key_value=mtp_kv, position_ids=pos_t)
        if self.model._screened_head is not None:
            next_tok = self.model._select_tokens(out[:, -1], draft=True)
            return out.new_empty((1, 0)), next_tok, out_hc
        logits = self.logits(out)[:, -1]
        next_tok = torch.argmax(logits, dim=-1, keepdim=True)
        return logits, next_tok, out_hc

    def _run_eager_mtp_kv_sync_step(
        self,
        host_tok_id: int | torch.Tensor,
        in_hc: torch.Tensor,
        rope_pos_int: int,
        mtp_kv: QSAKVCache,
        device: torch.device,
        exec_dtype: torch.dtype,
    ) -> None:
        """Populate one eager MTP KV slot without running lm_head/argmax (advances ``mtp_kv`` by 1)."""
        assert self.mtp is not None
        tok_t = torch.as_tensor(host_tok_id, device=device, dtype=torch.long).view(1, 1)
        embed = self.model.embed_tokens
        if (
            hasattr(embed, "_v")
            and embed.weight_lowvram_function is None
            and len(embed.weight_function) == 0
            and comfy.ops.vbar_above_watermark(embed)
        ):
            h_emb = embed.host_rows(tok_t, out_dtype=exec_dtype)
        else:
            h_emb = embed(tok_t).to(exec_dtype)
        pos_t = torch.tensor([[int(rope_pos_int)]], dtype=torch.long, device=device)
        freqs = self.model.compute_freqs_cis(pos_t, device)
        self.mtp(h_emb, in_hc, freqs, past_key_value=mtp_kv, position_ids=pos_t)

    def _filtered_full_probs(
        self,
        logits_1d: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        penalty_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute exact filtered target/draft probability vector ``[V]`` in float32."""
        lg = logits_1d.unsqueeze(0)
        if penalty_mask is not None and penalty_active(repetition_penalty, presence_penalty):
            lg = torch.where(penalty_mask.unsqueeze(0), apply_penalty(lg, repetition_penalty, presence_penalty), lg)
        probs, top_indices = self.processed_probs(lg, temperature, top_k, top_p, min_p)
        if top_indices is None:
            return probs[0].float()
        full = torch.zeros((logits_1d.shape[-1],), dtype=torch.float32, device=logits_1d.device)
        full.scatter_(0, top_indices[0], probs[0].float())
        return full

    @_retire_graphs()
    def _clear_mtp_graphs(self):
        dropped = (1 if self._mtp_draft_graph is not None else 0) + (
            1 if self._mtp_sync_graph is not None else 0
        )
        _reset_cuda_graph_entry(self._mtp_draft_graph)
        _reset_cuda_graph_entry(self._mtp_sync_graph)
        self._mtp_draft_graph = None
        self._mtp_draft_warmed = None
        self._mtp_sync_graph = None
        self._mtp_sync_warmed = None
        if dropped:
            gc.collect()
        return dropped

    @_serialized
    @_retire_graphs()
    def invalidate_vbar_cuda_graphs(self, vbar: Any = None, *, bytes_to_free: int = 0) -> int:
        affected = _vbar_eviction_check(vbar, bytes_to_free)
        entries = (self._mtp_draft_warmed, self._mtp_sync_warmed)
        dropped = 0
        if vbar is None or any(entry is not None and (not entry.get("vbar_pages") or affected(entry)) for entry in entries):
            dropped = self._clear_mtp_graphs()
        if hasattr(self, "model") and self.model is not None:
            dropped += self.model.invalidate_vbar_cuda_graphs(vbar, bytes_to_free=bytes_to_free)
        return dropped

    def _apply(self, fn, recurse=True):
        self.invalidate_cuda_graphs()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.invalidate_cuda_graphs()
        return super()._load_from_state_dict(state_dict, prefix, *args)

    def _slab_banks(self):
        return [layer.mlp.experts for layer in self.model.layers
                if isinstance(layer.mlp, Qwen4SparseMoe) and layer.mlp.experts.capacity]

    @contextlib.contextmanager
    def _reserve_slab_weights(self, banks, device):
        with self._exec_lock:
            # Decoder units are consecutive in VBAR, ahead of optional vision weights.
            units, _ = self.get_dynamic_vram__units()
            blocks = [getattr(unit[0] if isinstance(unit, tuple) else unit, "_v_block", None) for unit in units]
            blocks = [block for block in blocks if block is not None]
            if blocks:
                vbar = blocks[0][0]
                end = max(addr + size for _, addr, size in blocks) - vbar.base_addr
                pages = (end + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE

            def available():
                missing = sum(not (flags & 1) for flags in vbar.get_residency()[:pages]) if blocks else 0
                budget = _slab_available_memory(device) - missing * _VBAR_PAGE_SIZE
                return _cap_slab_budget(banks, device, budget) if self._auto_slab else budget

            specs = [bank.slab_spec() for bank in banks]
            minimum = sum(size for _, size in specs)
            requested = sum(bank.capacity * size for bank, (_, size) in zip(banks, specs))
            needed = sum(bank.capacity * size for bank, (_, size) in zip(banks, specs)
                         if bank.slab is None or bank.slab.device != device or bank.slab.capacity != bank.capacity)
            budget = available()
            if needed > 0 and needed > budget:
                self.invalidate_cuda_graphs()
                comfy.model_management.soft_empty_cache()
                budget = available()
                needed = requested
            if (needed > 0 and needed > budget) or (self._auto_slab and all(bank.slab is None for bank in banks)):
                if budget < minimum:
                    raise RuntimeError(f"Insufficient expert slab memory after KV allocation (bytes): requested={requested}, "
                                       f"minimum_required={minimum}, available={budget}")
                # Quantize downward to 64 MiB so small allocator jitter never churns slab capacity across cycles.
                step = 64 << 20
                if budget >= minimum + step:
                    budget = budget // step * step
                if not self._auto_slab:
                    logging.warning("Reducing expert slab budget from %.2f GiB to %.2f GiB after KV allocation",
                                    requested / (1 << 30), budget / (1 << 30))
                for bank, slots in zip(banks, _slab_capacities(specs, budget)):
                    bank.capacity = slots

            if not blocks:
                yield
                return
            vbar.set_watermark(vbar.max_size)
            vbar.set_watermark_limit(end)
            try:
                yield
            finally:
                vbar.set_watermark_limit(0)

    def get_dynamic_vram__units(self):
        units, last_units = self.model.get_dynamic_vram__units()
        head = self.model.lm_head if hasattr(self.model, "lm_head") else self.model.embed_tokens
        hot_mods = [self.model.hyper_connection_mixer, head]
        if self.mtp is not None:
            hot_mods.append(self.mtp)
        hot = tuple(hot_mods)
        extra_last = list(last_units)
        if self.dflash2 is not None:
            units = [*units, self.dflash2.fc, *self.dflash2.layers, self.dflash2.candidate_selector]
        if hasattr(self.model, "lm_head"):
            if self._slab_banks():
                units.append(self.model.embed_tokens)
            else:
                extra_last.append(self.model.embed_tokens)
        return [hot, *units], extra_last

    def preprocess_embed(self, embed, device):
        emb_type = embed.get("type", None) if isinstance(embed, dict) else None
        if emb_type == "audio":
            raise ValueError("Qwen4 does not support audio inputs.")
        if self.visual is None:
            raise ValueError(
                f"This Qwen4 checkpoint has no vision encoder and cannot process {emb_type!r} media inputs."
            )
        if emb_type == "image":
            image, grid = qwen_vl.process_qwen2vl_images(
                embed["data"], patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
            )
            return self.visual(image.to(device, dtype=torch.float32), grid), grid
        if emb_type == "video":
            height, width = embed["size"]
            video, grid = qwen_vl.process_qwen2vl_video(
                embed["data"], height, width, patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
            )
            return self.visual(video.to(device, dtype=torch.float32), grid), grid
        raise ValueError(f"Unsupported Qwen4 media embed type: {emb_type!r}")

    @_serialized
    def forward(
        self,
        x,
        attention_mask=None,
        embeds=None,
        num_tokens=None,
        intermediate_output=None,
        final_layer_norm_intermediate=True,
        dtype=None,
        embeds_info=[],
        past_key_values=None,
        input_ids=None,
        ple_state=None,
    ):
        position_ids = None
        if embeds is not None and embeds_info:
            position_ids = qwen_vl.qwen2vl_mrope_position_ids(embeds_info, embeds.shape[1], embeds.device)
        return self.model(
            x,
            attention_mask=attention_mask,
            embeds=embeds,
            num_tokens=num_tokens,
            intermediate_output=intermediate_output,
            final_layer_norm_intermediate=final_layer_norm_intermediate,
            dtype=dtype,
            position_ids=position_ids,
            past_key_values=past_key_values,
            input_ids=input_ids,
            ple_state=ple_state,
        )

    def _compute_weight_fingerprint(self) -> str:
        """Compute a lightweight deterministic fingerprint of model weights & structure."""
        h = hashlib.sha256()
        cfg = self.model.config
        h.update(f"qwen4:{cfg.vocab_size}:{cfg.hidden_size}:{cfg.num_hidden_layers}".encode("utf-8"))
        probes = [getattr(self.model, "embed_tokens", None)]
        if len(self.model.layers) > 0:
            probes.append(self.model.layers[0].attn_hyper_connection.hc_norm)
            probes.append(self.model.layers[-1].mlp_hyper_connection.hc_norm)
        for mod in probes:
            if mod is None:
                continue
            w = getattr(mod, "weight", None)
            if w is None:
                continue
            raw = w._qdata if isinstance(w, comfy.ops.QuantizedTensor) else w
            h.update(f"{tuple(raw.shape)}:{raw.dtype}".encode("utf-8"))
            if not raw.is_meta and raw.numel() > 0:
                sample = raw.detach().reshape(-1)[:16].to(device="cpu", dtype=torch.float32).numpy().tobytes()
                h.update(sample)
        return h.hexdigest()[:16]

    def state_fingerprint(self, *, execution_dtype=None) -> dict[str, Any]:
        cfg = self.model.config
        return {
            "model_type": "qwen4",
            "kv_cache_mode": cfg.kv_cache_mode,
            "num_layers": int(cfg.num_hidden_layers),
            "layer_types": list(cfg.layer_types),
            "hidden_size": int(cfg.hidden_size),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "head_dim": int(cfg.head_dim),
            "vocab_size": int(cfg.vocab_size),
            "ple_layer_idx": int(cfg.ple_layer_idx),
            "indexer_head_dim": int(cfg.indexer_head_dim),
            "indexer_compress_ratio": int(cfg.indexer_compress_ratio),
            "execution_dtype": str(execution_dtype) if execution_dtype is not None else None,
            "weight_fingerprint": self._compute_weight_fingerprint(),
        }

    def validate_model_state_compatibility(self, state: dict, *, execution_dtype=None) -> None:
        if not state:
            return
        saved_fp = state.get("model_fingerprint")
        cur_fp = self.state_fingerprint(execution_dtype=execution_dtype)
        if saved_fp is not None:
            mismatches = []
            for key in (
                "model_type",
                "kv_cache_mode",
                "num_layers",
                "layer_types",
                "hidden_size",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "vocab_size",
                "ple_layer_idx",
                "indexer_head_dim",
                "indexer_compress_ratio",
                "execution_dtype",
                "weight_fingerprint",
            ):
                sv = saved_fp.get(key, "bf16" if key == "kv_cache_mode" else None)
                cv = cur_fp.get(key)
                if sv is not None and cv is not None and sv != cv:
                    mismatches.append(f"{key}: saved={sv!r} != current={cv!r}")
            if mismatches:
                raise ValueError(
                    "Incompatible ModelState for Qwen4 continuation (" + "; ".join(mismatches) + "). "
                    "Start a new conversation state when changing checkpoint or dtype."
                )

    def save_generation_state(self, state, cache, ids, generator, capacity, position):
        super().save_generation_state(state, cache, ids, generator, capacity, position)
        exec_dt = getattr(self, "_last_execution_dtype", None)
        fp = self.state_fingerprint(execution_dtype=exec_dt)
        state["model_fingerprint"] = fp

    def cache_capacity(self, needed: int, state: dict) -> int:
        capacity = state.get("capacity", (needed + 4095) // 4096 * 4096)
        if needed > capacity:
            raise ValueError(f"The saved cache holds {capacity} tokens but this generation needs {needed}")
        return capacity

    def init_kv_cache(self, batch: int, max_cache_len: int, device, execution_dtype):
        cfg = self.model.config
        past_key_values = []
        shared = {}
        for i in range(cfg.num_hidden_layers):
            if cfg.layer_types[i] == "linear_attention":
                recurrent_state = torch.zeros(
                    [batch, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim],
                    device="meta",
                    dtype=torch.float32,
                )
                conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim
                conv_state = torch.zeros(
                    [batch, conv_dim, cfg.conv_kernel_size - 1],
                    device="meta",
                    dtype=execution_dtype,
                )
                past_key_values.append(Qwen4LinearKV(conv_state, recurrent_state, 0, None, None))
            else:
                past_key_values.append(
                    self.model.layers[i].self_attn.init_kv_cache(
                        batch,
                        max_cache_len,
                        device,
                        execution_dtype,
                        shared,
                        storage_device="meta",
                    )
                )

        extra = []
        if cfg.ple_layer_idx >= 0:
            hist_len = max(1, (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size)
            ple_conv = torch.zeros(
                [batch, cfg.hc_count * cfg.hidden_size, hist_len],
                device="meta",
                dtype=execution_dtype,
            )
            extra.append(PLEState(ple_conv, None, 0, None, None))

        return KVCacheModel(past_key_values, extra)

    def create_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int = 256,
        device=None,
        dtype=None,
    ):
        """Create materialized in-memory KV + PLE caches for direct step-by-step forward_logits execution."""
        device = device if device is not None else self.model.embed_tokens.weight.device
        dtype = dtype if dtype is not None else self.dtype
        cfg = self.model.config
        past_key_values = []
        shared = {}
        for i in range(cfg.num_hidden_layers):
            if cfg.layer_types[i] == "linear_attention":
                recurrent_state = torch.zeros(
                    [batch_size, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim],
                    device=device,
                    dtype=torch.float32,
                )
                conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim
                conv_state = torch.zeros(
                    [batch_size, conv_dim, cfg.conv_kernel_size - 1],
                    device=device,
                    dtype=dtype,
                )
                past_key_values.append(Qwen4LinearKV(conv_state, recurrent_state, 0, None, None))
            else:
                past_key_values.append(
                    self.model.layers[i].self_attn.init_kv_cache(
                        batch_size,
                        max_seq_len,
                        device,
                        dtype,
                        shared,
                        storage_device=device,
                    )
                )
        ple_state = None
        if cfg.ple_layer_idx >= 0:
            hist_len = max(1, (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size)
            ple_conv = torch.zeros(
                [batch_size, cfg.hc_count * cfg.hidden_size, hist_len],
                device=device,
                dtype=dtype,
            )
            ple_state = PLEState(ple_conv, None, 0, None, None)
        return {"caches": past_key_values, "ple_state": ple_state}

    def _stage_slot_inputs(self, input_ids, seq_lens, device):
        batch = seq_lens.numel()
        if input_ids.shape != (batch, 1) or seq_lens.shape != (batch,) or not 1 <= batch <= 16:
            raise ValueError("Expected one token and one length per slot")
        if input_ids.dtype not in (torch.int32, torch.int64) or seq_lens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer slot tokens and lengths")
        buffers = self.model._slot_buffers
        if buffers is None or buffers["meta"].device != device or buffers["meta"].shape[1] != batch:
            if self.model._clear_slot_buffers():
                gc.collect()
            with torch.inference_mode(False):
                meta = torch.empty((4, batch), device=device, dtype=torch.int32)
                host = torch.empty_like(meta, device="cpu", pin_memory=device.type == "cuda")
                torch.arange(batch, out=host[3])
                buffers = {"host": host, "meta": meta, "copied": None}
            self.model._slot_buffers = buffers
        meta = buffers["meta"]
        if input_ids.device.type == seq_lens.device.type == "cpu":
            if buffers["copied"] is not None and not buffers["copied"].query():
                buffers["copied"].synchronize()
            host = buffers["host"]
            host[0].copy_(input_ids[:, 0])
            host[1].copy_(seq_lens)
            torch.sub(host[1], 1, out=host[2])
            meta.copy_(host, non_blocking=True)
            if device.type == "cuda":
                if buffers["copied"] is None:
                    buffers["copied"] = torch.cuda.Event()
                buffers["copied"].record(torch.cuda.current_stream(device))
        else:
            meta[0].copy_(input_ids[:, 0])
            meta[1].copy_(seq_lens)
            torch.sub(meta[1], 1, out=meta[2])
            torch.arange(batch, out=meta[3])
        return meta[0, :, None], meta[1]

    def _resident_slots(self, device, caches, ple):
        target = self.model
        if (comfy.memory_management.aimdo_enabled or device in getattr(self, "dynamic_vbars", {})
                or not target.enable_whole_model_cuda_graph or not target.enable_block_cuda_graphs
                or comfy.model_management.args.disable_cuda_graphs or self.dtype != torch.bfloat16
                or target._screened_head is not None or caches[0].index <= 0
                or hasattr(target.embed_tokens, "_v") or hasattr(getattr(target, "lm_head", None), "_v")
                or len(caches) != len(target.layers)
                or any(getattr(layer, "_v_block", None) is not None for layer in target.layers)
                or any(cache.storage is not None for cache in caches)
                or (ple is not None and ple.storage is not None)):
            return False
        buffers = target._slot_buffers
        batch = buffers["meta"].shape[1]
        key = target._group_kv_fast_key(range(len(target.layers)), caches, ple)
        if key is None or caches[0].index >= key[1]:
            return False
        attention = next((kv for kv in caches if isinstance(kv, QSAKVCache)), None)
        if attention is None:
            return False
        key = (key, attention.seqlen.data_ptr())
        if buffers.get("cache_key") != key:
            if "graph" in buffers:
                _reset_cuda_graph_entry(buffers.pop("graph"))
                gc.collect()
            buffers.pop("cache_key", None)
            sig = target._validate_whole_model_graph_eligibility(device, self.dtype, caches, ple, False, batch)
            if sig is None or not sig[4]:
                return False
            buffers["cache_key"] = key
            buffers["table"] = target._get_rope_cos_sin_table(device, sig[4])
            buffers["warmed"] = False
        return True

    def _run_slot_graph(self, caches, ple, host_ids):
        target = self.model
        buffers = target._slot_buffers
        meta = buffers["meta"]
        batch, device = meta.shape[1], meta.device
        layer = target.config.ple_layer_idx
        if not buffers["warmed"]:
            with torch.inference_mode(False):
                buffers["logits"] = torch.empty(batch, target.vocab_size, device=device, dtype=self.dtype)
                buffers["next"] = torch.empty(batch, 1, device=device, dtype=torch.long)
                buffers["ple"] = None
                if layer >= 0:
                    size = target.config.ple_n_heads * target.config.ple_head_dim
                    buffers["ple"] = torch.empty(batch, 1, size, device=device, dtype=self.dtype)
        if layer >= 0:
            target.layers[layer].ple.prepare_host_embedding(
                meta[0, :, None], ple, host_token_ids=host_ids, target_device=device,
                out_dtype=self.dtype, out=buffers["ple"],
            )
        attention = next(kv for kv in caches if isinstance(kv, QSAKVCache))
        attention.tracker["step"] = None

        def run():
            ids, lengths, positions, slots = meta.unbind()
            attention.seqlen.index_copy_(0, slots.long(), lengths)
            target._whole_graph_forward_body(
                ids[:, None], positions, lengths, positions[:, None].expand(-1, 3).contiguous(),
                buffers["ple"], None, buffers["table"], caches, ple, self.dtype, buffers["logits"], buffers["next"],
            )

        counters = getattr(target, "execution_counters", None)
        if not buffers["warmed"]:
            run()
            buffers["warmed"] = True
        elif "graph" in buffers:
            buffers["graph"].replay()
            if counters is not None:
                counters.whole_graph_replays += 1
                counters.graph_block_replays += len(target.layers)
        else:
            stream = target._get_graph_capture_stream(device)
            current = torch.cuda.current_stream(device)
            stream.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run()
            current.wait_stream(stream)
            graph.replay()
            buffers["graph"] = graph
            if counters is not None:
                counters.whole_graph_captures += 1
                counters.graph_block_captures += len(target.layers)
        for kv in caches:
            kv.advance(1)
        if ple is not None:
            ple.advance(1)
        if counters is not None:
            counters.forward_calls += 1
            counters.tokens_processed += batch
            counters.layers_executed += len(target.layers)
            counters.dense_lm_head_calls += 1
        return buffers["logits"][:, None], buffers["next"]

    @_serialized
    def decode_slots(self, input_ids, past_key_values, seq_lens):
        """Return one greedy token per active cache row, in input order."""
        tokens = self._forward_logits(input_ids, past_key_values, True, seq_lens, greedy=True)
        if not tokens.is_cuda:
            return tokens.flatten().tolist()
        buffers = self.model._slot_buffers
        if buffers is None:
            return tokens.flatten().tolist()
        if "readback" not in buffers:
            with torch.inference_mode(False):
                buffers["readback"] = torch.empty_like(tokens, device="cpu", pin_memory=True)
        host = buffers["readback"]
        host.copy_(tokens, non_blocking=True)
        torch.cuda.current_stream(tokens.device).synchronize()
        return host.flatten().tolist()

    @_serialized
    def forward_logits(self, input_ids: torch.Tensor, past_key_values=None, *, last_only: bool = False, seq_lens=None):
        """Independent slot lengths include the current token. Supply both inputs on the host or device."""
        return self._forward_logits(input_ids, past_key_values, last_only, seq_lens, greedy=False), past_key_values

    def _forward_logits(self, input_ids, past_key_values, last_only, seq_lens, *, greedy):
        if isinstance(past_key_values, dict):
            pkv = past_key_values["caches"]
            ple_state = past_key_values.get("ple_state")
        elif isinstance(past_key_values, KVCacheModel):
            pkv = past_key_values.caches
            ple_state = past_key_values.extra_caches[0] if past_key_values.extra_caches else None
        else:
            pkv = past_key_values
            ple_state = None
        host_ids = None
        slot_positions = None
        if seq_lens is not None and pkv and pkv[0].key.device.type == "cuda":
            device = pkv[0].key.device
            if ple_state is not None and input_ids.device.type == "cpu":
                host_ids = input_ids.tolist()
            input_ids, seq_lens = self._stage_slot_inputs(input_ids, seq_lens, device)
            if self._resident_slots(device, pkv, ple_state):
                logits, tokens = self._run_slot_graph(pkv, ple_state, host_ids)
                return tokens if greedy else logits.clone()
            slot_positions = self.model._slot_buffers["meta"][2]
        out = self.model(
            input_ids,
            host_token_ids=host_ids,
            attention_mask=None,
            dtype=self.dtype,
            past_key_values=pkv,
            input_ids=input_ids,
            seq_lens=seq_lens,
            slot_positions=slot_positions,
            ple_state=ple_state,
        )
        hidden = out[0][:, -1:, :] if last_only else out[0]
        if hasattr(self.model, "lm_head"):
            logits = self.model.lm_head(hidden)
            counters = getattr(self.model, "execution_counters", None)
            if counters is not None:
                counters.dense_lm_head_calls += 1
        else:
            emb = self.model.embed_tokens
            if not getattr(emb, "comfy_cast_weights", False):
                logits = F.linear(hidden, emb.weight.to(hidden), None)
            else:
                with comfy.ops.CastBiasWeightContext(emb, hidden, offloadable=True) as (weight, _bias):
                    logits = F.linear(hidden, weight, None)
        return logits.argmax(-1) if greedy else logits

    def logits(self, x):
        inp = x[:, -1:]
        if hasattr(self.model, "lm_head"):
            out = self.model.lm_head(inp)
            counters = getattr(self.model, "execution_counters", None)
            if counters is not None:
                counters.dense_lm_head_calls += 1
            return out
        return super().logits(x)

    @_serialized
    def generate(
        self,
        embeds=None,
        do_sample=True,
        max_length=256,
        temperature=1.0,
        top_k=50,
        top_p=None,
        min_p=0.0,
        repetition_penalty=1.0,
        seed=42,
        stop_tokens=None,
        initial_tokens=[],
        execution_dtype=None,
        min_tokens=0,
        presence_penalty=0.0,
        initial_input_ids=None,
        position_ids=None,
        deepstack_embeds=None,
        visual_pos_masks=None,
        embeds_info=None,
        model_state=None,
        spec_mode=None,
        dflash2_block_size=None,
        screen_quantized_lm_head=False,
        suffix=False,
        dflash2=None,
        **kwargs,
    ):
        mtp_opt = kwargs.pop("mtp", True)
        if max_length <= 0:
            return []
        device = embeds.device
        if stop_tokens is None:
            stop_tokens = self.model.config.stop_tokens
        stop_tokens_set = set(int(t) for t in stop_tokens) if stop_tokens is not None else set()
        if execution_dtype is None:
            execution_dtype = generate_dtype(device)
        self._last_execution_dtype = execution_dtype
        embeds = embeds.to(execution_dtype)
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)

        repetition_penalty = validate_repetition_penalty(repetition_penalty)
        state = {} if model_state is None else model_state.metadata
        if state:
            self.validate_model_state_compatibility(state, execution_dtype=execution_dtype)
        max_cache_len = self.cache_capacity(state.get("length", 0) + embeds.shape[1] + max_length, state)
        # A rounded 4096-row allocation otherwise selects sparse attention even
        # when every possible token in a standalone request fits the dense budget.
        budget = self.model.config.indexer_budget
        if model_state is None and embeds.shape[1] + max_length <= budget:
            max_cache_len = min(max_cache_len, budget)
        initial_tokens = state.get("penalty_tokens", initial_tokens)
        if do_sample:
            generator = torch.Generator(device=device)
            if seed is not None:
                generator.manual_seed(int(seed))
        else:
            generator = None

        is_greedy = (not do_sample) or (float(temperature) == 0.0)
        if suffix:
            raise ValueError("qwen4_suffix_draft has been removed; use dflash2 or native MTP instead")
        if not is_greedy or embeds.shape[0] != 1:
            dflash2 = None
        if state:
            dflash2 = None
        draft = dflash2
        if draft is None and (spec_mode == "dflash2" or mtp_opt == "dflash2") and is_greedy and embeds.shape[0] == 1 and not state:
            draft = self.dflash2
        adaptive_width = dflash2_block_size is None and kwargs.get("dflash2_adaptive", device.type != "cuda")
        adaptive_width = kwargs.get("dflash2_adaptive_width", adaptive_width)
        if dflash2_block_size is None:
            dflash2_block_size = 8
        if draft is not None and dflash2_block_size not in (4, 6, 8):
            raise ValueError("dflash2_block_size must be 4, 6 or 8")
        mtp_k, mtp_adaptive = self._resolve_mtp_mode(mtp_opt)
        mtp_adaptive = kwargs.get("mtp_adaptive_depth", mtp_adaptive)
        draft_k = mtp_k
        mtp_enabled = bool(
            draft is None
            and self.mtp is not None
            and draft_k > 0
            and embeds.shape[0] == 1
            and not bool(state)
        )
        penalize = penalty_active(repetition_penalty, presence_penalty)
        screen = (
            not do_sample and temperature == 0 and (top_p is None or top_p == 1)
            and min_p == 0 and not penalize and not min_tokens
            and not kwargs.get("logits_processor") and not kwargs.get("logits_processors")
            and embeds.shape[0] == 1 and max_length > 1
        )
        if top_p is None:
            top_p = 0.9
        verify_m = draft_k + 1 if mtp_enabled else 1
        draft_ids_dev = torch.empty(verify_m, device=device, dtype=torch.long) if mtp_enabled else None
        mtp_kv: Optional[QSAKVCache] = (
            self._borrow_mtp_kv_cache(max_cache_len, device, execution_dtype) if mtp_enabled else None
        )

        dynamic_vram = comfy.memory_management.aimdo_enabled and not comfy.model_management.is_device_cpu(device)
        is_ephemeral_state = (
            model_state is None
            or (model_state in comfy.model_management.EPHEMERAL_MODELS and not bool(state))
        )
        persist = self.persist_cuda_graphs or self.model.persist_cuda_graphs
        banks = self._slab_banks() if dynamic_vram else []
        reuse_blocks = bool(banks and persist and self.model.enable_block_cuda_graphs
                            and not comfy.model_management.args.disable_cuda_graphs
                            and max_cache_len <= self.model.config.indexer_budget)
        use_pooled_kv = (
            (not dynamic_vram or reuse_blocks)
            and device.type == "cuda"
            and embeds.shape[0] == 1
            and is_ephemeral_state
            and not bool(state)
        )

        if use_pooled_kv:
            kv_mode = str(getattr(self.model.config, "kv_cache_mode", "bf16"))
            cache = self.model._borrow_resident_kv_cache(
                embeds.shape[0], max_cache_len, device, execution_dtype, kv_mode=kv_mode
            )
            past_key_values = cache.caches
            ple_state = cache.extra_caches[0] if (self.model.config.ple_layer_idx >= 0 and cache.extra_caches) else None
        else:
            cache = self.init_kv_cache(embeds.shape[0], max_cache_len, device, execution_dtype)
            if isinstance(cache, KVCacheModel):
                if model_state is not None:
                    cache = cache.load(model_state, device)
                else:
                    # Standalone generate(..., model_state=None): realize meta cache tensors on target device.
                    with torch.inference_mode(False), torch.no_grad():
                        cache.to_empty(device=device)
                        for p in cache.parameters():
                            p.zero_()
                self.restore_generation_state(state, cache, generator)
                past_key_values = cache.caches
                ple_state = cache.extra_caches[0] if (self.model.config.ple_layer_idx >= 0 and cache.extra_caches) else None
            else:
                past_key_values = cache
                ple_state = None

        generated_token_ids: list[int] = []
        pbar = comfy.utils.ProgressBar(max_length)
        next_pos = int(position_ids[..., -1].max()) + 1 if position_ids is not None else None
        decode_tokens = torch.empty((embeds.shape[0], 1), dtype=torch.long, device=device)
        penalty_mask = None
        last_host_token_id: Optional[int] = None
        anchor_hc: Optional[torch.Tensor] = None
        counters = getattr(self.model, "execution_counters", None)

        whole_graph_stack: Optional[contextlib.ExitStack] = None
        whole_graph_sig: Optional[tuple[Any, ...]] = None
        whole_graph_kv_cap = max_cache_len
        whole_graph_checked = False
        pending_graph_out: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

        draft_width = dflash2_block_size
        draft_tail = None
        draft_tails = {}
        pending_host_draft = None
        pending_draft = None
        pending_mtp = None
        readback = None
        if draft is not None or mtp_enabled or suffix:
            readback = torch.empty(16, dtype=torch.long, device="cpu", pin_memory=device.type == "cuda")
        mtp_active = mtp_enabled
        policy = width_policy = None
        if mtp_enabled and mtp_adaptive:
            policy = _SpeculativeWidthPolicy((0, *range(mtp_k, 0, -1)))
        if draft is not None and adaptive_width:
            # Finish calibration at six so either adjacent width can reuse the draft.
            widths = (8, 4, 6) if draft_width == 8 else tuple(range(draft_width, 3, -2))
            width_policy = _SpeculativeWidthPolicy(widths)

        pipeline = (device.type == "cuda" and ple_state is not None and is_greedy
                    and not penalize and not suffix and policy is None and readback is not None)

        def _exit_whole_graph_stack() -> None:
            nonlocal whole_graph_stack, whole_graph_sig, pending_graph_out
            if pending_graph_out is not None and device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
                pending_graph_out = None
            if whole_graph_stack is not None:
                whole_graph_stack.close()
                whole_graph_stack = None
            whole_graph_sig = None

        try:
            reserve = self._reserve_slab_weights(banks, device) if banks else contextlib.nullcontext()
            with reserve, tqdm(total=max_length, desc="Generating tokens") as tbar:
                # Step 0: Prefill
                if mtp_enabled:
                    x, res_hc_prefill, past_key_values = self.prefill(
                        embeds,
                        past_key_values,
                        position_ids=position_ids,
                        input_ids=initial_input_ids,
                        ple_state=ple_state,
                        embeds_info=embeds_info,
                        return_hc_hidden=True,
                    )
                    if embeds.shape[1] > 1 and mtp_kv is not None and res_hc_prefill is not None:
                        if position_ids is not None:
                            mtp_pos = (
                                position_ids[:, :, 1:]
                                if position_ids.ndim == 3
                                else position_ids[:, 1:]
                            )
                        else:
                            mtp_pos = torch.arange(1, embeds.shape[1], device=device, dtype=torch.long).unsqueeze(0)
                        mtp_freqs = self.model.compute_freqs_cis(mtp_pos, device)
                        self.mtp(
                            embeds[:, 1:, :],
                            res_hc_prefill[:, :-1, :, :],
                            mtp_freqs,
                            past_key_value=mtp_kv,
                            position_ids=mtp_pos,
                        )
                    anchor_hc = res_hc_prefill[:, -1:, :, :].contiguous() if res_hc_prefill is not None else None
                    del res_hc_prefill
                else:
                    taps = draft.tap_buffers(embeds.shape[1], device, execution_dtype) if draft else None
                    x, _, past_key_values = self.prefill(
                        embeds,
                        past_key_values,
                        position_ids=position_ids,
                        input_ids=initial_input_ids,
                        ple_state=ple_state,
                        embeds_info=embeds_info,
                        tap_outs=taps,
                    )
                    if draft is not None:
                        draft_cache = draft.new_cache(device, execution_dtype)
                        draft.append_context(draft_cache, taps, max(0, embeds.shape[1] - draft.config.sliding_window))
                        del taps

                logits = self.logits(x)[:, -1]
                if penalty_mask is None and penalize:
                    penalty_mask = torch.zeros((logits.shape[-1],), dtype=torch.bool, device=device)
                    if len(initial_tokens) > 0:
                        penalty_mask.index_fill_(0, torch.tensor(initial_tokens, device=device), True)
                next_token = self.sample_token(
                    logits,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    repetition_penalty,
                    [],
                    generator,
                    do_sample=do_sample,
                    presence_penalty=presence_penalty,
                    penalty_mask=penalty_mask,
                )
                decode_tokens.copy_(next_token)
                if penalty_mask is not None:
                    penalty_mask.index_fill_(0, decode_tokens[0], True)
                del next_token, logits, x, embeds, position_ids
                model_vbar = getattr(self, "dynamic_vbars", {}).get(device)
                if model_vbar is None and hasattr(self.model.embed_tokens, "_v"):
                    model_vbar = self.model.embed_tokens._v[0]
                if model_vbar is not None:
                    comfy.model_management.reset_cast_buffers()
                    model_vbar.set_watermark(model_vbar.max_size)
                self._configure_screening(
                    device, execution_dtype, screen, allow_quantized=screen_quantized_lm_head,
                )
                if pipeline:
                    # Read the first proposals with the prefill token.
                    initial = decode_tokens[0]
                    start = int(past_key_values[0].index)
                    if draft is not None and max_length > draft_width:
                        pending_draft = draft.draft(decode_tokens, draft_width, draft_cache, start, self.model)
                        initial = torch.cat((initial, pending_draft[0]))
                    elif (mtp_enabled and anchor_hc is not None and max_length >= 3
                          and start + verify_m <= max_cache_len and mtp_kv.index + verify_m <= mtp_kv.capacity):
                        with self._mtp_tail(anchor_hc, mtp_kv) as signature:
                            if signature is not None:
                                _, pending_mtp, _ = self._run_mtp_graph(
                                    signature, decode_tokens, anchor_hc, next_pos if next_pos is not None else start,
                                    mtp_kv, draft_k, counters,
                                )
                                mtp_kv.index -= draft_k
                                initial = pending_mtp
                    token_id, *proposals = _read_tokens(readback, initial)
                    pending_host_draft = proposals or None
                else:
                    token_id = int(decode_tokens[0].item())
                last_host_token_id = token_id
                generated_token_ids.append(token_id)
                report_generated_tokens(generated_token_ids)
                if suffix:
                    suffix.extend([token_id])
                pbar.update(1)
                tbar.update(1)
                if (
                    ple_state is not None
                    and self.model.config.ple_layer_idx >= 0
                    and (draft is not None or mtp_enabled or suffix is not None)
                ):
                    ple = self.model.layers[self.model.config.ple_layer_idx].ple
                    ple.start_gpu_cache(self.model.config, device, execution_dtype)
                # Decode loop (step >= 1)
                while len(generated_token_ids) < max_length and token_id not in stop_tokens_set:
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    past_len = int(past_key_values[0].index) if past_key_values else 0

                    if not whole_graph_checked and decode_tokens.shape[0] == 1:
                        whole_graph_checked = True
                        is_dynamic_vbar = (
                            device in getattr(self, "dynamic_vbars", {})
                            or any(getattr(layer, "_v_block", None) is not None for layer in self.model.layers)
                        )
                        # Check that no KV WritableWeight uses DynamicVRAM cast before opening persistent cast context.
                        kv_all_resident = not dynamic_vram and not is_dynamic_vbar
                        if kv_all_resident and isinstance(cache, KVCacheModel):
                            for kv_item in list(past_key_values) + ([ple_state] if ple_state is not None else []):
                                if kv_item.storage is not None:
                                    for ww in kv_item.storage.values():
                                        if getattr(ww, "comfy_cast_weights", False):
                                            kv_all_resident = False
                                            break
                                if not kv_all_resident:
                                    break
                        if (
                            kv_all_resident
                            and self.model.enable_block_cuda_graphs
                            and self.model.enable_whole_model_cuda_graph
                            and not comfy.model_management.args.disable_cuda_graphs
                            and device.type == "cuda"
                            and execution_dtype == torch.bfloat16
                            and past_len > 0
                        ):
                            stack = contextlib.ExitStack()
                            try:
                                for kv_item in past_key_values:
                                    stack.enter_context(kv_item.cast(device))
                                if ple_state is not None:
                                    stack.enter_context(ple_state.cast(device))
                                sig = self.model._validate_whole_model_graph_eligibility(
                                    device, execution_dtype, past_key_values, ple_state, has_padding_mask=False
                                )
                            except Exception:
                                stack.close()
                                sig = None
                            if sig is not None:
                                whole_graph_stack = stack
                                whole_graph_sig = sig
                                whole_graph_kv_cap = int(sig[4]) if int(sig[4]) > 0 else max_cache_len
                            else:
                                stack.close()
                                if counters is not None and hasattr(counters, "whole_graph_eager_fallbacks"):
                                    counters.whole_graph_eager_fallbacks += 1

                        if (isinstance(draft, Qwen4DFlash2Drafter) and not suffix and not penalize
                                and device.type == "cuda" and self.model.enable_block_cuda_graphs
                                and not comfy.model_management.args.disable_cuda_graphs
                                and (whole_graph_sig is None or draft.graph_safe(device))):
                            # A causal proposal also supplies every shorter prefix. Allow one width
                            # increase without a second draft pass after the acceptance decision.
                            for width in (width_policy.candidates if width_policy else (draft_width,)):
                                proposal_width = min(dflash2_block_size, width + 2) if adaptive_width else width
                                proposals = decode_tokens.new_empty((1, proposal_width - 1))
                                draft_tails[width] = _DFlash2Tail(
                                    draft, draft_cache, self.model, proposals, tuple(stop_tokens_set),
                                )

                    max_graph_past = whole_graph_kv_cap
                    rem_tokens = max_length - len(generated_token_ids)
                    draft_k = mtp_k
                    if policy is not None:
                        depth = policy.choose()
                        if depth is None:
                            mtp_active = False
                            policy = None
                        else:
                            draft_k = depth
                            step_start = time.perf_counter()
                    verify_m = draft_k + 1

                    cand_tokens = None
                    measure = False
                    cur_rope_start = next_pos if next_pos is not None else past_len
                    source = "mtp" if mtp_active else "dflash2" if draft is not None else "decode"
                    calibrating = False
                    from_suffix = False
                    if suffix and pending_graph_out is None:
                        suffix_start = perf_counter()
                        if rem_tokens > suffix.verify_k and past_len > 0:
                            calibrating = suffix.needs_calibration(source)
                            proposal = [token_id] * suffix.verify_k if calibrating else suffix.propose(source)[:suffix.verify_k]
                            if proposal:
                                from_suffix = True
                                draft_k = len(proposal)
                                verify_m = draft_k + 1
                                cand_tokens = [last_host_token_id, *proposal]
                                window = torch.tensor(cand_tokens, device=device)
                                use_verify_graph = whole_graph_sig is not None and past_len + verify_m <= max_graph_past
                                if not use_verify_graph:
                                    _exit_whole_graph_stack()
                    if from_suffix:
                        pending_draft = None
                    elif draft is not None and past_len > 0 and (
                        rem_tokens >= (4 if adaptive_width else draft_width)
                        or (draft_tails and past_len + draft_width <= max_cache_len)
                    ):
                        # Clip emitted tokens at the request limit, keeping the captured width
                        # whenever the cache can hold the entire speculative window.
                        verify_m = draft_width if past_len + draft_width <= max_cache_len and draft_tails else min(
                            draft_width, 2 * (rem_tokens // 2)
                        )
                        if width_policy is not None:
                            step_start = time.perf_counter()
                        draft_tail = draft_tails.get(verify_m)
                        draft_k = verify_m - 1
                        use_verify_graph = whole_graph_sig is not None and past_len + verify_m <= max_graph_past
                        if not use_verify_graph:
                            _exit_whole_graph_stack()
                        if pending_draft is None:
                            pending_draft = draft.draft(decode_tokens, verify_m, draft_cache, past_len, self.model)
                        window = torch.cat((decode_tokens[0], pending_draft[0, :draft_k]))
                        if pending_host_draft is not None:
                            cand_tokens = [last_host_token_id, *pending_host_draft[:draft_k]]
                            pending_host_draft = None
                        else:
                            cand_tokens = _read_tokens(readback, window) if ple_state is not None else window
                        pending_draft = None
                    elif (
                        mtp_active
                        and draft_k > 0
                        and pending_graph_out is None
                        and mtp_kv is not None
                        and anchor_hc is not None
                        and last_host_token_id is not None
                        and rem_tokens >= 2
                        and past_len > 0
                        and (past_len + verify_m) <= max_cache_len
                        and (int(mtp_kv.index) + draft_k + 1) <= mtp_kv.capacity
                    ):
                        use_verify_graph = whole_graph_sig is not None and past_len + verify_m <= max_graph_past
                        measure = policy is not None and (
                            not use_verify_graph or (verify_m, ()) in self.model._whole_verify_graphs
                        )
                        if not use_verify_graph:
                            _exit_whole_graph_stack()
                        mtp_pos_start = int(mtp_kv.index)
                        draft_q_probs: list[torch.Tensor] = []
                        cur_d_hc = anchor_hc
                        draft_pen_mask = (
                            penalty_mask.clone() if (penalize and penalty_mask is not None) else None
                        )
                        if pending_mtp is not None:
                            window = pending_mtp
                            cand_tokens = [last_host_token_id, *pending_host_draft]
                            pending_mtp = pending_host_draft = None
                            mtp_kv.advance(draft_k)
                        else:
                            with self._mtp_tail(anchor_hc, mtp_kv) as signature:
                                if signature is not None and is_greedy and not penalize:
                                    _, window, _ = self._run_mtp_graph(
                                        signature, decode_tokens, anchor_hc, cur_rope_start, mtp_kv, draft_k, counters,
                                    )
                                else:
                                    draft_ids_dev[:1].copy_(decode_tokens.reshape(1))
                                    for k_idx in range(draft_k):
                                        cur_d_tok = draft_ids_dev[k_idx : k_idx + 1].view(1, 1)
                                        d_rope_pos = cur_rope_start + k_idx
                                        if signature is not None:
                                            d_lg, ids, next_hc = self._run_mtp_graph(
                                                signature, cur_d_tok, cur_d_hc, d_rope_pos, mtp_kv, 1, counters,
                                            )
                                            d_argmax = ids[1:]
                                        else:
                                            d_lg, d_argmax, next_hc = self._run_eager_mtp_draft_step(
                                                cur_d_tok,
                                                cur_d_hc,
                                                d_rope_pos,
                                                mtp_kv,
                                                device,
                                                execution_dtype,
                                            )
                                        # Graph replay copies this state into a distinct input
                                        # buffer before writing the next output.
                                        cur_d_hc = next_hc
                                        dst = draft_ids_dev[k_idx + 1 : k_idx + 2]
                                        if is_greedy and not penalize:
                                            dst.copy_(d_argmax.view(1))
                                        elif is_greedy:
                                            lg_adj = torch.where(
                                                draft_pen_mask.unsqueeze(0),
                                                apply_penalty(d_lg, repetition_penalty, presence_penalty),
                                                d_lg,
                                            )
                                            torch.argmax(lg_adj, dim=-1, out=dst)
                                        else:
                                            q_p = self._filtered_full_probs(
                                                d_lg[0], temperature, top_k, top_p, min_p,
                                                repetition_penalty, presence_penalty, draft_pen_mask,
                                            )
                                            draft_q_probs.append(q_p)
                                            dst.copy_(torch.multinomial(q_p, num_samples=1, generator=generator))
                                        if draft_pen_mask is not None:
                                            draft_pen_mask.index_fill_(0, dst, True)

                                    window = draft_ids_dev[:verify_m]
                            cand_tokens = _read_tokens(readback, window) if ple_state is not None else window

                    if cand_tokens is not None:
                        if use_verify_graph:
                            v_logits, v_argmax, v_hc, _, taps, v_commit_fn = self.model._run_whole_verify_graph_step(
                                whole_graph_sig,
                                cand_tokens,
                                past_len,
                                cur_rope_start,
                                past_key_values,
                                ple_state,
                                execution_dtype,
                                whole_graph_kv_cap,
                                counters,
                                tap_layer_indices=draft.config.target_layer_ids if draft else (),
                                draft_tail=draft_tail,
                            )
                        else:
                            taps = draft.tap_buffers(verify_m, device, execution_dtype) if draft else None
                            v_logits, v_argmax, v_hc, v_commit_fn = self.model._run_eager_verify_step(
                                cand_tokens,
                                past_key_values,
                                ple_state,
                                device,
                                execution_dtype,
                                next_pos=cur_rope_start,
                                counters=counters,
                                tap_outs=taps, draft_tail=draft_tail, device_tokens=window,
                            )

                        if is_greedy and penalize:
                            tmp_pen = penalty_mask.clone()
                            predictions = []
                            for j in range(verify_m):
                                if j:
                                    tmp_pen.index_fill_(0, window[j : j + 1], True)
                                lg_j = v_logits[j : j + 1]
                                adjusted = torch.where(
                                    tmp_pen.unsqueeze(0),
                                    apply_penalty(lg_j, repetition_penalty, presence_penalty),
                                    lg_j,
                                )
                                predictions.append(adjusted.argmax(dim=-1))
                            v_argmax = torch.cat(predictions)

                        emitted_this_step: list[int] = []
                        if is_greedy:
                            proposals = None
                            if draft_tail is not None:
                                count = draft_tail.accepted
                                proposals = draft_tail.proposals
                            else:
                                matches = window[1:] == v_argmax[:-1]
                                count = matches.long().cumprod(0).sum().reshape(1) + 1
                                if calibrating:
                                    count.fill_(1)
                                if (pipeline and mtp_active and rem_tokens > 2
                                        and mtp_pos_start + 2 * verify_m - 1 <= mtp_kv.capacity):
                                    pending_mtp = self._draft_after_verify(
                                        window, v_argmax, v_hc, count, mtp_kv, mtp_pos_start, cur_rope_start, counters,
                                    )
                                    if pending_mtp is not None:
                                        proposals = pending_mtp[1:]
                            emitted_this_step, pending_host_draft = _read_speculation(readback, count, v_argmax, proposals)
                        else:
                            if isinstance(cand_tokens, torch.Tensor):
                                cand_tokens = cand_tokens.tolist()
                            draft_tokens = cand_tokens[1:]
                            tmp_pen = (
                                penalty_mask.clone()
                                if (penalize and penalty_mask is not None)
                                else None
                            )
                            all_matched = True
                            for j in range(draft_k):
                                if j > 0 and tmp_pen is not None:
                                    tmp_pen[cand_tokens[j]] = True
                                p_j = self._filtered_full_probs(
                                    v_logits[j],
                                    temperature,
                                    top_k,
                                    top_p,
                                    min_p,
                                    repetition_penalty,
                                    presence_penalty,
                                    tmp_pen,
                                )
                                q_j = draft_q_probs[j]
                                d_tok = draft_tokens[j]
                                p_d = float(p_j[d_tok].item())
                                q_d = float(q_j[d_tok].item())
                                accept_prob = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
                                u = float(torch.rand((1,), device=device, generator=generator).item())
                                if u <= accept_prob:
                                    emitted_this_step.append(d_tok)
                                else:
                                    residual = (p_j - q_j).clamp_min(0.0)
                                    r_sum = float(residual.sum().item())
                                    dist = (residual / r_sum) if r_sum > 1e-8 else p_j
                                    t_fix = int(
                                        torch.multinomial(dist, num_samples=1, generator=generator).item()
                                    )
                                    emitted_this_step.append(t_fix)
                                    all_matched = False
                                    break
                            if all_matched:
                                if tmp_pen is not None:
                                    tmp_pen[cand_tokens[draft_k]] = True
                                p_bonus = self._filtered_full_probs(
                                    v_logits[draft_k],
                                    temperature,
                                    top_k,
                                    top_p,
                                    min_p,
                                    repetition_penalty,
                                    presence_penalty,
                                    tmp_pen,
                                )
                                t_bonus = int(
                                    torch.multinomial(p_bonus, num_samples=1, generator=generator).item()
                                )
                                emitted_this_step.append(t_bonus)

                        step_stopped = False
                        kept_emit: list[int] = []
                        for tok in emitted_this_step:
                            if len(generated_token_ids) + len(kept_emit) >= max_length:
                                step_stopped = True
                                break
                            kept_emit.append(tok)
                            if tok in stop_tokens_set:
                                step_stopped = True
                                break
                        eff_n_acc = len(kept_emit)

                        v_commit_fn(eff_n_acc)
                        del v_commit_fn
                        if eff_n_acc < verify_m:
                            if mtp_active and not from_suffix and counters is not None and hasattr(counters, "mtp_rollbacks"):
                                counters.mtp_rollbacks += 1

                        if draft is not None:
                            if draft_tail is not None:
                                pending_draft = draft_tail.proposals
                            else:
                                committed = {i: rows[:, :eff_n_acc] for i, rows in taps.items()}
                                draft.append_context(draft_cache, committed, past_len)
                            if width_policy is not None and not from_suffix and verify_m == draft_width:
                                width_policy.record(verify_m, eff_n_acc, (time.perf_counter() - step_start) * 1000)
                                draft_width = width_policy.choose(verify_m + 2 if draft_tail is not None else None)
                        elif mtp_active and from_suffix:
                            # Keep the head ready for the first miss, without running its LM head.
                            ids = window[:eff_n_acc].view(1, -1)
                            pos = torch.arange(cur_rope_start, cur_rope_start + eff_n_acc, device=device).unsqueeze(0)
                            hidden = torch.cat((anchor_hc, v_hc[:, :eff_n_acc - 1]), dim=1)
                            self.mtp(self.model.embed_tokens(ids).to(execution_dtype), hidden,
                                     self.model.compute_freqs_cis(pos, device), past_key_value=mtp_kv, position_ids=pos)
                        elif mtp_active:
                            mtp_kv.index = mtp_pos_start + (eff_n_acc if pending_mtp is not None else min(eff_n_acc, draft_k))
                        if mtp_active:
                            anchor_hc = v_hc[:, eff_n_acc - 1 : eff_n_acc, :, :].clone()
                        if mtp_active and pending_mtp is None and not from_suffix and eff_n_acc == verify_m and not step_stopped:
                            sync_kv_pos = int(mtp_kv.index)
                            sync_rope_pos = cur_rope_start + draft_k
                            sync_hc = v_hc[:, draft_k - 1 : draft_k, :, :].contiguous()
                            if sync_kv_pos < mtp_kv.capacity:
                                with self._mtp_tail(sync_hc, mtp_kv) as signature:
                                    if signature is not None:
                                        self._run_mtp_graph(
                                            signature, window[-1:], sync_hc, sync_rope_pos, mtp_kv, 0, counters,
                                        )
                                    else:
                                        self._run_eager_mtp_kv_sync_step(
                                            window[-1:], sync_hc, sync_rope_pos, mtp_kv, device, execution_dtype,
                                        )
                            else:
                                mtp_active = False

                        token_id = kept_emit[-1]
                        last_host_token_id = token_id
                        decode_tokens.fill_(int(token_id))
                        if penalty_mask is not None:
                            for tok in kept_emit:
                                penalty_mask[tok] = True
                        if measure:
                            policy.record(draft_k, eff_n_acc, (time.perf_counter() - step_start) * 1000)
                        if suffix:
                            elapsed = (perf_counter() - suffix_start) * 1000
                            origin = "calibration" if calibrating else "suffix" if from_suffix else source
                            suffix.observe(origin, kept_emit, elapsed, accepted=eff_n_acc - 1)
                        generated_token_ids.extend(kept_emit)
                        report_generated_tokens(generated_token_ids)
                        if next_pos is not None:
                            next_pos += eff_n_acc
                        pbar.update(eff_n_acc)
                        tbar.update(eff_n_acc)

                        if from_suffix:
                            if counters is not None and not calibrating:
                                counters.suffix_steps += 1
                                counters.suffix_draft_tokens += draft_k
                                counters.suffix_accepted_tokens += eff_n_acc - 1
                            if step_stopped:
                                break
                            continue
                        if draft is not None:
                            if counters is not None:
                                counters.dflash2_steps += 1
                                counters.dflash2_draft_tokens += draft_k
                                counters.dflash2_accepted_tokens += eff_n_acc - 1
                            if step_stopped:
                                break
                            continue

                        if counters is not None:
                            if hasattr(counters, "mtp_steps"):
                                counters.mtp_steps += 1
                            if hasattr(counters, "mtp_draft_tokens"):
                                counters.mtp_draft_tokens += draft_k
                            if hasattr(counters, "mtp_accepted_tokens"):
                                counters.mtp_accepted_tokens += max(0, eff_n_acc - 1)

                        if step_stopped:
                            break
                        continue

                    # Path B / C: M=1 Whole-Model CUDA Graph OR Eager Decode
                    baseline = policy is not None and draft_k == 0 and rem_tokens > 1
                    if not baseline:
                        mtp_active = False
                        policy = None
                    measure = baseline and (whole_graph_sig is None or self.model._whole_graph is not None)
                    if pending_graph_out is not None or (
                        whole_graph_sig is not None
                        and last_host_token_id is not None
                        and past_len > 0
                        and past_len < max_graph_past
                    ):
                        if pending_graph_out is not None:
                            static_logits, static_next_tok, next_hc = pending_graph_out
                            pending_graph_out = None
                        else:
                            cur_rope_pos = next_pos if next_pos is not None else past_len
                            static_logits, static_next_tok, next_hc = self.model._run_whole_model_graph_step(
                                whole_graph_sig,
                                last_host_token_id,
                                past_len,
                                past_len + 1,
                                cur_rope_pos,
                                past_key_values,
                                ple_state,
                                execution_dtype,
                                whole_graph_kv_cap,
                                counters,
                            )
                            for kv_item in past_key_values:
                                kv_item.advance(1)
                            if ple_state is not None:
                                ple_state.advance(1)

                        if (not do_sample or temperature == 0.0) and not penalize:
                            token_id = int(static_next_tok[0, 0].item())
                        else:
                            next_token = self.sample_token(
                                static_logits.clone(),
                                temperature,
                                top_k,
                                top_p,
                                min_p,
                                repetition_penalty,
                                [],
                                generator,
                                do_sample=do_sample,
                                presence_penalty=presence_penalty,
                                penalty_mask=penalty_mask,
                            )
                            decode_tokens.copy_(next_token)
                            if penalty_mask is not None:
                                penalty_mask.index_fill_(0, decode_tokens[0], True)
                            token_id = int(decode_tokens[0].item())

                        if suffix:
                            suffix.observe("decode", [token_id], (perf_counter() - suffix_start) * 1000)
                        # Pipeline: launch step+1's captured graph BEFORE report_generated_tokens / pbar / tqdm
                        # so host/WebSocket overhead overlaps completely with GPU execution!
                        next_step_past = int(past_key_values[0].index) if past_key_values else 0
                        if (
                            not baseline
                            and token_id not in stop_tokens_set
                            and (len(generated_token_ids) + 1) < max_length
                            and whole_graph_sig is not None
                            and self.model._whole_graph is not None
                            and next_step_past < max_graph_past
                            and not (suffix and (suffix.needs_calibration("decode") or suffix.propose()))
                        ):
                            if suffix:
                                suffix_start = perf_counter()
                            comfy.model_management.throw_exception_if_processing_interrupted()
                            next_step_rope = (next_pos + 1) if next_pos is not None else next_step_past
                            pending_graph_out = self.model._run_whole_model_graph_step(
                                whole_graph_sig,
                                token_id,
                                next_step_past,
                                next_step_past + 1,
                                next_step_rope,
                                past_key_values,
                                ple_state,
                                execution_dtype,
                                whole_graph_kv_cap,
                                counters,
                            )
                            for kv_item in past_key_values:
                                kv_item.advance(1)
                            if ple_state is not None:
                                ple_state.advance(1)
                    else:
                        # Seamless handoff to eager decode (DynamicVRAM, CPU, LoRA, --disable-cuda-graphs).
                        _exit_whole_graph_stack()
                        if last_host_token_id is not None and decode_tokens.shape[0] == 1:
                            decode_tokens.fill_(int(last_host_token_id))
                        embed = self.model.embed_tokens
                        if (
                            hasattr(embed, "_v")
                            and embed.weight_lowvram_function is None
                            and len(embed.weight_function) == 0
                            and (
                                comfy.ops.vbar_above_watermark(embed)
                                or not _vbar_pages_have_flags(
                                    embed._v[0], set(range(*_vbar_page_range(embed._v))), 1
                                )
                            )
                        ):
                            step_embeds = embed.host_rows(decode_tokens, out_dtype=execution_dtype)
                        else:
                            step_embeds = embed(decode_tokens).to(execution_dtype)
                        current_input_ids = decode_tokens if initial_input_ids is not None else None
                        step_pos_ids = torch.tensor([[next_pos]], device=device) if next_pos is not None else None
                        extra: dict[str, Any] = {}
                        if last_host_token_id is not None:
                            extra["host_token_ids"] = [last_host_token_id]
                        use_tail_graph = (
                            decode_tokens.shape[0] == 1
                            and device.type == "cuda"
                            and self.model.enable_block_cuda_graphs
                            and not comfy.model_management.args.disable_cuda_graphs
                        )
                        tail_out = None
                        if use_tail_graph:
                            greedy_only = (not do_sample or temperature == 0.0) and not penalize
                            fwd_tag, res_hc_out, past_key_values = self.model.forward(
                                None,
                                embeds=step_embeds,
                                attention_mask=None,
                                past_key_values=past_key_values,
                                input_ids=current_input_ids,
                                position_ids=step_pos_ids,
                                ple_state=ple_state,
                                embeds_info=None,
                                skip_final_pre_mix=True,
                                run_fast_tail=not baseline,
                                tail_greedy_only=greedy_only,
                                **extra,
                            )
                            if baseline:
                                next_hc = res_hc_out
                            if fwd_tag == "fast_tail":
                                tail_out = res_hc_out
                            else:
                                tail_ctx = getattr(self.model, "_last_decode_tail_ctx", None)
                                if tail_ctx is not None:
                                    tail_slot, t_shared_key, t_shared = tail_ctx
                                    tail_out = self.model._run_tail_step(
                                        res_hc_out,
                                        greedy_only=greedy_only,
                                        counters=counters,
                                        tail_slot=tail_slot,
                                        shared_key=t_shared_key,
                                        shared=t_shared,
                                    )
                                else:
                                    tail_out = self.model._run_tail_step(
                                        res_hc_out, greedy_only=greedy_only, counters=counters
                                    )
                            if tail_out is None:
                                x, _ = self.model.hyper_connection_mixer.pre_mix(res_hc_out)
                            del res_hc_out
                        else:
                            x, next_hc, past_key_values = self.model.forward(
                                None,
                                return_hc_hidden=baseline,
                                embeds=step_embeds,
                                attention_mask=None,
                                past_key_values=past_key_values,
                                input_ids=current_input_ids,
                                position_ids=step_pos_ids,
                                ple_state=ple_state,
                                embeds_info=None,
                                **extra,
                            )
                        if tail_out is not None and tail_out[1] is not None:
                            decode_tokens.copy_(tail_out[1])
                        elif self.model._screened_head is not None:
                            decode_tokens.copy_(self.model._select_tokens(x[:, -1]))
                        else:
                            logits = tail_out[0].clone() if tail_out is not None else self.logits(x)[:, -1]
                            next_token = self.sample_token(
                                logits,
                                temperature,
                                top_k,
                                top_p,
                                min_p,
                                repetition_penalty,
                                [],
                                generator,
                                do_sample=do_sample,
                                presence_penalty=presence_penalty,
                                penalty_mask=penalty_mask,
                            )
                            decode_tokens.copy_(next_token)
                            del next_token, logits
                        if penalty_mask is not None:
                            penalty_mask.index_fill_(0, decode_tokens[0], True)
                        if tail_out is None:
                            del x
                        del step_embeds, step_pos_ids
                        token_id = int(decode_tokens[0].item())
                        if suffix:
                            suffix.observe("decode", [token_id], (perf_counter() - suffix_start) * 1000)

                    if baseline:
                        # Token extraction above waits for the target. Keep draft cache
                        # maintenance outside the ordinary decode measurement.
                        if measure:
                            policy.record(0, 1, (time.perf_counter() - step_start) * 1000)
                        self._run_eager_mtp_kv_sync_step(
                            last_host_token_id, anchor_hc, next_pos if next_pos is not None else past_len,
                            mtp_kv, device, execution_dtype,
                        )
                        anchor_hc = next_hc.clone()
                        if device.type == "cuda":
                            torch.cuda.current_stream(device).synchronize()
                    last_host_token_id = token_id
                    generated_token_ids.append(token_id)
                    report_generated_tokens(generated_token_ids)
                    if next_pos is not None:
                        next_pos += 1
                    pbar.update(1)
                    tbar.update(1)
                    if token_id in stop_tokens_set:
                        break
        finally:
            _exit_whole_graph_stack()
            comfy.model_prefetch.cleanup_prefetch_queues()
            if self.model.config.ple_layer_idx >= 0:
                self.model.layers[self.model.config.ple_layer_idx].ple.gpu_cache = None
            # The captured draft tail references a request-local context ring.
            if draft is not None and reuse_blocks and use_pooled_kv:
                if self.model._clear_tail_graphs():
                    self.model._finish_graph_eviction()
            elif draft is not None or (device.type == "cuda" and not use_pooled_kv and not dynamic_vram) or not persist:
                self.invalidate_cuda_graphs()

        if isinstance(cache, KVCacheModel) and model_state is not None and not use_pooled_kv:
            self.save_generation_state(
                state,
                cache,
                generated_token_ids,
                generator,
                max_cache_len,
                cache.caches[0].index if next_pos is None else next_pos,
            )
        return generated_token_ids


# ==============================================================================
# Tokenizer (Rust tokenizers with ignore_merges=True) & Chat Templates
# ==============================================================================

def _build_qwen4_fallback_tokenizer() -> PreTrainedTokenizerFast:
    """Build a Rust BPE(ignore_merges=True) tokenizer from bundled qwen35_tokenizer files.

    Qwen 4 uses the exact same 248,044 BPE vocab and regex as Qwen 3.5 with
    ``ignore_merges=True``. Used only when neither embedded ``qwen4_tokenizer_json``
    nor ``comfy/text_encoders/qwen4_tokenizer/tokenizer.json`` is present.
    """
    q35_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "qwen35_tokenizer")
    vocab_path = os.path.join(q35_dir, "vocab.json")
    merges_path = os.path.join(q35_dir, "merges.txt")
    cfg_path = os.path.join(q35_dir, "tokenizer_config.json")
    if not (os.path.exists(vocab_path) and os.path.exists(merges_path) and os.path.exists(cfg_path)):
        raise FileNotFoundError(
            "Qwen 4 tokenizer requires embedded 'qwen4_tokenizer_json' metadata, "
            "'comfy/text_encoders/qwen4_tokenizer/tokenizer.json', or bundled 'qwen35_tokenizer/'."
        )

    logging.info("Qwen4Tokenizer: no qwen4_tokenizer_json or qwen4_tokenizer/tokenizer.json found; building ignore_merges=True BPE tokenizer from qwen35_tokenizer/.")
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    merges = []
    with open(merges_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split(" ")
            if len(parts) == 2:
                merges.append((parts[0], parts[1]))
    with open(cfg_path, "r", encoding="utf-8") as f:
        tcfg = json.load(f)

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(QWEN4_PRETOKENIZE_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()

    added = []
    for _id_str, info in sorted(tcfg.get("added_tokens_decoder", {}).items(), key=lambda kv: int(kv[0])):
        added.append(AddedToken(
            info["content"],
            single_word=info.get("single_word", False),
            lstrip=info.get("lstrip", False),
            rstrip=info.get("rstrip", False),
            normalized=info.get("normalized", False),
            special=info.get("special", False),
        ))
    if added:
        tok.add_tokens(added)

    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        clean_up_tokenization_spaces=False,
    )


class _Qwen4FastTokenizerLoader:
    @staticmethod
    def from_pretrained(tokenizer_path, **kwargs):
        if tokenizer_path and os.path.isfile(tokenizer_path):
            tok = Tokenizer.from_file(tokenizer_path)
            return PreTrainedTokenizerFast(tokenizer_object=tok, clean_up_tokenization_spaces=False)
        if tokenizer_path and os.path.isdir(tokenizer_path):
            for candidate in (
                os.path.join(tokenizer_path, "tokenizer.json"),
                os.path.join(tokenizer_path, "tokenizer-compat", "tokenizer.json"),
            ):
                if os.path.isfile(candidate):
                    tok = Tokenizer.from_file(candidate)
                    return PreTrainedTokenizerFast(tokenizer_object=tok, clean_up_tokenization_spaces=False)
        return _build_qwen4_fallback_tokenizer()


class Qwen4Tokenizer(sd1_clip.SDTokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}, embedding_size=2048, embedding_key="qwen4"):
        tokenizer_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "qwen4_tokenizer")
        # Also accept bare "tokenizer_json" tensor/str if "qwen4_tokenizer_json" is absent
        td = dict(tokenizer_data)
        if f"{embedding_key}_tokenizer_json" not in td and td.get("tokenizer_json") is not None:
            raw = td["tokenizer_json"]
            if torch.is_tensor(raw):
                raw = raw.detach().cpu().numpy().tobytes().decode("utf-8")
            elif isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            td[f"{embedding_key}_tokenizer_json"] = raw

        super().__init__(
            tokenizer_path,
            pad_with_end=False,
            embedding_directory=embedding_directory,
            embedding_size=embedding_size,
            embedding_key=embedding_key,
            tokenizer_class=_Qwen4FastTokenizerLoader,
            has_start_token=False,
            has_end_token=False,
            pad_to_max_length=False,
            max_length=99999999,
            min_length=1,
            tokenizer_data=td,
        )
        vocab = self.tokenizer.get_vocab()
        self._cached_vocab = vocab
        self.pad_token = vocab.get("<|endoftext|>", vocab.get("<|im_end|>", 0))
        keep = {vocab[t] for t in ("<think>", "</think>") if t in vocab}
        special_ids = set(getattr(self.tokenizer, "all_special_ids", ()))
        for tid, added in getattr(self.tokenizer, "added_tokens_decoder", {}).items():
            if getattr(added, "special", False):
                special_ids.add(tid)
        special_ids -= keep
        self._decode_skip_special_ids: frozenset[int] = frozenset(special_ids)

    def decode(self, token_ids, skip_special_tokens=True):
        if skip_special_tokens and self._decode_skip_special_ids:
            skip = self._decode_skip_special_ids
            token_ids = [t for t in token_ids if t not in skip]
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)


VALID_REASONING_EFFORTS = ("xhigh", "high", "low", "off")


class Qwen4ImageTokenizer(sd1_clip.SD1Tokenizer):
    """Qwen 4 multimodal tokenizer with compact ``<think>``, ``reasoning_effort``, and ``<|im_start|>tool``."""

    def __init__(self, embedding_directory=None, tokenizer_data={}, embedding_size=2048, model_type="qwen4"):
        tok_factory = lambda *a, **kw: Qwen4Tokenizer(*a, **kw, embedding_size=embedding_size, embedding_key=model_type)
        super().__init__(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data, name=model_type, tokenizer=tok_factory)
        vocab = getattr(self, self.clip).tokenizer.get_vocab()
        self.image_token_id = vocab.get("<|image_pad|>")
        self.video_token_id = vocab.get("<|video_pad|>")
        self.im_end_token_id = vocab.get("<|im_end|>")
        self.llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        self.llama_template_images = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n"

    def video_embeds(self, frames, fps):
        total = frames.shape[0]
        num_frames = min(max(int(total / fps * 2), 4), 768, total)
        indices = [round(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
        if len(indices) % 2 == 1:
            indices.append(indices[-1])
        height, width = qwen_vl.qwen2vl_video_smart_resize(num_frames, frames.shape[1], frames.shape[2])
        text = ""
        embeds = []
        for i in range(0, len(indices), 2):
            seconds = (indices[i] + indices[i + 1]) / (2 * fps)
            text += f"<{seconds:.1f} seconds><|vision_start|><|video_pad|><|vision_end|>"
            embeds.append({"type": "video", "data": frames[indices[i:i + 2]], "size": (height, width), "original_type": "video"})
        return text, embeds

    @staticmethod
    def format_tool_turn(content: str) -> str:
        return f"<|im_start|>tool\n{content}\n<|im_end|>\n"

    @staticmethod
    def resolve_reasoning_effort(thinking: bool, reasoning_effort: Optional[str]) -> str:
        if reasoning_effort is None or reasoning_effort == "default":
            return "high" if thinking else "off"
        if reasoning_effort not in VALID_REASONING_EFFORTS:
            raise ValueError(f"Unsupported reasoning_effort={reasoning_effort!r}; expected one of {VALID_REASONING_EFFORTS}")
        return reasoning_effort

    def tokenize_with_weights(
        self,
        text,
        return_word_ids=False,
        llama_template=None,
        images=[],
        videos=[],
        prevent_empty_text=False,
        thinking=False,
        reasoning_effort="default",
        system_prompt="",
        is_continuation=False,
        **kwargs,
    ):
        audio = kwargs.get("audio", None)
        audios = kwargs.get("audios", [])
        if audio is not None or (audios and len(audios) > 0):
            raise ValueError("Qwen4 does not support audio inputs.")
        image = kwargs.get("image", None)
        if image is not None and len(images) == 0:
            images = [image[i:i + 1] for i in range(image.shape[0])]
        video = kwargs.get("video", None)
        if video is not None and len(videos) == 0:
            videos = [video]
        video_text = ""
        video_embeds = []
        for v in videos:
            t, e = self.video_embeds(v, kwargs.get("fps", 24))
            video_text += t
            video_embeds += e

        if prevent_empty_text and text == "":
            text = " "

        vision_block = "<|vision_start|><|image_pad|><|vision_end|>"
        if text.startswith("<|im_start|>"):
            llama_text = text
        elif kwargs.get("skip_template", False):
            image_prefix = "" if "<|image_pad|>" in text else vision_block * len(images)
            video_prefix = "" if "<|video_pad|>" in text else video_text
            llama_text = image_prefix + video_prefix + text
        else:
            if llama_template is not None:
                template = llama_template
            elif len(images) == 0 and len(video_embeds) == 0:
                template = self.llama_template
            else:
                template = self.llama_template_images
                template = template.replace(vision_block, vision_block * len(images) + video_text, 1)
            llama_text = template.format(text)
            if llama_template is None:
                effort = self.resolve_reasoning_effort(thinking, reasoning_effort)
                if not is_continuation:
                    sys_content = f"Reasoning effort is set to {effort}."
                    if system_prompt:
                        sys_content = f"{sys_content}\n\n{system_prompt}"
                    llama_text = f"<|im_start|>system\n{sys_content}<|im_end|>\n{llama_text}"
                else:
                    # Emit exact continuation separator: "\n" after EOS <|im_end|>, or "<|im_end|>\n" after truncated turn.
                    pending = kwargs.get("continuation_pending", None)
                    ended_with_im_end = (
                        pending is None
                        or (
                            len(pending) > 0
                            and self.im_end_token_id is not None
                            and int(pending[-1]) == int(self.im_end_token_id)
                        )
                    )
                    sep = "\n" if ended_with_im_end else "<|im_end|>\n"
                    llama_text = f"{sep}{llama_text}"
                # Compact <think> layout (no inner/trailing newlines)
                llama_text += "<think></think>" if effort == "off" else "<think>"

        tokens = super().tokenize_with_weights(llama_text, return_word_ids=return_word_ids, disable_weights=True, **kwargs)
        key_name = next(iter(tokens))
        embed_count = 0
        video_count = 0
        qwen_tokens = tokens[key_name]
        for r in qwen_tokens:
            for i in range(len(r)):
                if isinstance(r[i][0], (int, float)) and self.image_token_id is not None and r[i][0] == self.image_token_id:
                    if len(images) > embed_count:
                        r[i] = ({"type": "image", "data": images[embed_count], "original_type": "image"},) + r[i][1:]
                        embed_count += 1
                elif isinstance(r[i][0], (int, float)) and self.video_token_id is not None and r[i][0] == self.video_token_id:
                    if len(video_embeds) > video_count:
                        r[i] = (video_embeds[video_count],) + r[i][1:]
                        video_count += 1
        return tokens


# ==============================================================================
# ComfyUI Clip / TE Model Wrappers
# ==============================================================================

def _attach_dflash2(transformer, incompatible_keys, *, path, quant):
    transformer.load_dflash2_weights(path, dflash2_quant=quant)


def _cap_slab_budget(banks, device, budget):
    if any(bank.tier_slots is not None for bank in banks):
        ceiling = comfy.ops.resolve_st16_slab_cache_mib(device)
        if ceiling:
            return min(budget, ceiling << 20)
    return budget


# Note: On Windows WDDM, forcing explicit `--expert-slab-mib` / `expert_slab_budget_bytes`
# may hit host-pinned/shared-memory OOM during eager slab prefill when large expert banks
# are pinned on host; auto/no-slab mode avoids this whenever weights fit in VRAM.
def _slab_available_memory(device):
    mm = comfy.model_management
    free = mm.get_free_memory(device)
    reserve = mm.minimum_inference_memory()
    if comfy.memory_management.aimdo_enabled and aimdo_control is not None and aimdo_control.lib is not None:
        # Leave space for graph capture, allocator rounding and inference workspaces.
        extra = int((mm.args.vram_headroom or 0) * (1 << 30))
        reserve = max(reserve, 1792 << 20, aimdo_control.get_simple_vram_headroom() + (512 << 20)) + extra
    return int(free - reserve)


def _auto_expert_slabs(transformer, incompatible_keys, *, device):
    """Size CPU-loaded expert banks before DynamicVRAM assigns any pages."""
    banks = [layer.mlp.experts for layer in transformer.model.layers]
    if not all(
        (bank.tier_slots is not None and bank.gate_up_proj.dyn_bank.st16_slots)
        or (bank.gate_up_proj.nvfp4_bank is not None and bank.down_proj.nvfp4_bank is not None)
        or (bank.gate_up_proj.quant_format == "nvfp4" and bank.down_proj.quant_format == "nvfp4")
        or (
            hasattr(bank.gate_up_proj, "is_grouped_int8_bank")
            and bank.gate_up_proj.is_grouped_int8_bank()
            and bank.down_proj.is_grouped_int8_bank()
        )
        for bank in banks
    ):
        return
    if any(bank.capacity or bank.gate_up_proj.weight.device.type != "cpu" for bank in banks):
        return
    mm = comfy.model_management
    available = _slab_available_memory(device)
    model_bytes = mm.module_size(transformer, exclude_host_only=True)
    if model_bytes <= available:
        return
    # Convert raw ComfyUI NVFP4 expert banks to kernel-ready linear layout on CPU before sizing slabs.
    converted_nvfp4 = False
    for bank in banks:
        for proj in (bank.gate_up_proj, bank.down_proj):
            if proj.quant_format == "nvfp4" and proj.nvfp4_bank is None:
                proj.convert_to_nvfp4_linear_bank(device="cpu")
                converted_nvfp4 = True
    if converted_nvfp4:
        model_bytes = mm.module_size(transformer, exclude_host_only=True)
    specs = [bank.slab_spec() for bank in banks]
    expert_bytes = sum(n * size for n, size in specs)
    budget = _cap_slab_budget(banks, device, available - (model_bytes - expert_bytes))
    if budget >= sum(size for _, size in specs):
        transformer._auto_slab = True
        for bank, slots in zip(banks, _slab_capacities(specs, budget)):
            bank.enable_slab(slots)


class Qwen4ClipModel(sd1_clip.SDClipModel):
    def __init__(self, device="cpu", layer="hidden", layer_idx=-2, dtype=None, attention_mask=True, model_options={}, config_dict={}):
        super().__init__(
            device=device,
            layer=layer,
            layer_idx=layer_idx,
            textmodel_json_config=dict(config_dict),
            dtype=dtype,
            special_tokens={},
            layer_norm_hidden_state=False,
            model_class=Qwen4,
            enable_attention_masks=attention_mask,
            return_attention_masks=attention_mask,
            model_options=model_options,
        )
        self.special_tokens = {"pad": self.transformer.model.config.stop_tokens[0]}
        if model_options.get("dflash2_path") is not None:
            self.transformer.register_load_state_dict_post_hook(
                partial(_attach_dflash2, path=model_options["dflash2_path"], quant=model_options.get("dflash2_quant", "auto"))
            )
        cfg = self.transformer.model.config
        if (cfg.num_experts and cfg.expert_slab_budget_bytes is None and cfg.expert_slab_max_slots is None
                and "COMFY_QWEN4_ST16_CACHE_MIB" not in os.environ):
            load_device = torch.device(model_options.get("load_device") or comfy.model_management.text_encoder_device())
            if load_device.type == "cuda" and not torch.version.hip:
                self.transformer.register_load_state_dict_post_hook(partial(_auto_expert_slabs, device=load_device))
        if "gpu_ple_cache_tokens" in model_options:
            self.transformer.model.config.gpu_ple_cache_tokens = model_options["gpu_ple_cache_tokens"]
        self.transformer.model.graph_block_group_size = model_options.get("graph_block_group_size", 1)
        self.spec_mode = model_options.get("spec_mode")
        self.dflash2_block_size = model_options.get("dflash2_block_size", 8)
        self.adaptive_options = {k: model_options[k] for k in ("dflash2_adaptive_width", "mtp_adaptive_depth") if k in model_options}
        self.screen_quantized_lm_head = model_options.get("screen_quantized_lm_head", False)

    def _expand_token_ids(self, tokens_only, embeds_info, seq_len: int, device) -> torch.Tensor:
        cfg = self.transformer.model.config
        img_id = cfg.ple_image_token_id if cfg.ple_image_token_id is not None else cfg.ple_eos_token_id
        batches = []
        for tokens in tokens_only:
            ids: list[int] = []
            embed_map = {int(info["index"]): int(info["size"]) for info in embeds_info}
            for t in tokens:
                cur_idx = len(ids)
                if cur_idx in embed_map:
                    ids.extend([img_id] * embed_map[cur_idx])
                elif isinstance(t, int):
                    ids.append(t)
                else:
                    raise ValueError(
                        f"Unretained non-token embedding {type(t).__name__} at position {cur_idx} cannot be aligned with PLE IDs."
                    )
            if len(ids) != seq_len:
                raise ValueError(
                    f"PLE expanded token ID length mismatch: built {len(ids)} IDs for embedding sequence length {seq_len}."
                )
            batches.append(ids)
        return torch.tensor(batches, device=device, dtype=torch.long)

    def generate(
        self,
        tokens,
        do_sample,
        max_length,
        temperature,
        top_k,
        top_p,
        min_p,
        repetition_penalty,
        seed,
        presence_penalty=0.0,
        mtp=True,
        execution_dtype=None,
        suffix=False,
        dflash2=None,
    ):
        if isinstance(tokens, dict):
            tokens = next(iter(tokens.values()))
        tokens_only = [[t[0] for t in b] for b in tokens]
        state = self.model_state.metadata if self.model_state is not None else {}
        resume = "pending" in state
        if resume:
            if len(tokens_only) != 1 or any(not isinstance(t, int) for t in tokens_only[0]):
                raise ValueError("Continuing a saved generation supports one text sequence")
            pending = list(state["pending"])
            im_end_id = self.transformer.model.config.ple_eos_token_id
            if (
                pending
                and im_end_id is not None
                and int(pending[-1]) != int(im_end_id)
                and (not tokens_only[0] or int(tokens_only[0][0]) != int(im_end_id))
            ):
                tokens_only[0] = pending + [int(im_end_id)] + tokens_only[0]
            else:
                tokens_only[0] = pending + tokens_only[0]

        embeds, _, _, embeds_info = self.process_tokens(tokens_only, self.execution_device)
        position_ids = qwen_vl.qwen2vl_mrope_position_ids(embeds_info, embeds.shape[1], embeds.device)
        if resume:
            position_ids = torch.arange(state["position"], state["position"] + embeds.shape[1], device=embeds.device).unsqueeze(0)

        initial_input_ids = None
        if self.transformer.model.config.ple_layer_idx >= 0:
            initial_input_ids = self._expand_token_ids(tokens_only, embeds_info, embeds.shape[1], embeds.device)
        if suffix:
            raise ValueError("qwen4_suffix_draft has been removed; use dflash2 or native MTP instead")

        return self.transformer.generate(
            embeds,
            do_sample=do_sample,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            presence_penalty=presence_penalty,
            position_ids=position_ids,
            initial_input_ids=initial_input_ids,
            execution_dtype=execution_dtype,
            mtp=mtp,
            spec_mode=self.spec_mode if mtp else None,
            dflash2_block_size=self.dflash2_block_size,
            screen_quantized_lm_head=self.screen_quantized_lm_head,
            suffix=suffix,
            dflash2=dflash2,
            model_state=self.model_state,
            **self.adaptive_options,
        )


class Qwen4TEModel(sd1_clip.SD1ClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}, config_dict={}):
        clip_model = lambda **kw: Qwen4ClipModel(**kw, config_dict=config_dict)
        super().__init__(device=device, dtype=dtype, name="qwen4", clip_model=clip_model, model_options=model_options)


def tokenizer(hidden_size: int = 2048, config_dict: Optional[dict] = None, model_type: str = "qwen4"):
    emb_size = (config_dict or {}).get("hidden_size", hidden_size)

    class Qwen4ImageTokenizer_(Qwen4ImageTokenizer):
        def __init__(self, embedding_directory=None, tokenizer_data={}):
            super().__init__(
                embedding_directory=embedding_directory,
                tokenizer_data=tokenizer_data,
                embedding_size=emb_size,
                model_type=model_type,
            )

    return Qwen4ImageTokenizer_


def te(
    dtype_llama=None,
    llama_quantization_metadata=None,
    config_dict: Optional[dict] = None,
    tokenizer_json: Optional[str] = None,
):
    cfg = copy.deepcopy(config_dict or {})
    if tokenizer_json is not None:
        vocab = Tokenizer.from_str(tokenizer_json).get_vocab()
        eos = vocab.get("<|im_end|>")
        eot = vocab.get("<|endoftext|>")
        stops = [t for t in (eot, eos) if t is not None]
        if stops:
            cfg["stop_tokens"] = stops
        if eos is not None and "ple_eos_token_id" not in cfg:
            cfg["ple_eos_token_id"] = eos
        if "<|image_pad|>" in vocab and "ple_image_token_id" not in cfg:
            cfg["ple_image_token_id"] = vocab["<|image_pad|>"]

    class Qwen4TEModel_(Qwen4TEModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            if dtype_llama is not None:
                dtype = dtype_llama
            mo = model_options.copy()
            eff_cfg = {**cfg, **mo.get("qwen4_model_config", {})}
            for key in ("expert_slab_budget_bytes", "expert_slab_max_slots"):
                if key in mo:
                    eff_cfg[key] = mo[key]
            mo["qwen4_model_config"] = eff_cfg
            if llama_quantization_metadata is not None:
                mo["quantization_metadata"] = llama_quantization_metadata
            # Force mixed_precision_ops even for unquantized checkpoints so ops.MoEExperts is always available.
            if "custom_operations" not in mo:
                compute_dt = dtype if dtype is not None else torch.bfloat16
                mo["custom_operations"] = comfy.ops.mixed_precision_ops(
                    mo.get("quantization_metadata") or {}, compute_dt, full_precision_mm=True
                )
            super().__init__(device=device, dtype=dtype, model_options=mo, config_dict=eff_cfg)

    return Qwen4TEModel_


# ==============================================================================
# Qwen4 Execution Counters, Bank Validator & Execution Adapter
# ==============================================================================


@dataclass
class Qwen4ExecutionCounters:
    """Live backend-attributed operator and layer execution counters recorded on real Qwen4 passes."""

    forward_calls: int = 0
    layers_executed: int = 0
    gdn_layers_executed: int = 0
    qsa_layers_executed: int = 0
    moe_layers_executed: int = 0
    expert_slab_hits: int = 0
    expert_slab_misses: int = 0
    expert_slab_evictions: int = 0
    expert_slab_bytes_transferred: int = 0
    two_tier_grouped_calls: int = 0
    nvfp4_moe_dispatches: int = 0
    nvfp4_moe_grouped_cuda_calls: int = 0
    nvfp4_moe_eager_fallback_calls: int = 0
    dense_bmm_moe_calls: int = 0
    eager_moe_dispatches: int = 0
    dense_lm_head_calls: int = 0
    tokens_processed: int = 0
    nvfp4_boundary_conversions: int = 0
    w8a8_g32_calls: int = 0
    w8a8_g32_cuda_calls: int = 0
    w8a8_g32_cpu_calls: int = 0
    w8a8_g32_pytorch_fallback_calls: int = 0
    w8a8_imma_prefill_calls: int = 0
    device_route_compact_calls: int = 0
    device_route_cuda_calls: int = 0
    device_route_cpu_calls: int = 0
    g32_shared_act_quant_saves: int = 0
    gdn_fused_decode_cuda_calls: int = 0
    gdn_eager_decode_calls: int = 0
    graph_block_captures: int = 0
    graph_block_replays: int = 0
    graph_block_eager_fallbacks: int = 0
    tail_graph_captures: int = 0
    tail_graph_replays: int = 0
    whole_graph_captures: int = 0
    whole_graph_replays: int = 0
    whole_graph_eager_fallbacks: int = 0
    suffix_steps: int = 0
    suffix_draft_tokens: int = 0
    suffix_accepted_tokens: int = 0
    dflash2_steps: int = 0
    dflash2_draft_tokens: int = 0
    dflash2_accepted_tokens: int = 0
    mtp_steps: int = 0
    mtp_draft_tokens: int = 0
    mtp_accepted_tokens: int = 0
    mtp_rollbacks: int = 0
    mtp_draft_graph_captures: int = 0
    mtp_draft_graph_replays: int = 0
    moe_prefetch_spine_launches: int = 0
    moe_prefetch_tail_launches: int = 0
    streaming_vbars_suppressed: int = 0

    def reset(self) -> None:
        for fname in self.__dataclass_fields__:
            setattr(self, fname, 0)

    def as_dict(self) -> dict[str, int]:
        return {fname: int(getattr(self, fname)) for fname in self.__dataclass_fields__}

    def snapshot_with_prefetch(
        self, device: Optional[Any] = None, *, include_kitchen: bool = True, sync: bool = True
    ) -> dict[str, Any]:
        """Return combined Qwen4 execution counters + model_prefetch graph/ring stats."""
        return {
            "qwen4": self.as_dict(),
            "moe_prefetch_mode": resolve_moe_prefetch_mode(),
            "graph_stats": comfy.model_prefetch.get_graph_stats(),
            "prefetch_ring_stats": comfy.model_prefetch.get_prefetch_ring_stats(
                device=device, include_kitchen=include_kitchen, sync=sync
            ),
        }


def attach_qwen4_execution_counters(model: Any) -> Qwen4ExecutionCounters:
    """Attach a shared :class:`Qwen4ExecutionCounters` instance to a Qwen4 transformer or CLIP wrapper."""
    transformer = model
    if hasattr(transformer, "cond_stage_model"):
        transformer = transformer.cond_stage_model
    if hasattr(transformer, "qwen4"):
        transformer = transformer.qwen4
    if hasattr(transformer, "transformer"):
        transformer = transformer.transformer
    if hasattr(transformer, "model") and isinstance(transformer.model, Qwen4Transformer):
        transformer = transformer.model
    counters = getattr(transformer, "execution_counters", None)
    if counters is None:
        counters = Qwen4ExecutionCounters()
        transformer.execution_counters = counters
    for layer in getattr(transformer, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, Qwen4SparseMoe):
            mlp._exec_counters = counters
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, Qwen4Attention):
            attn._exec_counters = counters
        lin_attn = getattr(layer, "linear_attn", None)
        if isinstance(lin_attn, Qwen4GatedDeltaNet):
            lin_attn._exec_counters = counters
    if hasattr(transformer, "modules"):
        for mod in transformer.modules():
            adp = getattr(mod, "_dp4a_adapter", None)
            if isinstance(adp, comfy.ops.Dp4aInt8LinearAdapter):
                adp._exec_counters = counters
    return counters


def validate_qwen4_moe_banks(model: Any, *, require_all_populated: bool = True) -> dict[str, Any]:
    """Validate that every MoE expert projection bank in a loaded Qwen4 model is populated."""
    transformer = model
    if hasattr(transformer, "cond_stage_model"):
        transformer = transformer.cond_stage_model
    if hasattr(transformer, "qwen4"):
        transformer = transformer.qwen4
    if hasattr(transformer, "transformer"):
        transformer = transformer.transformer
    if hasattr(transformer, "model") and isinstance(transformer.model, Qwen4Transformer):
        transformer = transformer.model

    total_banks = 0
    populated_banks = 0
    empty_banks: list[str] = []
    nvfp4_linear_banks = 0
    nvfp4_comfy_banks = 0
    w4_expert_total = 0
    formats: dict[str, int] = {}

    for li, layer in enumerate(getattr(transformer, "layers", ())):
        mlp = getattr(layer, "mlp", None)
        if not isinstance(mlp, Qwen4SparseMoe):
            continue
        for proj_name in ("gate_up_proj", "down_proj"):
            proj = getattr(mlp.experts, proj_name)
            total_banks += 1
            fmt = str(getattr(proj, "quant_format", None) or "dense")
            formats[fmt] = formats.get(fmt, 0) + 1
            nvfp4_bank = getattr(proj, "nvfp4_bank", None)
            if proj.weight is None and nvfp4_bank is None:
                empty_banks.append(f"layers.{li}.mlp.experts.{proj_name}")
            else:
                populated_banks += 1
                if getattr(proj, "dyn_bank", None) is not None:
                    if proj_name == "gate_up_proj":
                        w4_expert_total += len(proj.dyn_bank.w4_slots)
                elif nvfp4_bank is not None:
                    nvfp4_linear_banks += 1
                    if proj_name == "gate_up_proj":
                        w4_expert_total += nvfp4_bank.num_experts
                elif fmt == "nvfp4":
                    nvfp4_comfy_banks += 1

    if require_all_populated and empty_banks:
        raise ValueError(
            f"Qwen4 MoE bank validation failed: {len(empty_banks)}/{total_banks} projections have weight=None "
            f"(first 5: {empty_banks[:5]})"
        )
    return {
        "total_banks": total_banks,
        "populated_banks": populated_banks,
        "empty_banks": empty_banks,
        "nvfp4_linear_banks": nvfp4_linear_banks,
        "nvfp4_comfy_banks": nvfp4_comfy_banks,
        "w4_experts": w4_expert_total,
        "formats": formats,
    }


class Qwen4ExecutionAdapter:
    """Execution adapter wiring Qwen4 W4/W8 banks and live operator counters."""

    def __init__(self, qwen4_model: Any) -> None:
        if hasattr(qwen4_model, "cond_stage_model"):
            qwen4_model = qwen4_model.cond_stage_model
        if hasattr(qwen4_model, "qwen4"):
            qwen4_model = qwen4_model.qwen4
        if hasattr(qwen4_model, "transformer"):
            qwen4_model = qwen4_model.transformer
        self.model = qwen4_model
        self.counters = attach_qwen4_execution_counters(qwen4_model)

    def convert_nvfp4_banks_to_linear(self, device: Optional[Any] = None) -> int:
        """Convert ComfyUI NVFP4 expert banks once into kernel-ready low-first / linear layout."""
        converted = 0
        for layer in getattr(self.model.model, "layers", ()):
            mlp = getattr(layer, "mlp", None)
            if not isinstance(mlp, Qwen4SparseMoe):
                continue
            for proj in (mlp.experts.gate_up_proj, mlp.experts.down_proj):
                if getattr(proj, "quant_format", None) == "nvfp4" and getattr(proj, "nvfp4_bank", None) is None:
                    proj.convert_to_nvfp4_linear_bank(device=device)
                    converted += 1
        self.counters.nvfp4_boundary_conversions += converted
        return converted

    def enable_dp4a_int8_adapters(self) -> int:
        """Attach :class:`Dp4aInt8LinearAdapter` to any INT8 linear layers (Group-32 or per-channel)."""
        attached = 0
        for mod in self.model.model.modules():
            if getattr(mod, "_dp4a_adapter", None) is not None:
                mod._dp4a_adapter._exec_counters = self.counters
                attached += 1
                continue
            w = getattr(mod, "weight", None)
            if (
                isinstance(w, comfy.ops.QuantizedTensor)
                and getattr(mod, "quant_format", None) == "int8_tensorwise"
                and w._qdata.ndim == 2
                and w._qdata.dtype == torch.int8
            ):
                adp = comfy.ops.Dp4aInt8LinearAdapter.from_quantized_linear(mod)
                adp._exec_counters = self.counters
                mod._dp4a_adapter = adp
                attached += 1
        return attached
