import copy
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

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
    apply_rope,
    moe_experts_forward,
    precompute_freqs_cis,
)
from .qwen35 import Qwen35VisionModel, QWEN35_VISION_DEFAULTS, apply_partial_rope


QWEN4_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _qwen4_layer_types(n: int, interval: int = 4) -> list[str]:
    return [("full_attention" if (i + 1) % interval == 0 else "linear_attention") for i in range(n)]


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
    indexer_compress_ratio: int = 16
    indexer_budget: int = 2048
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
    # Optional PLE n-gram table (ple_layer_idx < 0 => disabled)
    ple_layer_idx: int = -1
    ngram_size: int = 3
    ple_n_heads: int = 0
    ple_head_dim: int = 0
    ple_conv_kernel_size: int = 4
    ple_shard_sizes: list = field(default_factory=list)
    ple_fp8: bool = False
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

    # 3. Unified FP8 PLE table without comfy_quant descriptor
    for k in list(out.keys()):
        if k.endswith(".ple.ple_embedding.ngram_embedding.weight"):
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
        self.has_inject = has_inject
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

    def pre_mix(self, x: torch.Tensor):
        batch, seq_len, c, d = x.shape
        xn = self.hc_norm(x)
        xn_flat = xn.reshape(batch, seq_len, c * d)
        inv_c = 1.0 / self.hc_count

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

        lo = F.silu(down.float() * inv_c).to(x.dtype)
        gate = self.input_mix_weight_up(lo).view(batch, seq_len, c, d)
        mixed = (xn.float() * torch.sigmoid(gate.float())).mean(dim=2).to(x.dtype)
        return mixed, inject

    def post_combine(self, x: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        w = (2.0 * torch.sigmoid(inject)).to(x.dtype).unsqueeze(-1)
        return x + block_out.unsqueeze(2) * w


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

    def prepare(self, num_tokens):
        pass

    @property
    def conv_state(self):
        return self.key

    @property
    def recurrent_state(self):
        return self.value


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

    def forward(self, x: torch.Tensor, past_key_value: Optional[Qwen4LinearKV] = None, **kwargs):
        batch_size, seq_len, _ = x.shape

        qkvz = self.combined_qkvz.forward(x)
        if qkvz is NotImplemented:
            proj = self.in_proj_qkv(x)
            z = self.in_proj_z(x)
        else:
            proj, z = qkvz.split((self.conv_dim, self.value_dim), dim=-1)

        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        mixed_qkv = proj.transpose(1, 2)  # [B, conv_dim, S]
        hist_len = self.conv_kernel_size - 1

        if past_key_value is not None:
            if past_key_value.index > 0:
                conv_in = torch.cat([past_key_value.conv_state.to(mixed_qkv.dtype), mixed_qkv], dim=-1)
            else:
                conv_in = F.pad(mixed_qkv, (hist_len, 0))
            past_key_value.conv_state.copy_(conv_in[:, :, -hist_len:].to(past_key_value.conv_state.dtype))
            with comfy.ops.CastBiasWeightContext(self.conv1d, conv_in, offloadable=True) as (w_conv, b_conv):
                mixed_qkv = F.silu(F.conv1d(conv_in, w_conv, b_conv, stride=1, padding=0, groups=self.conv_dim))
        else:
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, S, conv_dim]
        query, key, value = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)

        g_decay = -comfy.model_management.cast_to_device(self.A_log, x.device, torch.float32).exp()
        dt_bias = comfy.model_management.cast_to_device(self.dt_bias, x.device, torch.float32)

        beta = b.float().sigmoid()
        g = g_decay * F.softplus(a.float() + dt_bias)

        query = query.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
        key = key.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
        value = value.reshape(batch_size, seq_len, self.num_value_heads, self.value_head_dim)
        if self.num_value_heads != self.num_key_heads:
            rep = self.num_value_heads // self.num_key_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        if seq_len == 1:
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

    def state_tensors(self):
        out = super().state_tensors()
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
    ):
        sdev = device if storage_device is None else storage_device
        key = torch.zeros((batch, kv_heads, capacity, head_dim), device=sdev, dtype=dtype)
        value = torch.zeros_like(key)
        if indexer_head_dim > 0 and compress_ratio > 1:
            k_raw = torch.zeros((batch, capacity, indexer_head_dim), device=sdev, dtype=dtype)
            k_pool = torch.zeros((batch, max(1, capacity // compress_ratio), indexer_head_dim), device=sdev, dtype=dtype)
            pos_raw = torch.zeros((3, capacity), device=sdev, dtype=torch.long)
        else:
            k_raw = k_pool = pos_raw = None
        return cls(key, value, 0, *shared, k_raw=k_raw, k_pool=k_pool, pos_raw=pos_raw, compress_ratio=compress_ratio)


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

    def init_kv_cache(self, batch, capacity, device, dtype, shared, storage_device=None):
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
        )

    def _compute_pool_freqs(self, pool_pos: torch.Tensor, device):
        return precompute_freqs_cis(
            self.rotary_dim,
            pool_pos,
            self.rope_theta,
            rope_dims=self.mrope_section,
            interleaved_mrope=True,
            device=device,
        )

    def _expand_position_ids(self, position_ids: Optional[torch.Tensor], start: int, seq_len: int, device) -> torch.Tensor:
        if position_ids is None:
            pos = torch.arange(start, start + seq_len, device=device, dtype=torch.long)
            return pos.unsqueeze(0).expand(3, seq_len).contiguous()
        if position_ids.shape[0] == 1:
            return position_ids.to(device=device, dtype=torch.long).expand(3, seq_len).contiguous()
        return position_ids[:3].to(device=device, dtype=torch.long).contiguous()

    def _run_attention(self, xq, xk, xv, mask, optimized_attention):
        gqa_kwargs = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
        q, k, v = map(AttentionTensorContainer, (xq, xk, xv))
        return optimized_attention(
            q, k, v, self.num_heads, mask=mask, skip_reshape=True,
            preferred_attention=self.comfy_attention, **gqa_kwargs
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis=None,
        optimized_attention=None,
        past_key_value: Optional[QSAKVCache] = None,
        position_ids: Optional[torch.Tensor] = None,
    ):
        batch_size, seq_length, _ = x.shape

        qkv = self.combined_qkv.forward(x)
        if qkv is NotImplemented:
            qg = self.q_proj(x)
            xk = self.k_proj(x)
            xv = self.v_proj(x)
        else:
            kv_size = self.num_kv_heads * self.head_dim
            qg, xk, xv = qkv.split((self.inner_size * 2, kv_size, kv_size), dim=-1)

        qg = qg.view(batch_size, seq_length, self.num_heads, self.head_dim * 2)
        xq, gate = qg[..., :self.head_dim], qg[..., self.head_dim:]
        gate = gate.reshape(batch_size, seq_length, -1)

        xq = self.q_norm(xq).transpose(1, 2)  # [B, H_q, S, d_h]
        xk = self.k_norm(xk.view(batch_size, seq_length, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        xv = xv.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        xq, xk = apply_partial_rope(xq, xk, freqs_cis, self.rotary_dim)

        start = past_key_value.index if past_key_value is not None else 0
        total_len = start + seq_length
        if past_key_value is not None:
            full_k, full_v = past_key_value.append(xk, xv)
        else:
            full_k, full_v = xk, xv

        use_qsa = (
            self.indexer is not None
            and self.compress_ratio > 1
            and self.indexer_budget >= self.compress_ratio
        )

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
                past_key_value.pos_raw[:, start:total_len] = pos_3d
                k_raw_all = past_key_value.k_raw
                pos_all = past_key_value.pos_raw
                p_start = start // R
                p_end = total_len // R
                if p_end > p_start:
                    raw_blocks = k_raw_all[:, p_start * R : p_end * R].view(batch_size, p_end - p_start, R, idx_dim)
                    k_mean = raw_blocks.float().mean(dim=2).to(x.dtype)
                    k_normed = self.indexer.k_layernorm(k_mean).unsqueeze(1)  # [B, 1, n_new, idx_dim]
                    pool_pos = pos_all[:, p_start * R : p_end * R : R]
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

            # Causal pool visibility: query at rank r sees complete pools p < (r + 1) // R
            ranks = torch.arange(start, total_len, device=x.device)  # [S]
            vis_pools = (ranks + 1) // R  # [S]
            pool_ids = torch.arange(n_pools, device=x.device)  # [n_pools]
            causal_pool = pool_ids.unsqueeze(0) < vis_pools.unsqueeze(1)  # [S, n_pools]
            scores = scores.masked_fill(~causal_pool.unsqueeze(0), float("-inf"))

            n_select = min(n_pools, k_top)
            top_vals, top_idx = torch.topk(scores, k=n_select, dim=-1)  # [B, S, n_select]
            top_valid = torch.isfinite(top_vals)

            if seq_length == 1 and batch_size == 1 and attention_mask is None:
                # Direct sparse K/V gather on single-token decode (attends <= budget + R - 1 keys)
                sel_pools = top_idx[0, 0][top_valid[0, 0]]
                parts = []
                if sel_pools.numel() > 0:
                    pool_tokens = (sel_pools.unsqueeze(1) * R + torch.arange(R, device=x.device)).reshape(-1)
                    parts.append(pool_tokens)
                n_tail = total_len % R
                if n_tail > 0:
                    parts.append(torch.arange(total_len - n_tail, total_len, device=x.device))
                sel_tokens = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                sel_tokens = sel_tokens.sort().values
                k_sel = full_k[:, :, sel_tokens]
                v_sel = full_v[:, :, sel_tokens]
                decode_attn = optimized_attention_for_device(x.device, mask=False, small_input=True)
                output = self._run_attention(xq, k_sel, v_sel, None, decode_attn)
            else:
                # Build boolean keep mask [B, 1, S, total_len]: selected complete pools + incomplete tail
                pool_keep = torch.zeros((batch_size, seq_length, n_pools), dtype=torch.bool, device=x.device)
                pool_keep.scatter_(-1, top_idx, top_valid)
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

        output = output * torch.sigmoid(gate.float()).to(output.dtype)
        return self.o_proj(output), past_key_value


# ==============================================================================
# MoE + Sigmoid-Gated Shared Expert
# ==============================================================================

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
        self.gate = ops.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
        self.experts = Qwen4Experts(config, device=device, dtype=dtype, ops=ops)
        self.shared_expert = MLP(config, device=device, dtype=dtype, ops=ops, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = ops.Linear(config.hidden_size, 1, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, norm=None) -> torch.Tensor:
        batch, seq_len, hidden = x.shape
        flat = x.reshape(-1, hidden)
        router_logits = self.gate(flat).float()
        probs = F.softmax(router_logits, dim=-1)
        topk_weight, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weight = (topk_weight / topk_weight.sum(dim=-1, keepdim=True)).to(flat.dtype)
        routed = self.experts(flat, topk_idx, topk_weight).view(batch, seq_len, hidden)
        shared = torch.sigmoid(self.shared_expert_gate(x).float()).to(x.dtype) * self.shared_expert(x, norm=None)
        return routed + shared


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

    def __init__(self, shard_sizes: list[int], head_dim: int, fp8: bool = False, device=None, dtype=None, ops=None):
        super().__init__()
        self.shard_sizes = list(shard_sizes)
        self.head_dim = head_dim
        self.offsets = np.cumsum([0] + self.shard_sizes[:-1]).tolist() if shard_sizes else []
        self.single_table = len(shard_sizes) <= 1
        if self.single_table:
            total = shard_sizes[0] if shard_sizes else 1
            self.weight_table = ops.Embedding(total, head_dim, device=device, dtype=dtype)
        else:
            shard_dtype = torch.float8_e4m3fn if fp8 else dtype
            for s, rows in enumerate(self.shard_sizes):
                setattr(self, f"shard_{s}", ops.Embedding(rows, head_dim, device=device, dtype=shard_dtype))
            if fp8:
                self.weight_scale = nn.Parameter(torch.ones(1, device=device, dtype=torch.float32), requires_grad=False)
            else:
                self.register_parameter("weight_scale", None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if self.single_table:
            for suffix in ("weight", "weight_scale", "comfy_quant"):
                src = f"{prefix}{suffix}"
                if src in state_dict:
                    state_dict[f"{prefix}weight_table.{suffix}"] = state_dict.pop(src)
        else:
            scale_key = f"{prefix}weight_scale"
            if scale_key in state_dict and state_dict[scale_key].ndim == 0:
                state_dict[scale_key] = state_dict[scale_key].reshape(1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def host_rows(self, indices: torch.Tensor, out_dtype=None) -> torch.Tensor:
        if self.single_table:
            return self.weight_table.host_rows(indices, out_dtype=out_dtype)

        flat_idx = indices.reshape(-1).cpu().numpy()
        target_dtype = out_dtype if out_dtype is not None else torch.float32
        out = torch.empty((flat_idx.size, self.head_dim), device=indices.device, dtype=target_dtype)
        offsets_arr = np.asarray(self.offsets, dtype=np.int64)
        shard_ids = np.searchsorted(offsets_arr, flat_idx, side="right") - 1
        scale = None
        if self.weight_scale is not None:
            scale = comfy.model_management.cast_to_device(self.weight_scale, indices.device, target_dtype)
        for s in np.unique(shard_ids):
            mask = shard_ids == s
            local_idx = torch.from_numpy(flat_idx[mask] - int(offsets_arr[s])).long()
            emb = getattr(self, f"shard_{int(s)}")
            w_dev = emb.weight._qdata.device if isinstance(emb.weight, comfy.ops.QuantizedTensor) else emb.weight.device
            rows = emb.host_rows(local_idx.to(w_dev), out_dtype=target_dtype).to(indices.device)
            if scale is not None:
                rows = rows * scale
            out[torch.from_numpy(mask).to(indices.device)] = rows
        return out.view(*indices.shape, self.head_dim)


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
            config.ple_shard_sizes, config.ple_head_dim, fp8=config.ple_fp8, device=device, dtype=dtype, ops=ops
        )

    def hash_ngrams(self, token_ids: torch.Tensor, prev_tokens: list[int]) -> tuple[torch.Tensor, list[int]]:
        """Compute exact 64-bit unsigned XOR n-gram table row indices on host (numpy.uint64).

        EOS-cut rule (matches llama.cpp qwen4exp.cpp:1330-1365):
        - Current token ``t_0 == eos`` does NOT cut its own predecessors.
        - Walking backwards ``s = 1 .. ngram_size - 1``: as soon as a predecessor is
          missing or equals ``eos_token_id``, ``cut = True`` and all remaining slots
          ``>= s`` are filled with ``eos_token_id``.
        """
        batch, seq_len = token_ids.shape
        ids_cpu = token_ids.detach().cpu().numpy().astype(np.int64)
        mults = self.layer_multipliers.detach().cpu().numpy().astype(np.uint64)
        offsets = self.ngram_heads_offsets.detach().cpu().numpy().astype(np.int64)
        vocabs = self.ngram_heads_vocab_sizes.detach().cpu().numpy().astype(np.uint64)
        eos = int(self.eos_token_id)
        ngram = self.ngram_size
        h_per_ng = self.heads_per_ngram

        rows = np.empty((batch, seq_len, self.n_heads), dtype=np.int64)
        new_hist = list(prev_tokens)

        for b in range(batch):
            hist = list(prev_tokens) if b == 0 else []
            full_seq = hist + ids_cpu[b].tolist()
            hist_len = len(hist)
            for t in range(seq_len):
                pos = hist_len + t
                window = np.empty(ngram, dtype=np.uint64)
                window[0] = np.uint64(full_seq[pos] & 0xFFFFFFFFFFFFFFFF)
                cut = False
                for s in range(1, ngram):
                    if not cut:
                        p = pos - s
                        if p < 0 or full_seq[p] == eos:
                            cut = True
                            window[s] = np.uint64(eos & 0xFFFFFFFFFFFFFFFF)
                        else:
                            window[s] = np.uint64(full_seq[p] & 0xFFFFFFFFFFFFFFFF)
                    else:
                        window[s] = np.uint64(eos & 0xFFFFFFFFFFFFFFFF)

                mixed = np.uint64(0)
                for n in range(1, ngram):
                    if n == 1:
                        mixed = np.uint64(window[0] * mults[0]) ^ np.uint64(window[1] * mults[1])
                    else:
                        mixed = mixed ^ np.uint64(window[n] * mults[n])
                    base_h = (n - 1) * h_per_ng
                    for g in range(h_per_ng):
                        h = base_h + g
                        rows[b, t, h] = int(mixed % vocabs[h]) + int(offsets[h])
            if b == 0:
                keep = ngram - 1
                new_hist = full_seq[-keep:] if keep > 0 else []

        return torch.from_numpy(rows).to(device=token_ids.device, dtype=torch.long), new_hist


class Qwen4PLE(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ngram_size = config.ngram_size
        self.conv_kernel_size = config.ple_conv_kernel_size
        hc_dim = self.hc_count * self.hidden_size
        emb_dim = config.ple_n_heads * config.ple_head_dim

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

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor, ple_state: Optional[PLEState] = None) -> torch.Tensor:
        batch, seq_len, c, d = x.shape
        prev_tokens = ple_state.token_history if (ple_state is not None and ple_state.index > 0) else []
        rows, new_hist = self.ple_embedding.hash_ngrams(token_ids, prev_tokens)
        if ple_state is not None:
            ple_state.token_history = new_hist

        emb = self.ple_embedding.ngram_embedding.host_rows(rows, out_dtype=x.dtype)  # [B, S, H_ple, d_ple]
        emb = emb.reshape(batch, seq_len, -1)

        k = self.norm_key(self.key_proj(emb).view(batch, seq_len, c, d))
        q = self.norm_query(x)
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
            ple_state.conv_state.copy_(padded[:, :, -hist_len:].to(ple_state.conv_state.dtype))
        else:
            padded = F.pad(normed, (hist_len, 0))

        with comfy.ops.CastBiasWeightContext(self.conv1d, padded, offloadable=True) as (w_conv, b_conv):
            conv_out = F.silu(
                F.conv1d(padded, w_conv, b_conv, stride=1, padding=0, dilation=self.ngram_size, groups=c * d)
            )
        conv_out = conv_out.transpose(1, 2).reshape(batch, seq_len, c, d)
        return x + gated + conv_out


# ==============================================================================
# Transformer Block, Backbone, and MTP Head
# ==============================================================================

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
    ):
        if self.ple is not None and input_ids is not None:
            x = self.ple(x, input_ids, ple_state=ple_state)

        attn_in, attn_inject = self.attn_hyper_connection.pre_mix(x)
        if self.layer_type == "linear_attention":
            h, present_key_value = self.linear_attn(attn_in, past_key_value=past_key_value)
        else:
            h, present_key_value = self.self_attn(
                attn_in,
                attention_mask=attention_mask,
                freqs_cis=freqs_cis,
                optimized_attention=optimized_attention,
                past_key_value=past_key_value,
                position_ids=position_ids,
            )
        x = self.attn_hyper_connection.post_combine(x, h, attn_inject)

        mlp_in, mlp_inject = self.mlp_hyper_connection.pre_mix(x)
        ffn_out = self.mlp(mlp_in, norm=None)
        x = self.mlp_hyper_connection.post_combine(x, ffn_out, mlp_inject)
        return x, present_key_value


class Qwen4Transformer(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.config = config
        self.prefetch_dynamic_vbars = True
        self.graph_dynamic_vbar_blocks = False  # MoE host sync + eager sigmoid-GDN decode
        self.vocab_size = config.vocab_size

        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            Qwen4TransformerBlock(config, index=i, device=device, dtype=dtype, ops=ops)
            for i in range(config.num_hidden_layers)
        ])
        self.hyper_connection_mixer = HyperConnection(config, has_inject=False, device=device, dtype=dtype, ops=ops)
        if config.lm_head:
            self.lm_head = ops.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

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
        **kwargs,
    ):
        if embeds is not None:
            h_emb = embeds
        else:
            if input_ids is None and torch.is_tensor(x):
                input_ids = x
            h_emb = self.embed_tokens(x, out_dtype=dtype)

        batch_size, seq_len, hidden = h_emb.shape
        past_len = self.get_past_len(past_key_values) if (past_key_values is not None and len(past_key_values) > 0) else 0
        fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)

        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=h_emb.device).unsqueeze(0)
        freqs_cis = self.compute_freqs_cis(position_ids, h_emb.device)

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

        prefetch_modules = []
        for i, layer in enumerate(self.layers):
            if fixed_kv:
                mods = [layer]
                if past_key_values[i].storage is not None:
                    mods.append(past_key_values[i].storage)
                if layer.has_ple and ple_state is not None and ple_state.storage is not None:
                    mods.append(ple_state.storage)
                prefetch_modules.append(tuple(mods) if len(mods) > 1 else layer)
            else:
                prefetch_modules.append(layer)
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
            prefetch_modules,
            res_hc.device,
            {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars and fixed_kv},
        )

        next_key_values = list(past_key_values) if past_key_values is not None else []
        for i, layer in enumerate(self.layers):
            if all_intermediate is not None and (only_layers is None or i in only_layers):
                collapsed, _ = self.hyper_connection_mixer.pre_mix(res_hc)
                all_intermediate.append(collapsed.unsqueeze(1).clone())

            past_kv = past_key_values[i] if (past_key_values is not None and len(past_key_values) > 0) else None
            layer_ple = ple_state if layer.has_ple else None

            if fixed_kv:
                past_kv.prepare(seq_len)

            def core():
                nonlocal res_hc
                with (past_kv.cast(res_hc.device) if fixed_kv else _nullcontext()), (
                    layer_ple.cast(res_hc.device) if (fixed_kv and layer_ple is not None) else _nullcontext()
                ):
                    out_hc, current_kv = layer(
                        res_hc,
                        attention_mask=mask,
                        freqs_cis=freqs_cis,
                        optimized_attention=optimized_attention,
                        past_key_value=past_kv,
                        position_ids=position_ids,
                        input_ids=input_ids,
                        ple_state=layer_ple,
                    )
                res_hc = out_hc
                if next_key_values:
                    next_key_values[i] = current_kv

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue,
                res_hc.device,
                layer,
                res_hc.dtype,
                core=core,
                enable_graph=False,
                malloc_scope="block",
            )
            if fixed_kv:
                next_key_values[i].advance(seq_len)
                if layer_ple is not None:
                    layer_ple.advance(seq_len)

            if i == intermediate_output:
                intermediate, _ = self.hyper_connection_mixer.pre_mix(res_hc)
                intermediate = intermediate.clone()

        comfy.model_prefetch.prefetch_queue_pop(
            prefetch_queue, res_hc.device, None, malloc_scope="block"
        )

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
        self.hyper_connection_mixer = HyperConnection(config, has_inject=False, device=device, dtype=dtype, ops=ops)

    def forward(self, embeds: torch.Tensor, hidden_hc: torch.Tensor, freqs_cis, past_key_value=None, position_ids=None):
        e_norm = self.pre_fc_norm_embedding(embeds)  # [B, S, d]
        h_norm = self.pre_fc_norm_hidden(hidden_hc)  # [B, S, C, d]
        x = self.fc_embedding(e_norm).unsqueeze(2) + self.fc_hidden(h_norm)
        seq_len = embeds.shape[1]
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

class Qwen4(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict: dict, dtype, device, operations=None, ops=None):
        super().__init__()
        if operations is None:
            operations = ops
        valid_fields = {f.name for f in Qwen4Config.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
        config = Qwen4Config(**filtered)
        self.num_layers = config.num_hidden_layers
        self.model = Qwen4Transformer(config, device=device, dtype=dtype, ops=operations)
        self.mtp = Qwen4MTPHead(config, device=device, dtype=dtype, ops=operations) if config.mtp else None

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

    def get_dynamic_vram__units(self):
        units, last_units = self.model.get_dynamic_vram__units()
        head = self.model.lm_head if hasattr(self.model, "lm_head") else self.model.embed_tokens
        hot = head if self.mtp is None else (head, self.mtp)
        extra_last = list(last_units)
        if hasattr(self.model, "lm_head"):
            extra_last.append(self.model.embed_tokens)
        return [hot, *units], extra_last

    def preprocess_embed(self, embed, device):
        if self.visual is None:
            return None, None
        if embed["type"] == "image":
            image, grid = qwen_vl.process_qwen2vl_images(
                embed["data"], patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
            )
            return self.visual(image.to(device, dtype=torch.float32), grid), grid
        if embed["type"] == "video":
            height, width = embed["size"]
            video, grid = qwen_vl.process_qwen2vl_video(
                embed["data"], height, width, patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
            )
            return self.visual(video.to(device, dtype=torch.float32), grid), grid
        return None, None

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
                        batch, max_cache_len, device, execution_dtype, shared, storage_device="meta"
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

    def create_cache(self, batch_size: int = 1, max_seq_len: int = 256, device=None, dtype=None):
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
                        batch_size, max_seq_len, device, dtype, shared, storage_device=device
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

    def forward_logits(self, input_ids: torch.Tensor, past_key_values=None):
        """Run a forward pass over token IDs and return (logits [B, S, V], past_key_values)."""
        if isinstance(past_key_values, dict):
            pkv = past_key_values["caches"]
            ple_state = past_key_values.get("ple_state")
        elif isinstance(past_key_values, KVCacheModel):
            pkv = past_key_values.caches
            ple_state = past_key_values.extra_caches[0] if past_key_values.extra_caches else None
        else:
            pkv = past_key_values
            ple_state = None
        out = self.model(
            input_ids,
            attention_mask=None,
            dtype=self.dtype,
            past_key_values=pkv,
            input_ids=input_ids,
            ple_state=ple_state,
        )
        hidden = out[0]
        if hasattr(self.model, "lm_head"):
            logits = self.model.lm_head(hidden)
        else:
            emb = self.model.embed_tokens
            if not getattr(emb, "comfy_cast_weights", False):
                logits = F.linear(hidden, emb.weight.to(hidden), None)
            else:
                with comfy.ops.CastBiasWeightContext(emb, hidden, offloadable=True) as (weight, _bias):
                    logits = F.linear(hidden, weight, None)
        return logits, past_key_values

    def generate(
        self,
        embeds=None,
        do_sample=True,
        max_length=256,
        temperature=1.0,
        top_k=50,
        top_p=0.9,
        min_p=0.0,
        repetition_penalty=1.0,
        seed=42,
        stop_tokens=None,
        **kwargs,
    ):
        kwargs.pop("mtp", None)  # Phase 1: eager decode (MTP deferred to Phase 4)
        self._active_ple_state = None
        orig_init = self.init_kv_cache

        def _capture_init(batch, max_cache_len, device, execution_dtype):
            cache = orig_init(batch, max_cache_len, device, execution_dtype)
            self._active_ple_state = cache.extra_caches[0] if (self.model.config.ple_layer_idx >= 0 and len(cache.extra_caches) > 0) else None
            return cache

        # Pass active PLEState into prefill/forward via a thin wrapper
        orig_prefill = self.prefill
        orig_model_forward = self.model.forward

        def _ple_prefill(emb, pkv, position_ids=None, **kw):
            kw.setdefault("ple_state", self._active_ple_state)
            return orig_prefill(emb, pkv, position_ids=position_ids, **kw)

        def _ple_forward(*a, **kw):
            kw.setdefault("ple_state", self._active_ple_state)
            return orig_model_forward(*a, **kw)

        self.init_kv_cache = _capture_init
        self.prefill = _ple_prefill
        self.model.forward = _ple_forward
        try:
            return super().generate(
                embeds=embeds,
                do_sample=do_sample,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
                stop_tokens=stop_tokens,
                **kwargs,
            )
        finally:
            self.init_kv_cache = orig_init
            self.prefill = orig_prefill
            self.model.forward = orig_model_forward
            self._active_ple_state = None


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
        pre_tokenizers.Split(pattern=QWEN4_PRETOKENIZE_REGEX, behavior="isolated", invert=False),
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
        self.pad_token = vocab.get("<|endoftext|>", vocab.get("<|im_end|>", 0))

    def decode(self, token_ids, skip_special_tokens=True):
        if skip_special_tokens:
            vocab = self.tokenizer.get_vocab()
            keep = {vocab[t] for t in ("<think>", "</think>") if t in vocab}
            special_ids = set(getattr(self.tokenizer, "all_special_ids", ()))
            for tid, added in getattr(self.tokenizer, "added_tokens_decoder", {}).items():
                if getattr(added, "special", False):
                    special_ids.add(tid)
            special_ids -= keep
            if special_ids:
                token_ids = [t for t in token_ids if t not in special_ids]
            return self.tokenizer.decode(token_ids, skip_special_tokens=False)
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

    def _expand_token_ids(self, tokens_only, embeds_info, seq_len: int, device) -> torch.Tensor:
        cfg = self.transformer.model.config
        img_id = cfg.ple_image_token_id if cfg.ple_image_token_id is not None else cfg.ple_eos_token_id
        ids = [img_id] * seq_len
        expanded_idx = 0
        embed_map = {info["index"]: info["size"] for info in embeds_info}
        for t in tokens_only[0]:
            if expanded_idx in embed_map:
                expanded_idx += embed_map[expanded_idx]
            elif isinstance(t, int):
                if expanded_idx < seq_len:
                    ids[expanded_idx] = t
                expanded_idx += 1
            else:
                expanded_idx += 1
        return torch.tensor([ids], device=device, dtype=torch.long)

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
    ):
        if isinstance(tokens, dict):
            tokens = next(iter(tokens.values()))
        tokens_only = [[t[0] for t in b] for b in tokens]
        state = self.model_state.metadata if self.model_state is not None else {}
        resume = "pending" in state
        if resume:
            if len(tokens_only) != 1 or any(not isinstance(t, int) for t in tokens_only[0]):
                raise ValueError("Continuing a saved generation supports one text sequence")
            tokens_only[0] = state["pending"] + tokens_only[0]

        embeds, _, _, embeds_info = self.process_tokens(tokens_only, self.execution_device)
        position_ids = qwen_vl.qwen2vl_mrope_position_ids(embeds_info, embeds.shape[1], embeds.device)
        if resume:
            position_ids = torch.arange(state["position"], state["position"] + embeds.shape[1], device=embeds.device).unsqueeze(0)

        initial_input_ids = None
        if self.transformer.model.config.ple_layer_idx >= 0:
            initial_input_ids = self._expand_token_ids(tokens_only, embeds_info, embeds.shape[1], embeds.device)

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
            model_state=self.model_state,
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
            mo["qwen4_model_config"] = {**cfg, **mo.get("qwen4_model_config", {})}
            if llama_quantization_metadata is not None:
                mo["quantization_metadata"] = llama_quantization_metadata
            # Force mixed_precision_ops even for unquantized checkpoints so ops.MoEExperts is always available.
            if "custom_operations" not in mo:
                compute_dt = dtype if dtype is not None else torch.bfloat16
                mo["custom_operations"] = comfy.ops.mixed_precision_ops(
                    mo.get("quantization_metadata") or {}, compute_dt, full_precision_mm=True
                )
            super().__init__(device=device, dtype=dtype, model_options=mo, config_dict=cfg)

    return Qwen4TEModel_
