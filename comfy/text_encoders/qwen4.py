import bisect
import contextlib
import copy
import hashlib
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
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

try:
    import comfy_kitchen
except Exception:
    comfy_kitchen = None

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
        self._hc_fused_cache: Optional[tuple[Any, torch.Tensor, torch.Tensor]] = None

    def _apply(self, fn, recurse=True):
        self._hc_fused_cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self._hc_fused_cache = None
        return super()._load_from_state_dict(state_dict, prefix, *args)

    @staticmethod
    def _is_plain_resident_linear(mod: Optional[nn.Module], device: torch.device) -> bool:
        if mod is None:
            return False
        if getattr(mod, "_v", None) is not None:
            return False
        w = getattr(mod, "weight", None)
        if w is None or isinstance(w, comfy.ops.QuantizedTensor):
            return False
        if w.device != device:
            return False
        if getattr(mod, "_dp4a_adapter", None) is not None:
            return False
        if getattr(mod, "bias", None) is not None:
            return False
        if len(getattr(mod, "weight_function", ())) > 0 or len(getattr(mod, "bias_function", ())) > 0:
            return False
        if getattr(mod, "weight_lowvram_function", None) is not None:
            return False
        return True

    def pre_mix(self, x: torch.Tensor):
        batch, seq_len, c, d = x.shape

        # Fused 2-launch NVRTC Hyper-Connection pre-mix for small-M BF16 CUDA decode/verify (M <= 16).
        if (
            1 <= (batch * seq_len) <= 16
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not x.requires_grad
            and self.hc_norm.weight.device == x.device
            and self.hc_norm.weight.dtype in (torch.bfloat16, torch.float32)
            and self._is_plain_resident_linear(self.input_mix_weight_down, x.device)
            and self._is_plain_resident_linear(self.input_mix_weight_up, x.device)
            and (not self.has_inject or self._is_plain_resident_linear(self.block_inject_weight, x.device))
        ):
            w_dn = self.input_mix_weight_down.weight
            w_up = self.input_mix_weight_up.weight
            w_inj = self.block_inject_weight.weight if self.has_inject else None
            if (
                w_dn.dtype == torch.bfloat16
                and w_up.dtype == torch.bfloat16
                and (w_inj is None or w_inj.dtype == torch.bfloat16)
            ):
                hc_pre_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_hc_pre_mix_bf16", x.device)
                if hc_pre_op is not None:
                    return hc_pre_op(
                        x,
                        self.hc_norm.weight,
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

        lo = F.silu(down.float() * inv_c).to(x.dtype)
        gate = self.input_mix_weight_up(lo).view(batch, seq_len, c, d)
        mixed = (xn.float() * torch.sigmoid(gate.float())).mean(dim=2).to(x.dtype)
        return mixed, inject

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
        self._ba_fused_cache: Optional[tuple[Any, torch.Tensor]] = None

    def _apply(self, fn, recurse=True):
        self._ba_fused_cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self._ba_fused_cache = None
        return super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[Qwen4LinearKV] = None,
        *,
        spec_gdn_backup: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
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
                and 1 <= int(x.shape[0] * x.shape[1]) <= 5
                and (int(x.shape[-1]) % 8) == 0
                and w_ba.dtype == torch.bfloat16
            ):
                bf16_sm_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", x.device)
                if bf16_sm_op is not None:
                    ba = bf16_sm_op(x, w_ba)
            if ba is None:
                ba = F.linear(x, w_ba)
            b, a = ba.split((self.num_value_heads, self.num_value_heads), dim=-1)
        else:
            b = self.in_proj_b(x)
            a = self.in_proj_a(x)

        mixed_qkv = proj.transpose(1, 2)  # [B, conv_dim, S]
        hist_len = self.conv_kernel_size - 1
        counters = getattr(self, "_exec_counters", None)

        # Multi-token speculative verify path (M >= 2) with exact per-step conv + recurrent state snapshots.
        # On CUDA BF16, runs the exact same fused conv1d_step + gdn_decode_f32 kernels as M=1 for bit-exact parity.
        used_spec_step_loop = False
        if (
            spec_gdn_backup is not None
            and seq_len >= 2
            and batch_size == 1
            and past_key_value is not None
            and past_key_value.index > 0
        ):
            backup_conv, backup_rec = spec_gdn_backup
            conv_step_op = None
            gdn_dec_op = None
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and hist_len > 0
                and past_key_value.recurrent_state.dtype == torch.float32
            ):
                conv_step_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_conv1d_step_bf16", x.device)
                gdn_dec_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_decode_f32", x.device)

            if conv_step_op is not None and gdn_dec_op is not None:
                with comfy.ops.CastBiasWeightContext(self.conv1d, mixed_qkv, offloadable=True) as (w_conv, b_conv):
                    if b_conv is None:
                        if (
                            self.A_log.device == x.device
                            and self.dt_bias.device == x.device
                            and self.A_log.dtype == self.dt_bias.dtype
                            and self.A_log.dtype in (torch.float16, torch.bfloat16, torch.float32)
                        ):
                            a_log_t = self.A_log
                            dt_bias_t = self.dt_bias
                        else:
                            a_log_t = comfy.model_management.cast_to_device(self.A_log, x.device, torch.float32)
                            dt_bias_t = comfy.model_management.cast_to_device(self.dt_bias, x.device, torch.float32)
                        core_steps = []
                        for s in range(seq_len):
                            ms = conv_step_op(proj[:, s : s + 1, :], past_key_value.conv_state, w_conv)
                            qs, ks, vs = ms.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
                            qs = qs.reshape(1, 1, self.num_key_heads, self.key_head_dim)
                            ks = ks.reshape(1, 1, self.num_key_heads, self.key_head_dim)
                            vs = vs.reshape(1, 1, self.num_value_heads, self.value_head_dim)
                            cs = gdn_dec_op(
                                qs,
                                ks,
                                vs,
                                a[:, s : s + 1, :],
                                b[:, s : s + 1, :],
                                a_log_t,
                                dt_bias_t,
                                past_key_value.recurrent_state,
                                eps=self.rms_norm_eps,
                                out_dtype=x.dtype,
                            )
                            if s < seq_len - 1:
                                backup_conv[s].copy_(past_key_value.conv_state)
                                backup_rec[s].copy_(past_key_value.recurrent_state)
                            core_steps.append(cs)
                        core_attn_out = torch.cat(core_steps, dim=1)
                        used_spec_step_loop = True
                        if counters is not None and hasattr(counters, "gdn_fused_decode_cuda_calls"):
                            counters.gdn_fused_decode_cuda_calls += seq_len

            if not used_spec_step_loop:
                g_decay = -comfy.model_management.cast_to_device(self.A_log, x.device, torch.float32).exp()
                dt_bias_f = comfy.model_management.cast_to_device(self.dt_bias, x.device, torch.float32)
                beta_all = b.float().sigmoid()
                g_all = g_decay * F.softplus(a.float() + dt_bias_f)
                state = past_key_value.recurrent_state.float()
                core_steps = []
                with comfy.ops.CastBiasWeightContext(self.conv1d, mixed_qkv, offloadable=True) as (w_conv, b_conv):
                    for s in range(seq_len):
                        cur_x = mixed_qkv[:, :, s : s + 1]
                        if hist_len > 0:
                            conv_in = torch.cat([past_key_value.conv_state.to(cur_x.dtype), cur_x], dim=-1)
                            past_key_value.conv_state.copy_(conv_in[:, :, -hist_len:].to(past_key_value.conv_state.dtype))
                        else:
                            conv_in = cur_x
                        ms = F.silu(F.conv1d(conv_in, w_conv, b_conv, stride=1, padding=0, groups=self.conv_dim)).transpose(1, 2)
                        qs, ks, vs = ms.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
                        qs = qs.reshape(batch_size, self.num_key_heads, self.key_head_dim)
                        ks = ks.reshape(batch_size, self.num_key_heads, self.key_head_dim)
                        vs = vs.reshape(batch_size, self.num_value_heads, self.value_head_dim)
                        if self.num_value_heads != self.num_key_heads:
                            rep = self.num_value_heads // self.num_key_heads
                            qs = qs.unsqueeze(2).expand(batch_size, self.num_key_heads, rep, self.key_head_dim).reshape(
                                batch_size, self.num_value_heads, self.key_head_dim
                            )
                            ks = ks.unsqueeze(2).expand(batch_size, self.num_key_heads, rep, self.key_head_dim).reshape(
                                batch_size, self.num_value_heads, self.key_head_dim
                            )
                        q_t = _l2_norm(qs.float(), self.rms_norm_eps) * (self.key_head_dim ** -0.5)
                        k_t = _l2_norm(ks.float(), self.rms_norm_eps)
                        v_t = vs.float()
                        g_t = g_all[:, s].exp()
                        beta_t = beta_all[:, s]
                        state = state * g_t[..., None, None]
                        kv_mem = (state * k_t[..., :, None]).sum(dim=-2)
                        delta = (v_t - kv_mem) * beta_t[..., None]
                        state = state + k_t[..., :, None] * delta[..., None, :]
                        out_t = (state * q_t[..., :, None]).sum(dim=-2)
                        past_key_value.recurrent_state.copy_(state.to(past_key_value.recurrent_state.dtype))
                        if s < seq_len - 1:
                            backup_conv[s].copy_(past_key_value.conv_state)
                            backup_rec[s].copy_(past_key_value.recurrent_state)
                        core_steps.append(out_t.unsqueeze(1).to(x.dtype))
                core_attn_out = torch.cat(core_steps, dim=1)
                used_spec_step_loop = True
                if counters is not None and hasattr(counters, "gdn_eager_decode_calls"):
                    counters.gdn_eager_decode_calls += seq_len

        used_fused_conv = used_spec_step_loop
        if (
            not used_spec_step_loop
            and seq_len == 1
            and batch_size >= 1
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
                    past_key_value.conv_state.copy_(conv_in[:, :, -hist_len:].to(past_key_value.conv_state.dtype))
                else:
                    conv_in = mixed_qkv
                with comfy.ops.CastBiasWeightContext(self.conv1d, conv_in, offloadable=True) as (w_conv, b_conv):
                    mixed_qkv = F.silu(F.conv1d(conv_in, w_conv, b_conv, stride=1, padding=0, groups=self.conv_dim))
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])
            mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, S, conv_dim]

        if not used_spec_step_loop:
            query, key, value = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)

            query = query.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
            key = key.reshape(batch_size, seq_len, self.num_key_heads, self.key_head_dim)
            value = value.reshape(batch_size, seq_len, self.num_value_heads, self.value_head_dim)

        used_fused_gdn = used_spec_step_loop
        if (
            not used_spec_step_loop
            and seq_len == 1
            and batch_size >= 1
            and past_key_value is not None
            and past_key_value.index > 0
            and x.is_cuda
            and past_key_value.recurrent_state.dtype == torch.float32
        ):
            gdn_dec_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_gdn_decode_f32", x.device)
            if gdn_dec_op is not None:
                if (
                    self.A_log.device == x.device
                    and self.dt_bias.device == x.device
                    and self.A_log.dtype == self.dt_bias.dtype
                    and self.A_log.dtype in (torch.float16, torch.bfloat16, torch.float32)
                ):
                    a_log_t = self.A_log
                    dt_bias_t = self.dt_bias
                else:
                    a_log_t = comfy.model_management.cast_to_device(self.A_log, x.device, torch.float32)
                    dt_bias_t = comfy.model_management.cast_to_device(self.dt_bias, x.device, torch.float32)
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
            pos_raw = (
                torch.zeros((batch, 3, capacity), device=sdev, dtype=torch.long)
                if batch > 1
                else torch.zeros((3, capacity), device=sdev, dtype=torch.long)
            )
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
        has_padding_mask: bool = False,
        graph_kv_pos: Optional[torch.Tensor] = None,
        graph_kv_seqlen: Optional[torch.Tensor] = None,
        graph_rope_pos: Optional[torch.Tensor] = None,
        graph_rope_cs: Optional[torch.Tensor] = None,
        graph_kv_arange: Optional[torch.Tensor] = None,
        batched_sparse_seqlens: Optional[list[int]] = None,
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

        # Fused single- or multi-token BF16 decode/verify path (whole-model CUDA-Graph safe):
        # qwen4_qsa_qknorm_rope_kv_bf16 + optional qwen4_qsa_indexer_update_step_bf16 + flash_attention_decode_gqa.
        if (
            graph_kv_pos is not None
            and graph_rope_cs is not None
            and past_key_value is not None
            and seq_length >= 1
            and batch_size == 1
            and not has_padding_mask
            and x.is_cuda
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
                        1 <= seq_length <= 5
                        and (int(x.shape[-1]) % 8) == 0
                        and HyperConnection._is_plain_resident_linear(idx_proj, x.device)
                        and idx_proj.bias is None
                    ):
                        bf16_sm_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", x.device)
                        if bf16_sm_op is not None:
                            qk_idx = bf16_sm_op(x, idx_proj.weight)
                    if qk_idx is None:
                        qk_idx = idx_proj(x)
                    _, k_raw_all = qk_idx.split(
                        (self.indexer.num_heads * self.indexer.head_dim, self.indexer.head_dim), dim=-1
                    )
                use_fa_decode = (
                    graph_kv_seqlen is not None
                    and self.head_dim == 256
                    and comfy_kitchen is not None
                    and comfy_kitchen.flash_attention_decode_gqa_is_available(x.device, x.dtype)
                )
                out_steps = []
                gate_steps = []
                for s in range(seq_length):
                    qg_s = qg if seq_length == 1 else qg[:, s : s + 1, :].contiguous()
                    xk_s = xk if seq_length == 1 else xk[:, s : s + 1, :].contiguous()
                    xv_s = xv if seq_length == 1 else xv[:, s : s + 1, :].contiguous()
                    kv_pos_s = graph_kv_pos if seq_length == 1 else graph_kv_pos[s : s + 1]
                    kv_seqlen_s = (
                        graph_kv_seqlen
                        if (graph_kv_seqlen is None or seq_length == 1)
                        else graph_kv_seqlen[s : s + 1]
                    )
                    rope_cs_s = graph_rope_cs if (seq_length == 1 and graph_rope_cs.ndim == 2) else graph_rope_cs[s]
                    rope_pos_s = (
                        graph_rope_pos
                        if (graph_rope_pos is None or (seq_length == 1 and graph_rope_pos.ndim == 1))
                        else graph_rope_pos[s]
                    )
                    xq, gate = qknorm_rope_kv_op(
                        qg_s,
                        xk_s,
                        xv_s,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        rope_cs_s,
                        past_key_value.key,
                        past_key_value.value,
                        kv_pos_s,
                        num_heads=self.num_heads,
                        num_kv_heads=self.num_kv_heads,
                        head_dim=self.head_dim,
                        rotary_dim=self.rotary_dim,
                        eps=self.q_norm.eps,
                        norm_add_one=bool(self.q_norm.add),
                        q_gate_split=True,
                    )
                    if k_raw_all is not None:
                        k_raw_s = k_raw_all if seq_length == 1 else k_raw_all[:, s : s + 1, :].contiguous()
                        idx_step_op(
                            k_raw_s,
                            past_key_value.k_raw,
                            past_key_value.pos_raw,
                            past_key_value.k_pool,
                            self.indexer.k_layernorm.weight,
                            self._get_rope_inv_freq(x.device),
                            kv_pos_s,
                            rope_pos_s,
                            compress_ratio=self.compress_ratio,
                            mrope_section=tuple(int(sec) for sec in self.mrope_section),
                            mrope_interleaved=True,
                            eps=self.indexer.k_layernorm.eps,
                        )
                    if use_fa_decode:
                        out_s = comfy_kitchen.flash_attention_decode_gqa(
                            xq, past_key_value.key, past_key_value.value, kv_seqlen_s
                        )
                    else:
                        assert graph_kv_arange is not None
                        valid = graph_kv_arange <= kv_pos_s.view(1, 1, 1, 1)
                        neg_inf = torch.finfo(xq.dtype).min / 4
                        g_mask = torch.where(
                            valid,
                            torch.zeros((), dtype=xq.dtype, device=xq.device),
                            torch.full((), neg_inf, dtype=xq.dtype, device=xq.device),
                        )
                        gqa_kwargs = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
                        attn_out = F.scaled_dot_product_attention(
                            xq,
                            past_key_value.key,
                            past_key_value.value,
                            attn_mask=g_mask,
                            **gqa_kwargs,
                        )
                        out_s = attn_out.transpose(1, 2).reshape(1, 1, self.inner_size)
                    if seq_length == 1:
                        return self._gated_o_proj(out_s, gate), past_key_value
                    out_steps.append(out_s)
                    gate_steps.append(gate)
                output = torch.cat(out_steps, dim=1)
                gates = torch.cat(gate_steps, dim=1)
                return self._gated_o_proj(output, gates), past_key_value

        # Batched per-slot decode path (B >= 2, S == 1): 100% CUDA-Graph safe in dense regime
        # (flash_attention_decode_gqa with per-slot kv_lengths) + exact eager sparse QSA handoff > indexer_budget.
        if (
            batch_size > 1
            and seq_length == 1
            and graph_kv_pos is not None
            and graph_kv_seqlen is not None
            and graph_rope_cs is not None
            and past_key_value is not None
            and not has_padding_mask
        ):
            qg_b = qg.view(batch_size, 1, self.num_heads, self.head_dim * 2)
            xq_b, gate_b = qg_b[..., :self.head_dim], qg_b[..., self.head_dim:]
            gate_b = gate_b.reshape(batch_size, 1, -1)
            xq_b = self.q_norm(xq_b).transpose(1, 2)  # [B, H_q, 1, D]
            xk_b = self.k_norm(xk.view(batch_size, 1, self.num_kv_heads, self.head_dim)).transpose(1, 2)
            xv_b = xv.view(batch_size, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

            # Vectorized split-half partial RoPE with per-slot [B, 2, half_rot] cos/sin table
            half_rot = self.rotary_dim // 2
            cos_b = graph_rope_cs[:, 0].view(batch_size, 1, 1, half_rot)
            sin_b = graph_rope_cs[:, 1].view(batch_size, 1, 1, half_rot)
            qf = xq_b[..., :self.rotary_dim].float()
            q1, q2 = qf[..., :half_rot], qf[..., half_rot:]
            xq_rot = torch.cat((q1 * cos_b - q2 * sin_b, q2 * cos_b + q1 * sin_b), dim=-1).to(xq_b.dtype)
            xq_b = torch.cat((xq_rot, xq_b[..., self.rotary_dim:]), dim=-1)
            kf = xk_b[..., :self.rotary_dim].float()
            k1, k2 = kf[..., :half_rot], kf[..., half_rot:]
            xk_rot = torch.cat((k1 * cos_b - k2 * sin_b, k2 * cos_b + k1 * sin_b), dim=-1).to(xk_b.dtype)
            xk_b = torch.cat((xk_rot, xk_b[..., self.rotary_dim:]), dim=-1)

            # In-place per-slot KV scatter (zero sync, CUDA-Graph safe)
            pos_long = graph_kv_pos.to(torch.long)  # [B]
            idx_kv = pos_long.view(batch_size, 1, 1, 1).expand(batch_size, self.num_kv_heads, 1, self.head_dim)
            past_key_value.key.scatter_(2, idx_kv, xk_b.to(past_key_value.key.dtype))
            past_key_value.value.scatter_(2, idx_kv, xv_b.to(past_key_value.value.dtype))

            # Maintain per-slot QSA raw keys & positions for seamless sparse handoff > indexer_budget
            q_idx_raw_b = None
            if use_qsa and past_key_value.k_raw is not None:
                qk_idx_b = self.indexer.index_qk_proj(x)
                q_idx_raw_b, k_raw_new_b = qk_idx_b.split(
                    (self.indexer.num_heads * self.indexer.head_dim, self.indexer.head_dim), dim=-1
                )
                idx_kr = pos_long.view(batch_size, 1, 1).expand(batch_size, 1, self.indexer.head_dim)
                past_key_value.k_raw.scatter_(1, idx_kr, k_raw_new_b.to(past_key_value.k_raw.dtype))
                if graph_rope_pos is not None and past_key_value.pos_raw is not None and past_key_value.pos_raw.ndim == 3:
                    idx_pr = pos_long.view(batch_size, 1, 1).expand(batch_size, 3, 1)
                    past_key_value.pos_raw.scatter_(2, idx_pr, graph_rope_pos.to(torch.long).unsqueeze(-1))

            use_fa_decode_b = (
                x.is_cuda
                and self.head_dim == 256
                and comfy_kitchen is not None
                and comfy_kitchen.flash_attention_decode_gqa_is_available(x.device, x.dtype)
            )
            if batched_sparse_seqlens is None or not use_qsa:
                if use_fa_decode_b:
                    out_b = comfy_kitchen.flash_attention_decode_gqa(
                        xq_b, past_key_value.key, past_key_value.value, graph_kv_seqlen
                    )
                else:
                    assert graph_kv_arange is not None
                    valid_b = graph_kv_arange <= graph_kv_pos.view(batch_size, 1, 1, 1)
                    neg_inf = torch.finfo(xq_b.dtype).min / 4
                    g_mask_b = torch.where(
                        valid_b,
                        torch.zeros((), dtype=xq_b.dtype, device=xq_b.device),
                        torch.full((), neg_inf, dtype=xq_b.dtype, device=xq_b.device),
                    )
                    gqa_kwargs = {"enable_gqa": True} if self.num_heads != self.num_kv_heads else {}
                    attn_out_b = F.scaled_dot_product_attention(
                        xq_b, past_key_value.key, past_key_value.value, attn_mask=g_mask_b, **gqa_kwargs
                    )
                    out_b = attn_out_b.transpose(1, 2).reshape(batch_size, 1, self.inner_size)
                return self._gated_o_proj(out_b, gate_b), past_key_value

            # Eager batched sparse QSA decode (mixed short <= indexer_budget & long > indexer_budget slots)
            R = self.compress_ratio
            k_top = self.indexer_budget // R
            idx_dim = self.indexer.head_dim
            idx_heads = self.indexer.num_heads
            assert q_idx_raw_b is not None and past_key_value.k_raw is not None and past_key_value.k_pool is not None
            q_idx_b = self.indexer.q_layernorm(
                q_idx_raw_b.view(batch_size, 1, idx_heads, idx_dim)
            ).transpose(1, 2)  # [B, H_idx, 1, idx_dim]
            qf_i = q_idx_b[..., :self.rotary_dim].float()
            qi1, qi2 = qf_i[..., :half_rot], qf_i[..., half_rot:]
            qi_rot = torch.cat((qi1 * cos_b - qi2 * sin_b, qi2 * cos_b + qi1 * sin_b), dim=-1).to(q_idx_b.dtype)
            q_idx_b = torch.cat((qi_rot, q_idx_b[..., self.rotary_dim:]), dim=-1)

            decode_attn = optimized_attention_for_device(x.device, mask=False, small_input=True)
            pool_built = getattr(past_key_value, "_batched_pool_built", None)
            if pool_built is None or len(pool_built) < batch_size:
                pool_built = [0] * max(batch_size, int(past_key_value.key.shape[0]))
                past_key_value._batched_pool_built = pool_built

            outs_b: list[torch.Tensor] = []
            for b in range(batch_size):
                L_b = int(batched_sparse_seqlens[b])
                n_pools_b = L_b // R
                if n_pools_b <= k_top:
                    if use_fa_decode_b:
                        o_item = comfy_kitchen.flash_attention_decode_gqa(
                            xq_b[b : b + 1],
                            past_key_value.key[b : b + 1],
                            past_key_value.value[b : b + 1],
                            graph_kv_seqlen[b : b + 1],
                        )
                    else:
                        o_item = self._run_attention(
                            xq_b[b : b + 1],
                            past_key_value.key[b : b + 1, :, :L_b],
                            past_key_value.value[b : b + 1, :, :L_b],
                            None,
                            decode_attn,
                        )
                    outs_b.append(o_item)
                else:
                    p_done = int(pool_built[b])
                    if n_pools_b > p_done:
                        raw_blks = past_key_value.k_raw[b : b + 1, p_done * R : n_pools_b * R].view(
                            1, n_pools_b - p_done, R, idx_dim
                        )
                        k_mean = raw_blks.float().mean(dim=2).to(x.dtype)
                        k_normed = self.indexer.k_layernorm(k_mean).unsqueeze(1)
                        pos_b = (
                            past_key_value.pos_raw[b, :, p_done * R : n_pools_b * R : R]
                            if past_key_value.pos_raw.ndim == 3
                            else past_key_value.pos_raw[:, p_done * R : n_pools_b * R : R]
                        )
                        pool_freqs = self._compute_pool_freqs(pos_b, x.device)
                        k_rot, _ = apply_partial_rope(k_normed, k_normed, pool_freqs, self.rotary_dim)
                        past_key_value.k_pool[b : b + 1, p_done:n_pools_b] = k_rot.squeeze(1).to(
                            past_key_value.k_pool.dtype
                        )
                        pool_built[b] = n_pools_b

                    k_pools_item = past_key_value.k_pool[b : b + 1, :n_pools_b]
                    dots_item = torch.einsum("bhsd,bpd->bhsp", q_idx_b[b : b + 1].float(), k_pools_item.float())
                    scores_item = F.relu(dots_item).sum(dim=1) * (idx_dim ** -0.5)
                    top_vals, top_idx = torch.topk(scores_item, k=k_top, dim=-1)
                    sel_pools = top_idx[0, 0][torch.isfinite(top_vals[0, 0])]
                    parts_t = []
                    if sel_pools.numel() > 0:
                        parts_t.append((sel_pools.unsqueeze(1) * R + torch.arange(R, device=x.device)).reshape(-1))
                    n_tail = L_b % R
                    if n_tail > 0:
                        parts_t.append(torch.arange(L_b - n_tail, L_b, device=x.device))
                    sel_tokens = torch.cat(parts_t, dim=0) if len(parts_t) > 1 else parts_t[0]
                    sel_tokens = sel_tokens.sort().values
                    k_sel = past_key_value.key[b : b + 1, :, sel_tokens]
                    v_sel = past_key_value.value[b : b + 1, :, sel_tokens]
                    outs_b.append(self._run_attention(xq_b[b : b + 1], k_sel, v_sel, None, decode_attn))
            output_b = torch.cat(outs_b, dim=0)  # [B, 1, inner_size]
            return self._gated_o_proj(output_b, gate_b), past_key_value

        qg = qg.view(batch_size, seq_length, self.num_heads, self.head_dim * 2)
        xq, gate = qg[..., :self.head_dim], qg[..., self.head_dim:]
        gate = gate.reshape(batch_size, seq_length, -1)

        xq = self.q_norm(xq).transpose(1, 2)  # [B, H_q, S, d_h]
        xk = self.k_norm(xk.view(batch_size, seq_length, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        xv = xv.view(batch_size, seq_length, self.num_kv_heads, self.head_dim).transpose(1, 2)

        xq, xk = apply_partial_rope(xq, xk, freqs_cis, self.rotary_dim)

        start = past_key_value.index if past_key_value is not None else 0
        total_len = start + seq_length
        # CUDA-Graph-safe single-token decode path using device-side kv_pos tensor.
        if (
            graph_kv_pos is not None
            and graph_kv_arange is not None
            and past_key_value is not None
            and self.indexer is None
            and seq_length == 1
            and batch_size == 1
            and not has_padding_mask
        ):
            past_key_value.key.index_copy_(2, graph_kv_pos, xk.to(past_key_value.key.dtype))
            past_key_value.value.index_copy_(2, graph_kv_pos, xv.to(past_key_value.value.dtype))
            valid = graph_kv_arange <= graph_kv_pos.view(1, 1, 1, 1)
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

        return self._gated_o_proj(output, gate), past_key_value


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
        self._identity_tier_slot_cache: Optional[tuple[str, torch.Tensor]] = None

    def _get_identity_tier_slot(self, device: torch.device) -> torch.Tensor:
        dev_key = str(device)
        cached = self._identity_tier_slot_cache
        if cached is not None and cached[0] == dev_key:
            return cached[1]
        tier_slot = torch.arange(256, dtype=torch.int32, device=device)
        self._identity_tier_slot_cache = (dev_key, tier_slot)
        return tier_slot

    def _forward_shared_expert(self, x: torch.Tensor, counters: Optional[Any]) -> torch.Tensor:
        sh = self.shared_expert
        if not sh.merged_mlp and x.is_cuda and not x.requires_grad:
            shared_gu = comfy.ops.g32_linear_group_forward(x, (sh.gate_proj, sh.up_proj), counters=counters)
            if shared_gu is not None:
                s_gate, s_up = shared_gu
                if (
                    (s_gate.shape[-1] % 32) == 0
                    and comfy.ops.is_g32_prequant_eligible(sh.down_proj, x.device)
                ):
                    swiglu_q_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_swiglu_quant_g32_i8", x.device)
                    if swiglu_q_op is not None:
                        mid_i8x4, mid_sc = swiglu_q_op(s_gate, s_up)
                        out = comfy.ops.g32_linear_prequant_forward(
                            sh.down_proj, mid_i8x4, mid_sc, tuple(x.shape[:-1]), x.dtype, counters=counters
                        )
                        if out is not None:
                            return out
                return sh.down_proj(sh.activation(s_gate) * s_up)
        return sh(x, norm=None)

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
        out_per_slot = down_out.index_select(0, flat_row_idx).view(m, 8, hidden)
        return (out_per_slot.float() * topk_weights.unsqueeze(-1)).sum(dim=1).to(out_dtype), False

    def _forward_routed_device_compact(
        self,
        flat: torch.Tensor,
        router_logits: torch.Tensor,
        route_op: Any,
        counters: Optional[Any],
        shared_out_flat: Optional[torch.Tensor] = None,
        shared_gate_flat: Optional[torch.Tensor] = None,
        route_topk8_op: Optional[Any] = None,
    ) -> tuple[torch.Tensor, str, bool]:
        m, hidden = int(flat.shape[0]), int(flat.shape[1])
        if m == 0:
            return torch.empty_like(flat), "empty", False

        tier_slot = self._get_identity_tier_slot(flat.device)
        cap_w4 = min(256, m * 8)

        gu_proj = self.experts.gate_up_proj
        dn_proj = self.experts.down_proj
        gu_nvfp4 = getattr(gu_proj, "nvfp4_bank", None)
        dn_nvfp4 = getattr(dn_proj, "nvfp4_bank", None)

        topk_idx: Optional[torch.Tensor] = None
        if route_topk8_op is not None and gu_nvfp4 is not None and dn_nvfp4 is not None:
            topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx = route_topk8_op(
                router_logits.contiguous(),
                tier_slot,
                256,
                cap_w4,
                0,
            )
        else:
            rl_f32 = router_logits if router_logits.dtype == torch.float32 else router_logits.float()
            topk_vals, topk_idx = torch.topk(rl_f32, k=8, dim=-1)
            topk_idx_i32 = topk_idx.to(torch.int32)
            topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx = route_op(
                topk_vals.contiguous(),
                topk_idx_i32.contiguous(),
                tier_slot,
                256,
                cap_w4,
                0,
            )
        if counters is not None:
            if flat.is_cuda:
                if hasattr(counters, "device_route_compact_calls"):
                    counters.device_route_compact_calls += 1
                if hasattr(counters, "device_route_cuda_calls"):
                    counters.device_route_cuda_calls += 1
            elif hasattr(counters, "device_route_cpu_calls"):
                counters.device_route_cpu_calls += 1

        # Fast path 1: Zero-sync grouped single-tier NVFP4 CUDA MoE (CUDA Graph safe).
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
            grouped_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_dp4a_ws", flat.device)
            if grouped_op is not None:
                dev = flat.device
                qact_k128_op = comfy.ops.resolve_comfy_kitchen_nvrtc_op("quant_act_k128_i8", dev)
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

                def _resolve_nvfp4_tensors(proj, bank, primary_weight: Optional[torch.Tensor]):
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
                use_m1_bcast = m == 1 and cap_w4 == 8
                if use_m1_bcast:
                    x_i8x4, x_sc = _quant_k128_i8(flat)
                    gu_out_buf: Optional[torch.Tensor] = torch.empty(
                        (cap_w4, gu_nvfp4.out_features), dtype=out_dt, device=dev
                    )
                    dn_out_buf: Optional[torch.Tensor] = torch.empty((cap_w4, hidden), dtype=out_dt, device=dev)
                    eff_offsets = None
                else:
                    x_gathered = (
                        flat.expand(int(gather_tok_idx.shape[0]), hidden).contiguous()
                        if m == 1
                        else flat.index_select(0, gather_tok_idx.long()).contiguous()
                    )
                    x_i8x4, x_sc = _quant_k128_i8(x_gathered)
                    gu_out_buf = None
                    dn_out_buf = None
                    eff_offsets = expert_offsets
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
                if swiglu_op is not None:
                    try:
                        mid_i8, mid_sc = swiglu_op(gu_out)
                    except TypeError:
                        mid_i8, mid_sc = swiglu_op(gu_out, expert_offsets, k_w4=cap_w4)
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
                out_flat, fused_sh = self._scatter_weighted_out(
                    dn_out, tok_row_idx, topk_weights, m, hidden, flat.dtype, shared_out_flat, shared_gate_flat
                )
                return out_flat, "nvfp4_grouped_cuda", fused_sh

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
                out_flat, fused_sh = self._scatter_weighted_out(
                    dn, tok_row_idx, topk_weights, m, hidden, flat.dtype, shared_out_flat, shared_gate_flat
                )
                return out_flat, "dense_bmm", fused_sh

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
            out_flat, fused_sh = self._scatter_weighted_out(
                out_rows, tok_row_idx, topk_weights, m, hidden, flat.dtype, shared_out_flat, shared_gate_flat
            )
            path_tag = "nvfp4_eager_fallback" if gu_nvfp4 is not None else "eager"
            return out_flat, path_tag, fused_sh

    def forward(self, x: torch.Tensor, norm=None) -> torch.Tensor:
        batch, seq_len, hidden = x.shape
        flat = x.reshape(-1, hidden)
        bf16_sm_op = (
            comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_bf16_linear_smallm", flat.device)
            if (1 <= int(flat.shape[0]) <= 5 and flat.is_cuda and flat.dtype == torch.bfloat16 and (hidden % 8) == 0)
            else None
        )
        if (
            bf16_sm_op is not None
            and HyperConnection._is_plain_resident_linear(self.gate, flat.device)
            and self.gate.bias is None
        ):
            router_logits_raw = bf16_sm_op(flat, self.gate.weight)
        else:
            router_logits_raw = self.gate(flat)
        counters = getattr(self, "_exec_counters", None)
        shared_out = self._forward_shared_expert(x, counters)
        if (
            bf16_sm_op is not None
            and HyperConnection._is_plain_resident_linear(self.shared_expert_gate, flat.device)
            and self.shared_expert_gate.bias is None
        ):
            shared_gate = bf16_sm_op(x, self.shared_expert_gate.weight)
        else:
            shared_gate = self.shared_expert_gate(x)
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
        shared_fused = False
        if route_op is not None or (route_topk8_op is not None and has_quant_moe):
            routed_flat, dispatch_path, shared_fused = self._forward_routed_device_compact(
                flat,
                router_logits_raw,
                route_op,
                counters,
                shared_out_flat=shared_out.reshape(-1, hidden),
                shared_gate_flat=shared_gate.reshape(-1),
                route_topk8_op=route_topk8_op,
            )
            routed = routed_flat.view(batch, seq_len, hidden)
        else:
            probs = F.softmax(router_logits_raw.float(), dim=-1)
            topk_weight, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_weight = (topk_weight / topk_weight.sum(dim=-1, keepdim=True)).to(flat.dtype)
            routed = self.experts(flat, topk_idx, topk_weight).view(batch, seq_len, hidden)
            dispatch_path = (
                "nvfp4_eager_fallback"
                if getattr(self.experts.gate_up_proj, "nvfp4_bank", None) is not None
                else "eager"
            )
        if counters is not None:
            counters.moe_layers_executed += 1
            if dispatch_path == "nvfp4_grouped_cuda":
                counters.nvfp4_moe_dispatches += 1
                counters.nvfp4_moe_grouped_cuda_calls += 1
            elif dispatch_path == "nvfp4_eager_fallback":
                counters.nvfp4_moe_eager_fallback_calls += 1
                counters.eager_moe_dispatches += 1
            elif dispatch_path == "dense_bmm":
                counters.dense_bmm_moe_calls += 1
                counters.eager_moe_dispatches += 1
            else:
                counters.eager_moe_dispatches += 1
        if shared_fused:
            return routed
        shared = torch.sigmoid(shared_gate.float()).to(x.dtype) * shared_out
        return routed + shared


# ==============================================================================
# Optional PLE N-Gram Embedding + Signed-Sqrt Gated Dilated Conv1D
# ==============================================================================

@dataclass
class PLEState(FixedKV):
    """PLE dilated-Conv1D left history buffer + n-gram token history on FixedKV interface."""
    token_history: list = field(default_factory=list)
    token_histories: list = field(default_factory=list)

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
        # Host-only PLE tables MUST always be constructed on CPU (even under --gpu-only).
        host_dev = torch.device("cpu")
        self._pinned_row_cache: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        self._raw_gather_cache: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        self._offsets_np = np.asarray(self.offsets, dtype=np.int64)
        self._shard_cache_built: bool = False
        self._shard_cache_fast: bool = False
        self._shard_weights: list[torch.Tensor] = []
        self._shard_scales_f32: list[Optional[float]] = []
        self._uniform_shard_size: int = 0
        self._uniform_raw_dtype: Optional[torch.dtype] = None
        self._uniform_scale: Optional[float] = None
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
        self._shard_cache_built = False
        self._shard_cache_fast = False
        self._shard_weights = []
        self._shard_scales_f32 = []
        self._uniform_shard_size = 0
        self._uniform_raw_dtype = None
        self._uniform_scale = None

    def _ensure_shard_cache(self) -> bool:
        if self._shard_cache_built:
            return self._shard_cache_fast
        self._shard_cache_built = True
        self._shard_cache_fast = False
        self._shard_weights = []
        self._shard_scales_f32 = []
        self._uniform_shard_size = 0
        self._uniform_raw_dtype = None
        self._uniform_scale = None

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

        self._shard_weights = weights
        self._shard_scales_f32 = scales
        if len(self.shard_sizes) > 1:
            sz0 = int(self.shard_sizes[0])
            if sz0 > 0 and all(int(sz) == sz0 for sz in self.shard_sizes[:-1]):
                self._uniform_shard_size = sz0
        dt0 = weights[0].dtype
        sc0 = scales[0]
        if all(w.dtype == dt0 for w in weights) and all(sc == sc0 for sc in scales):
            self._uniform_raw_dtype = dt0
            self._uniform_scale = sc0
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

    def _get_staging_buffer(self, num_rows: int, dtype: torch.dtype, pin: bool) -> torch.Tensor:
        key = (int(num_rows), dtype)
        buf = self._pinned_row_cache.get(key)
        if buf is None or (pin and not buf.is_pinned()):
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.empty((int(num_rows), self.head_dim), dtype=dtype, device="cpu", pin_memory=pin)
            if len(self._pinned_row_cache) >= 8:
                self._pinned_row_cache.clear()
            self._pinned_row_cache[key] = buf
        return buf

    def _get_raw_gather_buffer(self, num_rows: int, dtype: torch.dtype) -> torch.Tensor:
        key = (int(num_rows), dtype)
        buf = self._raw_gather_cache.get(key)
        if buf is None:
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.empty((int(num_rows), self.head_dim), dtype=dtype, device="cpu")
            if len(self._raw_gather_cache) >= 8:
                self._raw_gather_cache.clear()
            self._raw_gather_cache[key] = buf
        return buf

    def gather_single_token_pinned(
        self,
        row_indices: list[int],
        target_dtype: torch.dtype,
        *,
        pin: bool = True,
    ) -> torch.Tensor:
        """Fast CPU gather of ``len(row_indices)`` rows into a reusable pinned ``[1, 1, H*D]`` host buffer."""
        n_rows = len(row_indices)
        staging = self._get_staging_buffer(n_rows, target_dtype, pin=pin)
        if n_rows == 0:
            return staging.view(1, 1, 0)
        if self._ensure_shard_cache():
            sw = self._shard_weights
            if self._uniform_raw_dtype is not None:
                raw_buf = self._get_raw_gather_buffer(n_rows, self._uniform_raw_dtype)
                if len(sw) == 1:
                    w0 = sw[0]
                    for h, r in enumerate(row_indices):
                        raw_buf[h].copy_(w0[r])
                elif self._uniform_shard_size > 0:
                    usz = self._uniform_shard_size
                    for h, r in enumerate(row_indices):
                        s, lr = divmod(r, usz)
                        raw_buf[h].copy_(sw[s][lr])
                else:
                    offsets = self.offsets
                    for h, r in enumerate(row_indices):
                        s = bisect.bisect_right(offsets, r) - 1
                        raw_buf[h].copy_(sw[s][r - offsets[s]])
                sc = self._uniform_scale
                if sc is not None:
                    staging.copy_((raw_buf.float() * sc).to(dtype=target_dtype))
                elif self._uniform_raw_dtype == target_dtype:
                    staging.copy_(raw_buf)
                else:
                    staging.copy_(raw_buf.to(dtype=target_dtype))
                return staging.view(1, 1, n_rows * self.head_dim)

            scales = self._shard_scales_f32
            offsets = self.offsets
            usz = self._uniform_shard_size
            for h, r in enumerate(row_indices):
                if len(sw) == 1:
                    s, lr = 0, r
                elif usz > 0:
                    s, lr = divmod(r, usz)
                else:
                    s = bisect.bisect_right(offsets, r) - 1
                    lr = r - offsets[s]
                row = sw[s][lr]
                sc = scales[s]
                if sc is not None:
                    staging[h].copy_((row.float() * sc).to(dtype=target_dtype))
                elif row.dtype == target_dtype:
                    staging[h].copy_(row)
                else:
                    staging[h].copy_(row.to(dtype=target_dtype))
            return staging.view(1, 1, n_rows * self.head_dim)

        flat_idx = np.asarray(row_indices, dtype=np.int64)
        self._gather_cpu_into_buffer(flat_idx, target_dtype, staging)
        return staging.view(1, 1, n_rows * self.head_dim)

    def _gather_cpu_into_buffer(self, flat_idx: np.ndarray, target_dtype: torch.dtype, out_cpu: torch.Tensor) -> None:
        if self.single_table:
            idx_t = torch.from_numpy(flat_idx).long()
            rows = self.weight_table.host_rows(idx_t, out_dtype=target_dtype)
            out_cpu.copy_(rows.to(device="cpu", dtype=target_dtype))
            return
        offsets_arr = self._offsets_np
        shard_ids = np.searchsorted(offsets_arr, flat_idx, side="right") - 1
        scale_val = (
            float(self.weight_scale.detach().cpu().float().item())
            if self.weight_scale is not None
            else None
        )
        for s in np.unique(shard_ids):
            mask = shard_ids == s
            local_idx = torch.from_numpy(flat_idx[mask] - int(offsets_arr[s])).long()
            emb = getattr(self, f"shard_{int(s)}")
            rows = emb.host_rows(local_idx, out_dtype=target_dtype).to(device="cpu", dtype=target_dtype)
            if scale_val is not None:
                rows = (rows.float() * scale_val).to(dtype=target_dtype)
            out_cpu[torch.from_numpy(mask)] = rows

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
        use_pin = target_device.type == "cuda" and flat_idx.size > 0
        staging = self._get_staging_buffer(flat_idx.size, target_dtype, pin=use_pin)
        self._gather_cpu_into_buffer(flat_idx, target_dtype, staging)
        if target_device.type == "cpu":
            out = staging.clone()
        else:
            out = staging.to(device=target_device, non_blocking=use_pin)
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
            config.ple_shard_sizes, config.ple_head_dim, fp8=config.ple_fp8, device=device, dtype=dtype, ops=ops
        )
        self._hash_const_cache: Optional[tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = None
        self._hash_const_py_cache: Optional[tuple[Any, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = None

    def _apply(self, fn, recurse=True):
        self._hash_const_cache = None
        self._hash_const_py_cache = None
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self._hash_const_cache = None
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
        mask64 = 0xFFFFFFFFFFFFFFFF
        mults, offsets, vocabs = self._get_hash_constants_py()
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

    def _get_hash_constants(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sig = (
            int(self.layer_multipliers.data_ptr()),
            _tensor_version_safe(self.layer_multipliers),
            int(self.ngram_heads_offsets.data_ptr()),
            _tensor_version_safe(self.ngram_heads_offsets),
            int(self.ngram_heads_vocab_sizes.data_ptr()),
            _tensor_version_safe(self.ngram_heads_vocab_sizes),
        )
        cached = self._hash_const_cache
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2], cached[3]
        mults = self.layer_multipliers.detach().cpu().numpy().astype(np.uint64)
        offsets = self.ngram_heads_offsets.detach().cpu().numpy().astype(np.int64)
        vocabs = self.ngram_heads_vocab_sizes.detach().cpu().numpy().astype(np.uint64)
        self._hash_const_cache = (sig, mults, offsets, vocabs)
        return mults, offsets, vocabs

    def hash_ngrams_cpu(
        self,
        token_ids: Optional[torch.Tensor],
        prev_tokens: list[int],
        *,
        host_token_ids: Optional[list[int]] = None,
    ) -> tuple[np.ndarray, list[int]]:
        """Compute exact 64-bit unsigned XOR n-gram row indices strictly on CPU (zero GPU row-index round trip)."""
        if host_token_ids is not None:
            batch = 1
            seq_list = [int(t) for t in host_token_ids]
            seq_len = len(seq_list)
        else:
            assert token_ids is not None
            batch, seq_len = token_ids.shape
            if batch != 1:
                raise ValueError(f"Qwen4 PLE n-gram hashing requires batch_size == 1, got batch_size={batch}")
            seq_list = token_ids[0].detach().cpu().tolist()

        mults, offsets, vocabs = self._get_hash_constants()
        eos = int(self.eos_token_id)
        ngram = self.ngram_size
        h_per_ng = self.heads_per_ngram

        rows = np.empty((batch, seq_len, self.n_heads), dtype=np.int64)
        hist = list(prev_tokens)
        full_seq = hist + seq_list
        hist_len = len(hist)
        with np.errstate(over="ignore"):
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
                        rows[0, t, h] = int(mixed % vocabs[h]) + int(offsets[h])
        keep = ngram - 1
        new_hist = full_seq[-keep:] if keep > 0 else []
        return rows, new_hist

    def hash_ngrams(self, token_ids: torch.Tensor, prev_tokens: list[int]) -> tuple[torch.Tensor, list[int]]:
        """Compute exact 64-bit unsigned XOR n-gram table row indices on host (numpy.uint64)."""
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

    def prepare_host_embedding(
        self,
        token_ids: Optional[torch.Tensor],
        ple_state: Optional[PLEState] = None,
        *,
        host_token_ids: Optional[list[int]] = None,
        target_device: Optional[torch.device] = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Compute PLE n-gram indices & gather host rows on CPU; optionally transfer to ``target_device``."""
        prev_tokens = ple_state.token_history if (ple_state is not None and ple_state.index > 0) else []
        if host_token_ids is not None and len(host_token_ids) == 1:
            rows_py, new_hist = self.ple_embedding.hash_single_token_py(int(host_token_ids[0]), prev_tokens)
            if ple_state is not None:
                ple_state.token_history = new_hist
            use_pin = target_device is None or target_device.type == "cuda"
            pinned = self.ple_embedding.ngram_embedding.gather_single_token_pinned(
                rows_py, out_dtype, pin=use_pin
            )
            if target_device is None:
                return pinned
            if target_device.type == "cpu":
                return pinned.clone()
            return pinned.to(device=target_device, non_blocking=use_pin)

        rows_np, new_hist = self.ple_embedding.hash_ngrams_cpu(
            token_ids, prev_tokens, host_token_ids=host_token_ids
        )
        if ple_state is not None:
            ple_state.token_history = new_hist
        dev = target_device if target_device is not None else torch.device("cpu")
        emb = self.ple_embedding.ngram_embedding.host_rows_from_cpu_indices(
            rows_np, target_device=dev, out_dtype=out_dtype
        )
        return emb.reshape(rows_np.shape[0], rows_np.shape[1], -1)

    def prepare_host_embedding_batched(
        self,
        host_token_ids: list[int],
        ple_state: PLEState,
        *,
        active_mask: Optional[list[bool]] = None,
        out_dtype: torch.dtype = torch.bfloat16,
        pin: bool = True,
    ) -> torch.Tensor:
        """Compute per-slot PLE n-gram indices & gather distinct rows into a ``[B, 1, emb_dim]`` buffer."""
        batch = len(host_token_ids)
        while len(ple_state.token_histories) < batch:
            ple_state.token_histories.append([])
        n_heads = self.ple_embedding.n_heads
        rows_np = np.empty((batch, 1, n_heads), dtype=np.int64)
        for b in range(batch):
            prev_b = ple_state.token_histories[b]
            rows_py, new_hist = self.ple_embedding.hash_single_token_py(int(host_token_ids[b]), prev_b)
            rows_np[b, 0, :] = rows_py
            if active_mask is None or active_mask[b]:
                ple_state.token_histories[b] = new_hist
        emb_cpu = self.ple_embedding.ngram_embedding.host_rows_from_cpu_indices(
            rows_np, target_device=torch.device("cpu"), out_dtype=out_dtype
        ).reshape(batch, 1, -1)
        if not pin:
            return emb_cpu
        if not hasattr(self, "_batched_ple_pinned"):
            self._batched_ple_pinned: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        key = (batch, out_dtype)
        pinned = self._batched_ple_pinned.get(key)
        if pinned is None or pinned.shape != emb_cpu.shape:
            pinned = torch.empty(emb_cpu.shape, dtype=out_dtype, device="cpu", pin_memory=True)
            self._batched_ple_pinned[key] = pinned
        pinned.copy_(emb_cpu)
        return pinned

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
                batch == 1
                and 1 <= seq_len <= 5
                and emb.is_cuda
                and emb.dtype == torch.bfloat16
                and (int(emb.shape[-1]) % 8) == 0
            )
            else None
        )
        if (
            bf16_sm_op is not None
            and HyperConnection._is_plain_resident_linear(self.key_proj, emb.device)
            and self.key_proj.bias is None
        ):
            k_proj_out = bf16_sm_op(emb, self.key_proj.weight)
        else:
            k_proj_out = self.key_proj(emb)
        k = self.norm_key(k_proj_out.view(batch, seq_len, c, d))
        q = self.norm_query(x)
        if (
            bf16_sm_op is not None
            and HyperConnection._is_plain_resident_linear(self.value_proj, emb.device)
            and self.value_proj.bias is None
        ):
            v = bf16_sm_op(emb, self.value_proj.weight)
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
        has_padding_mask: bool = False,
        host_token_ids: Optional[list[int]] = None,
        pregathered_ple_emb: Optional[torch.Tensor] = None,
        graph_kv_pos: Optional[torch.Tensor] = None,
        graph_kv_seqlen: Optional[torch.Tensor] = None,
        graph_rope_pos: Optional[torch.Tensor] = None,
        graph_rope_cs: Optional[torch.Tensor] = None,
        graph_kv_arange: Optional[torch.Tensor] = None,
        spec_gdn_backup: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        spec_ple_padded_out: Optional[torch.Tensor] = None,
        batched_sparse_seqlens: Optional[list[int]] = None,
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
        if self.layer_type == "linear_attention":
            h, present_key_value = self.linear_attn(
                attn_in, past_key_value=past_key_value, spec_gdn_backup=spec_gdn_backup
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
                batched_sparse_seqlens=batched_sparse_seqlens,
            )
        x = self.attn_hyper_connection.post_combine(x, h, attn_inject, inplace=True)

        mlp_in, mlp_inject = self.mlp_hyper_connection.pre_mix(x)
        ffn_out = self.mlp(mlp_in, norm=None)
        x = self.mlp_hyper_connection.post_combine(x, ffn_out, mlp_inject, inplace=True)
        return x, present_key_value


def _reset_cuda_graph_entry(entry: Any) -> None:
    """Explicitly reset a captured ``torch.cuda.CUDAGraph`` so its private memory pool is released immediately."""
    if entry is None:
        return
    graph = entry.get("graph") if isinstance(entry, dict) else entry
    reset_fn = getattr(graph, "reset", None)
    if callable(reset_fn):
        try:
            if torch.cuda.is_available() and isinstance(graph, torch.cuda.CUDAGraph):
                torch.cuda.synchronize()
            reset_fn()
        except Exception:
            pass


class Qwen4Transformer(nn.Module):
    def __init__(self, config: Qwen4Config, device=None, dtype=None, ops=None):
        super().__init__()
        self.config = config
        self.prefetch_dynamic_vbars = True
        self.graph_dynamic_vbar_blocks = False  # MoE host sync + eager sigmoid-GDN decode
        self.enable_block_cuda_graphs = True  # Auto-enabled for resident blocks (respects --disable-cuda-graphs)
        self.enable_whole_model_cuda_graph = True  # Whole-model 40-layer + lm_head + argmax CUDA Graph for decode
        self.persist_cuda_graphs: bool = False  # Scoped to generate() by default so downstream models see full VRAM
        self._accepts_host_token_id = True
        self.vocab_size = config.vocab_size

        self._graph_generation: int = 0
        self._block_graphs: dict[int, dict[str, Any]] = {}
        self._block_graph_warmed: dict[int, Any] = {}
        self._whole_graph: Optional[dict[str, Any]] = None
        self._whole_graph_warmed: Optional[dict[str, Any]] = None
        self._whole_verify_graphs: dict[Any, dict[str, Any]] = {}
        self._whole_verify_warmed: dict[Any, dict[str, Any]] = {}
        self._batched_whole_graphs: dict[int, dict[str, Any]] = {}
        self._batched_whole_warmed: dict[int, dict[str, Any]] = {}
        self._batched_kv_views_cache: dict[tuple[int, int], tuple[list[Any], Optional[PLEState]]] = {}
        self._batched_kv_pool: Optional[tuple[int, int, str, torch.dtype, str, KVCacheModel]] = None
        self._rope_cos_sin_tables: dict[tuple[str, int], torch.Tensor] = {}
        self._resident_kv_pool: dict[tuple[int, str, torch.dtype, str], tuple[int, KVCacheModel]] = {}
        self._graph_capture_streams: dict[str, Any] = {}

        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            Qwen4TransformerBlock(config, index=i, device=device, dtype=dtype, ops=ops)
            for i in range(config.num_hidden_layers)
        ])
        self.hyper_connection_mixer = HyperConnection(config, has_inject=False, device=device, dtype=dtype, ops=ops)
        if config.lm_head:
            self.lm_head = ops.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

    def invalidate_cuda_graphs(self) -> int:
        """Reset and clear all captured CUDA Graphs, pooled decode KV caches, RoPE tables, and capture streams."""
        n = (
            len(self._block_graphs)
            + (1 if self._whole_graph is not None else 0)
            + len(self._whole_verify_graphs)
            + len(self._batched_whole_graphs)
        )
        for entry in self._block_graphs.values():
            _reset_cuda_graph_entry(entry)
        _reset_cuda_graph_entry(self._whole_graph)
        for entry in self._whole_verify_graphs.values():
            _reset_cuda_graph_entry(entry)
            for rb_g in (entry.get("rollback_graphs") or ()):
                _reset_cuda_graph_entry(rb_g)
        for entry in self._batched_whole_graphs.values():
            _reset_cuda_graph_entry(entry)
        self._block_graphs.clear()
        self._block_graph_warmed.clear()
        self._whole_graph = None
        self._whole_graph_warmed = None
        self._whole_verify_graphs.clear()
        self._whole_verify_warmed.clear()
        self._batched_whole_graphs.clear()
        self._batched_whole_warmed.clear()
        self._batched_kv_views_cache.clear()
        self._batched_kv_pool = None
        self._resident_kv_pool.clear()
        self._rope_cos_sin_tables.clear()
        self._graph_capture_streams.clear()
        self._graph_generation += 1
        return n

    def _apply(self, fn, recurse=True):
        self.invalidate_cuda_graphs()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.invalidate_cuda_graphs()
        return super()._load_from_state_dict(state_dict, prefix, *args)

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
        if cached is not None and cached[0] >= int(max_cache_len):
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
    ) -> Optional[tuple[Any, ...]]:
        """Validate full GPU residency & graph safety across all layers + lm_head once per generation."""
        if (
            not self.enable_block_cuda_graphs
            or not self.enable_whole_model_cuda_graph
            or comfy.model_management.args.disable_cuda_graphs
            or device.type != "cuda"
            or exec_dtype != torch.bfloat16
            or has_padding_mask
            or past_key_values is None
            or len(past_key_values) != len(self.layers)
        ):
            return None

        # Verify required fused QSA op is available on this device.
        has_qsa = any(layer.layer_type != "linear_attention" for layer in self.layers)
        has_qsa_indexer = any(
            layer.layer_type != "linear_attention"
            and layer.self_attn.indexer is not None
            and layer.self_attn.compress_ratio > 1
            and layer.self_attn.indexer_budget >= layer.self_attn.compress_ratio
            for layer in self.layers
        )
        if has_qsa and comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_qknorm_rope_kv_bf16", device) is None:
            return None
        if has_qsa_indexer and comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_indexer_update_step_bf16", device) is None:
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
                if (
                    pkv.key is None
                    or pkv.value is None
                    or pkv.key.is_meta
                    or pkv.value.is_meta
                    or pkv.key.device != device
                    or pkv.value.device != device
                    or pkv.key.dtype != torch.bfloat16
                    or pkv.value.dtype != torch.bfloat16
                ):
                    return None
                layer_cap = int(pkv.key.shape[2])
                kv_cap = layer_cap if kv_cap == 0 else min(kv_cap, layer_cap)
                idx_sig: Any = None
                if layer.self_attn.indexer is not None and pkv.k_raw is not None:
                    if (
                        pkv.k_raw.is_meta
                        or pkv.k_pool is None
                        or pkv.pos_raw is None
                        or pkv.k_raw.device != device
                        or pkv.k_pool.device != device
                        or pkv.pos_raw.device != device
                        or pkv.k_raw.dtype != torch.bfloat16
                        or pkv.k_pool.dtype != torch.bfloat16
                        or pkv.pos_raw.dtype != torch.int64
                    ):
                        return None
                    idx_sig = (
                        int(pkv.k_raw.data_ptr()),
                        int(pkv.k_pool.data_ptr()),
                        int(pkv.pos_raw.data_ptr()),
                    )
                kv_sig.append((
                    "qsa_bf16",
                    int(pkv.key.data_ptr()),
                    tuple(pkv.key.shape),
                    int(pkv.value.data_ptr()),
                    idx_sig,
                ))
            else:
                if (
                    pkv.conv_state is None
                    or pkv.recurrent_state is None
                    or pkv.conv_state.is_meta
                    or pkv.recurrent_state.is_meta
                    or pkv.conv_state.device != device
                    or pkv.recurrent_state.device != device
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
                    or ple_state.conv_state.is_meta
                    or ple_state.conv_state.device != device
                ):
                    return None
                kv_sig.append(("ple", int(ple_state.conv_state.data_ptr()), tuple(ple_state.conv_state.shape)))

            mlp = layer.mlp
            if isinstance(mlp, Qwen4SparseMoe):
                if mlp.num_experts != 256 or mlp.top_k != 8:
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
                if getattr(sub, "comfy_cast_weights", False):
                    return None
                if getattr(sub, "_v_signature", None) is None:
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
    ) -> None:
        """Full 40-layer + lm_head + argmax decode step captured into a single CUDA Graph."""
        h_emb = self.embed_tokens(static_tok_id, out_dtype=exec_dtype)
        if h_emb.dtype != exec_dtype:
            h_emb = h_emb.to(exec_dtype)
        res_hc = h_emb.unsqueeze(2).expand(1, 1, self.config.hc_count, self.config.hidden_size).contiguous()
        half_rot = int(rope_table.shape[-1])
        step_rope_cs = rope_table.index_select(0, static_rope_pos[0:1]).view(2, half_rot)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one whole-model decode step: replay if captured, warm on 1st cold step, capture on 2nd."""
        dev = self.embed_tokens.weight.device
        rope_table = self._get_rope_cos_sin_table(dev, max(kv_cap, rope_pos_int + 1))
        full_sig = (sig, int(rope_table.data_ptr()), int(rope_table.shape[0]))

        # Pre-gather CPU PLE host embedding (~0.04 ms) BEFORE GPU copy / graph replay.
        ple_layer_idx = self.config.ple_layer_idx
        pinned_ple: Optional[torch.Tensor] = None
        if ple_layer_idx >= 0 and ple_state is not None:
            ple_mod = self.layers[ple_layer_idx].ple
            assert ple_mod is not None
            pinned_ple = ple_mod.prepare_host_embedding(
                None,
                ple_state=ple_state,
                host_token_ids=[int(host_tok_id)],
                target_device=None,
                out_dtype=exec_dtype,
            )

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
            if pinned_ple is not None and entry_dict["static_ple_emb"] is not None:
                entry_dict["static_ple_emb"].copy_(pinned_ple, non_blocking=True)

        # Fast path: whole-model CUDA Graph already captured for this exact signature!
        entry = self._whole_graph
        if entry is not None and entry["sig"] == full_sig:
            _update_static_inputs(entry)
            entry["graph"].replay()
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += 1
                counters.layers_executed += len(self.layers)
                if hasattr(counters, "whole_graph_replays"):
                    counters.whole_graph_replays += 1
                if hasattr(counters, "graph_block_replays"):
                    counters.graph_block_replays += len(self.layers)
                if hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return entry["static_logits"], entry["static_next_tok"]

        # Drop stale captured graph if signature changed.
        if entry is not None:
            _reset_cuda_graph_entry(entry)
            self._whole_graph = None

        # Step 1 (Cold warmup): allocate static buffers & run the EXACT graph body eagerly once
        # to compile all NVRTC kernels and warm cuBLAS handles safely outside stream capture.
        warm = self._whole_graph_warmed
        if warm is None or warm["sig"] != full_sig:
            with torch.inference_mode(False), torch.no_grad():
                host_meta_i32 = torch.zeros((8,), dtype=torch.int32, device="cpu", pin_memory=True)
                static_meta_gpu = torch.zeros((8,), dtype=torch.int32, device=dev)
                static_ple_emb = (
                    torch.empty_like(pinned_ple, device=dev)
                    if pinned_ple is not None
                    else None
                )
                static_logits = torch.empty((1, int(self.vocab_size)), dtype=exec_dtype, device=dev)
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
            self._whole_graph_forward_body(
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
                if hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return warm["static_logits"], warm["static_next_tok"]

        # Step 2: Capture the entire 40-layer + lm_head + argmax graph ONCE, then replay once for this step!
        _update_static_inputs(warm)
        sm = warm["static_meta_gpu"]
        cap_stream = self._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
        torch.cuda.synchronize(dev)
        cap_stream.wait_stream(cur_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            self._whole_graph_forward_body(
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
        self._whole_graph = {**warm, "graph": graph}
        if counters is not None:
            counters.forward_calls += 1
            counters.tokens_processed += 1
            counters.layers_executed += len(self.layers)
            if hasattr(counters, "whole_graph_captures"):
                counters.whole_graph_captures += 1
            if hasattr(counters, "graph_block_captures"):
                counters.graph_block_captures += len(self.layers)
            if hasattr(self, "lm_head"):
                counters.dense_lm_head_calls += 1
        return warm["static_logits"], warm["static_next_tok"]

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
        gdn_layer_to_slot: dict[int, int],
        backup_conv: Optional[torch.Tensor],
        backup_rec: Optional[torch.Tensor],
        static_logits: torch.Tensor,
        static_next_tok: torch.Tensor,
        static_last_hc: torch.Tensor,
        static_last_out: torch.Tensor,
        static_tap_outs: dict[int, torch.Tensor],
    ) -> None:
        """Full 40-layer + lm_head + argmax M-token speculative verify step with inline GDN/PLE snapshots."""
        h_emb = self.embed_tokens(static_tok_ids, out_dtype=exec_dtype)
        if h_emb.dtype != exec_dtype:
            h_emb = h_emb.to(exec_dtype)
        res_hc = h_emb.unsqueeze(2).expand(1, verify_m, self.config.hc_count, self.config.hidden_size).contiguous()
        half_rot = int(rope_table.shape[-1])
        step_rope_cs = rope_table.index_select(0, static_rope_pos[:, 0]).view(verify_m, 2, half_rot)

        for i, layer in enumerate(self.layers):
            g_slot = gdn_layer_to_slot.get(i)
            gdn_bkp = (
                (backup_conv[:, g_slot], backup_rec[:, g_slot])
                if (g_slot is not None and backup_conv is not None and backup_rec is not None)
                else None
            )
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
                spec_gdn_backup=gdn_bkp,
                spec_ple_padded_out=static_ple_padded if layer.has_ple else None,
            )
            if i in static_tap_outs:
                tap_out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
                static_tap_outs[i].copy_(tap_out)

        static_last_hc.copy_(res_hc)
        out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
        static_last_out.copy_(out)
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

    def _run_whole_verify_graph_step(
        self,
        sig: tuple[Any, ...],
        cand_tok_ids: list[int],
        kv_pos_start: int,
        rope_pos_start: int,
        past_key_values: list[Any],
        ple_state: Optional[PLEState],
        exec_dtype: torch.dtype,
        kv_cap: int,
        counters: Optional[Any],
        sink_len: int = 0,
        tap_layer_indices: tuple[int, ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[int, torch.Tensor], Any]:
        """Run one M-token whole-model verify step via CUDA Graph (with inline GDN/PLE rollback graphs)."""
        verify_m = len(cand_tok_ids)
        assert verify_m >= 2
        dev = self.embed_tokens.weight.device
        rope_table = self._get_rope_cos_sin_table(dev, max(kv_cap, rope_pos_start + verify_m + 1))
        cache_key = (verify_m, tap_layer_indices)
        full_sig = (sig, verify_m, tap_layer_indices, int(rope_table.data_ptr()), int(rope_table.shape[0]))

        ple_layer_idx = self.config.ple_layer_idx
        pinned_ple: Optional[torch.Tensor] = None
        if ple_layer_idx >= 0 and ple_state is not None:
            ple_mod = self.layers[ple_layer_idx].ple
            assert ple_mod is not None
            saved_hist = list(ple_state.token_history)
            pinned_ple = ple_mod.prepare_host_embedding(
                None,
                ple_state=ple_state,
                host_token_ids=[int(t) for t in cand_tok_ids],
                target_device=None,
                out_dtype=exec_dtype,
            )
            ple_state.token_history = saved_hist

        def _update_static_inputs(entry_dict: dict[str, Any]) -> None:
            hm = entry_dict["host_meta_i32"]
            for s in range(verify_m):
                hm[s] = int(cand_tok_ids[s])
                hm[verify_m + s] = int(kv_pos_start + s)
                hm[2 * verify_m + s] = int(kv_pos_start + s + 1)
                rp = int(rope_pos_start + s)
                hm[3 * verify_m + 3 * s] = rp
                hm[3 * verify_m + 3 * s + 1] = rp
                hm[3 * verify_m + 3 * s + 2] = rp
                hm[6 * verify_m + s] = max(0, int(kv_pos_start + s + 1) - int(sink_len))
            entry_dict["static_meta_gpu"].copy_(hm, non_blocking=True)
            if pinned_ple is not None and entry_dict["static_ple_emb"] is not None:
                entry_dict["static_ple_emb"].copy_(pinned_ple, non_blocking=True)

        def _make_rollback_fn(entry_dict: dict[str, Any]):
            rb_graphs = entry_dict.get("rollback_graphs")
            gdn_indices = entry_dict["gdn_layer_indices"]
            b_conv = entry_dict["backup_conv"]
            b_rec = entry_dict["backup_rec"]
            p_pad = entry_dict["static_ple_padded"]
            p_hlen = entry_dict["ple_hist_len"]

            def _rollback(n_acc: int) -> None:
                if n_acc >= verify_m:
                    return
                slot = n_acc - 1
                if rb_graphs is not None:
                    rb_graphs[slot].replay()
                    return
                if b_conv is not None and b_rec is not None:
                    for g_slot, li in enumerate(gdn_indices):
                        past_key_values[li].conv_state.copy_(b_conv[slot, g_slot])
                        past_key_values[li].recurrent_state.copy_(b_rec[slot, g_slot])
                if p_pad is not None and ple_state is not None and p_hlen > 0:
                    ple_state.conv_state.copy_(p_pad[:, :, n_acc : n_acc + p_hlen])

            return _rollback

        entry = self._whole_verify_graphs.get(cache_key)
        if entry is not None and entry["sig"] == full_sig:
            _update_static_inputs(entry)
            entry["graph"].replay()
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += verify_m
                counters.layers_executed += len(self.layers)
                if hasattr(counters, "whole_graph_replays"):
                    counters.whole_graph_replays += 1
                if hasattr(counters, "graph_block_replays"):
                    counters.graph_block_replays += len(self.layers)
                if hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return (
                entry["static_logits"],
                entry["static_next_tok"],
                entry["static_last_hc"],
                entry["static_last_out"],
                entry["static_tap_outs"],
                _make_rollback_fn(entry),
            )

        if entry is not None:
            _reset_cuda_graph_entry(entry)
            for rb_g in (entry.get("rollback_graphs") or ()):
                _reset_cuda_graph_entry(rb_g)
            self._whole_verify_graphs.pop(cache_key, None)

        warm = self._whole_verify_warmed.get(cache_key)
        if warm is None or warm["sig"] != full_sig:
            with torch.inference_mode(False), torch.no_grad():
                meta_len = ((7 * verify_m + 7) // 8) * 8
                host_meta_i32 = torch.zeros((meta_len,), dtype=torch.int32, device="cpu", pin_memory=True)
                static_meta_gpu = torch.zeros((meta_len,), dtype=torch.int32, device=dev)
                static_ple_emb = (
                    torch.empty_like(pinned_ple, device=dev)
                    if pinned_ple is not None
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
                gdn_layer_indices = [
                    i for i, layer in enumerate(self.layers) if layer.layer_type == "linear_attention"
                ]
                gdn_layer_to_slot = {li: idx for idx, li in enumerate(gdn_layer_indices)}
                if gdn_layer_indices:
                    c0 = past_key_values[gdn_layer_indices[0]].conv_state
                    r0 = past_key_values[gdn_layer_indices[0]].recurrent_state
                    backup_conv = torch.empty(
                        (verify_m - 1, len(gdn_layer_indices), *c0.shape),
                        dtype=c0.dtype,
                        device=dev,
                    )
                    backup_rec = torch.empty(
                        (verify_m - 1, len(gdn_layer_indices), *r0.shape),
                        dtype=r0.dtype,
                        device=dev,
                    )
                else:
                    backup_conv = None
                    backup_rec = None
                static_logits = torch.empty((verify_m, int(self.vocab_size)), dtype=exec_dtype, device=dev)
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
                "ple_hist_len": ple_hist_len,
                "gdn_layer_indices": gdn_layer_indices,
                "gdn_layer_to_slot": gdn_layer_to_slot,
                "backup_conv": backup_conv,
                "backup_rec": backup_rec,
                "static_logits": static_logits,
                "static_next_tok": static_next_tok,
                "static_last_hc": static_last_hc,
                "static_last_out": static_last_out,
                "static_tap_outs": static_tap_outs,
                "static_kv_arange": static_kv_arange,
                "rollback_graphs": None,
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
                warm["gdn_layer_to_slot"],
                warm["backup_conv"],
                warm["backup_rec"],
                warm["static_logits"],
                warm["static_next_tok"],
                warm["static_last_hc"],
                warm["static_last_out"],
                warm["static_tap_outs"],
            )
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += verify_m
                counters.layers_executed += len(self.layers)
                if hasattr(self, "lm_head"):
                    counters.dense_lm_head_calls += 1
            return (
                warm["static_logits"],
                warm["static_next_tok"],
                warm["static_last_hc"],
                warm["static_last_out"],
                warm["static_tap_outs"],
                _make_rollback_fn(warm),
            )

        _update_static_inputs(warm)
        sm = warm["static_meta_gpu"]
        cap_stream = self._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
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
                warm["gdn_layer_to_slot"],
                warm["backup_conv"],
                warm["backup_rec"],
                warm["static_logits"],
                warm["static_next_tok"],
                warm["static_last_hc"],
                warm["static_last_out"],
                warm["static_tap_outs"],
            )
        rollback_graphs = []
        gdn_indices = warm["gdn_layer_indices"]
        b_conv = warm["backup_conv"]
        b_rec = warm["backup_rec"]
        p_pad = warm["static_ple_padded"]
        p_hlen = warm["ple_hist_len"]
        for slot in range(verify_m - 1):
            rb_g = torch.cuda.CUDAGraph()
            n_acc_slot = slot + 1
            with torch.cuda.graph(rb_g, stream=cap_stream):
                if b_conv is not None and b_rec is not None:
                    for g_slot, li in enumerate(gdn_indices):
                        past_key_values[li].conv_state.copy_(b_conv[slot, g_slot])
                        past_key_values[li].recurrent_state.copy_(b_rec[slot, g_slot])
                if p_pad is not None and ple_state is not None and p_hlen > 0:
                    ple_state.conv_state.copy_(p_pad[:, :, n_acc_slot : n_acc_slot + p_hlen])
            rollback_graphs.append(rb_g)
        cur_stream.wait_stream(cap_stream)
        graph.replay()
        captured_entry = {**warm, "graph": graph, "rollback_graphs": rollback_graphs}
        self._whole_verify_graphs[cache_key] = captured_entry
        if counters is not None:
            counters.forward_calls += 1
            counters.tokens_processed += verify_m
            counters.layers_executed += len(self.layers)
            if hasattr(counters, "whole_graph_captures"):
                counters.whole_graph_captures += 1
            if hasattr(counters, "graph_block_captures"):
                counters.graph_block_captures += len(self.layers)
            if hasattr(self, "lm_head"):
                counters.dense_lm_head_calls += 1
        return (
            captured_entry["static_logits"],
            captured_entry["static_next_tok"],
            captured_entry["static_last_hc"],
            captured_entry["static_last_out"],
            captured_entry["static_tap_outs"],
            _make_rollback_fn(captured_entry),
        )

    def get_batched_kv_cache(
        self,
        max_batch: int,
        max_cache_len: int,
        device: torch.device,
        execution_dtype: torch.dtype,
        kv_mode: str = "bf16",
    ) -> KVCacheModel:
        """Allocate persistent ``max_batch`` resident KV+GDN+PLE pool once (never resets live slots)."""
        cur = self._batched_kv_pool
        if (
            cur is not None
            and cur[0] >= int(max_batch)
            and cur[1] >= int(max_cache_len)
            and cur[2] == str(device)
            and cur[3] == execution_dtype
            and cur[4] == str(kv_mode)
        ):
            return cur[5]

        cfg = self.config
        with torch.inference_mode(False), torch.no_grad():
            past_key_values = []
            shared: dict[Any, Any] = {}
            for i in range(cfg.num_hidden_layers):
                if cfg.layer_types[i] == "linear_attention":
                    recurrent_state = torch.zeros(
                        [max_batch, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim],
                        device=device,
                        dtype=torch.float32,
                    )
                    conv_dim = (
                        cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                        + cfg.linear_num_value_heads * cfg.linear_value_head_dim
                    )
                    conv_state = torch.zeros(
                        [max_batch, conv_dim, cfg.conv_kernel_size - 1],
                        device=device,
                        dtype=execution_dtype,
                    )
                    past_key_values.append(Qwen4LinearKV(conv_state, recurrent_state, 1, None, None))
                else:
                    qkv = self.layers[i].self_attn.init_kv_cache(
                        max_batch,
                        max_cache_len,
                        device,
                        execution_dtype,
                        shared,
                        storage_device=device,
                    )
                    qkv.index = 1
                    qkv._batched_pool_built = [0] * max_batch
                    past_key_values.append(qkv)
            extra = []
            if cfg.ple_layer_idx >= 0:
                hist_len = max(1, (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size)
                ple_conv = torch.zeros(
                    [max_batch, cfg.hc_count * cfg.hidden_size, hist_len],
                    device=device,
                    dtype=execution_dtype,
                )
                ple = PLEState(ple_conv, None, 1, None, None)
                ple.token_histories = [[] for _ in range(max_batch)]
                extra.append(ple)

            kv_model = KVCacheModel.__new__(KVCacheModel)
            nn.Module.__init__(kv_model)
            kv_model.caches = past_key_values
            kv_model.extra_caches = list(extra)
            kv_model.layers = nn.ModuleList()
            for c_item in kv_model.caches + kv_model.extra_caches:
                c_item.storage = None
        self._batched_kv_pool = (
            int(max_batch),
            int(max_cache_len),
            str(device),
            execution_dtype,
            str(kv_mode),
            kv_model,
        )
        return kv_model

    @staticmethod
    def _slice_batched_kv_views(
        kv_model: KVCacheModel,
        batch_size: int,
    ) -> tuple[list[Any], Optional[PLEState]]:
        """Return contiguous ``[:B]`` slice views of the resident batched pool with ``index=1``."""
        b = int(batch_size)
        views: list[Any] = []
        for kv in kv_model.caches:
            if isinstance(kv, Qwen4LinearKV):
                views.append(Qwen4LinearKV(kv.conv_state[:b], kv.recurrent_state[:b], 1, None, None))
            elif isinstance(kv, QSAKVCache):
                v = QSAKVCache(
                    kv.key[:b],
                    kv.value[:b],
                    1,
                    kv.tracker,
                    kv.storage,
                    k_raw=kv.k_raw[:b] if kv.k_raw is not None else None,
                    k_pool=kv.k_pool[:b] if kv.k_pool is not None else None,
                    pos_raw=kv.pos_raw[:b] if (kv.pos_raw is not None and kv.pos_raw.ndim == 3) else kv.pos_raw,
                    compress_ratio=kv.compress_ratio,
                )
                v._batched_pool_built = getattr(kv, "_batched_pool_built", None)
                views.append(v)
            else:
                raise RuntimeError(f"Unsupported KV cache type in batched pool: {type(kv)}")
        ple_view: Optional[PLEState] = None
        if kv_model.extra_caches:
            ple = kv_model.extra_caches[0]
            if isinstance(ple, PLEState):
                ple_view = PLEState(ple.conv_state[:b], None, 1, None, None)
                ple_view.token_histories = ple.token_histories
        return views, ple_view

    def _batched_whole_graph_forward_body(
        self,
        batch_size: int,
        static_tok_ids: torch.Tensor,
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
        batched_sparse_seqlens: Optional[list[int]] = None,
    ) -> None:
        """Full 40-layer + lm_head + argmax batched decode step for bucket B (CUDA-Graph safe)."""
        h_emb = self.embed_tokens(static_tok_ids, out_dtype=exec_dtype)
        if h_emb.dtype != exec_dtype:
            h_emb = h_emb.to(exec_dtype)
        res_hc = h_emb.unsqueeze(2).expand(batch_size, 1, self.config.hc_count, self.config.hidden_size).contiguous()
        half_rot = int(rope_table.shape[-1])
        step_rope_cs = rope_table.index_select(0, static_rope_pos[:, 0]).view(batch_size, 2, half_rot)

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
                batched_sparse_seqlens=batched_sparse_seqlens,
            )

        out, _ = self.hyper_connection_mixer.pre_mix(res_hc)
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

    def _run_batched_decode_step(
        self,
        batch_size: int,
        host_tok_ids: list[int],
        kv_pos_list: list[int],
        kv_seqlen_list: list[int],
        rope_pos_list: list[int],
        active_mask: list[bool],
        batched_kv_model: KVCacheModel,
        exec_dtype: torch.dtype,
        kv_cap: int,
        counters: Optional[Any],
        *,
        use_sparse: bool = False,
        capture_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one batched B-stream decode step via bucketed Whole-Model CUDA Graph (or eager CPU/sparse)."""
        b = int(batch_size)
        dev = self.embed_tokens.weight.device
        is_cuda = dev.type == "cuda"
        use_cuda_graph = (
            is_cuda
            and exec_dtype == torch.bfloat16
            and not use_sparse
            and not comfy.model_management.args.disable_cuda_graphs
            and self.enable_block_cuda_graphs
            and self.enable_whole_model_cuda_graph
        )
        max_rope = max(rope_pos_list) if rope_pos_list else 0
        rope_table = self._get_rope_cos_sin_table(dev, max(kv_cap, max_rope + 1))

        view_key = (id(batched_kv_model), b)
        cached_views = self._batched_kv_views_cache.get(view_key)
        if cached_views is None:
            cached_views = self._slice_batched_kv_views(batched_kv_model, b)
            self._batched_kv_views_cache[view_key] = cached_views
        kv_views, ple_view = cached_views
        ple_layer_idx = self.config.ple_layer_idx
        pinned_ple: Optional[torch.Tensor] = None
        if ple_layer_idx >= 0 and ple_view is not None:
            ple_mod = self.layers[ple_layer_idx].ple
            assert ple_mod is not None
            pinned_ple = ple_mod.prepare_host_embedding_batched(
                host_tok_ids,
                ple_view,
                active_mask=active_mask,
                out_dtype=exec_dtype,
                pin=is_cuda,
            )

        kv_ptrs = tuple(int(kv.key.data_ptr()) for kv in kv_views)
        full_sig = (
            b,
            int(self._graph_generation),
            str(dev),
            exec_dtype,
            int(kv_cap),
            int(rope_table.data_ptr()),
            int(rope_table.shape[0]),
            kv_ptrs,
        )

        def _alloc_buffers() -> dict[str, Any]:
            with torch.inference_mode(False), torch.no_grad():
                pin_kw = {"pin_memory": True} if is_cuda else {}
                host_tok = torch.zeros((b, 1), dtype=torch.int32, device="cpu", **pin_kw)
                host_kv_pos = torch.zeros((b,), dtype=torch.int32, device="cpu", **pin_kw)
                host_kv_seq = torch.zeros((b,), dtype=torch.int32, device="cpu", **pin_kw)
                host_rope = torch.zeros((b, 3), dtype=torch.int32, device="cpu", **pin_kw)
                static_tok = torch.zeros((b, 1), dtype=torch.int32, device=dev)
                static_kv_pos = torch.zeros((b,), dtype=torch.int32, device=dev)
                static_kv_seq = torch.zeros((b,), dtype=torch.int32, device=dev)
                static_rope = torch.zeros((b, 3), dtype=torch.int32, device=dev)
                static_ple = (
                    torch.empty_like(pinned_ple, device=dev)
                    if pinned_ple is not None
                    else None
                )
                static_logits = torch.empty((b, int(self.vocab_size)), dtype=exec_dtype, device=dev)
                static_next_tok = torch.empty((b, 1), dtype=torch.long, device=dev)
                need_arange = (not is_cuda) or any(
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
            return {
                "sig": full_sig,
                "host_tok": host_tok,
                "host_kv_pos": host_kv_pos,
                "host_kv_seq": host_kv_seq,
                "host_rope": host_rope,
                "static_tok": static_tok,
                "static_kv_pos": static_kv_pos,
                "static_kv_seq": static_kv_seq,
                "static_rope": static_rope,
                "static_ple": static_ple,
                "static_logits": static_logits,
                "static_next_tok": static_next_tok,
                "static_kv_arange": static_kv_arange,
            }

        def _upload_inputs(bufs: dict[str, Any]) -> None:
            for i in range(b):
                bufs["host_tok"][i, 0] = int(host_tok_ids[i])
                bufs["host_kv_pos"][i] = int(kv_pos_list[i])
                bufs["host_kv_seq"][i] = int(kv_seqlen_list[i])
                rp = int(rope_pos_list[i])
                bufs["host_rope"][i, 0] = rp
                bufs["host_rope"][i, 1] = rp
                bufs["host_rope"][i, 2] = rp
            bufs["static_tok"].copy_(bufs["host_tok"], non_blocking=is_cuda)
            bufs["static_kv_pos"].copy_(bufs["host_kv_pos"], non_blocking=is_cuda)
            bufs["static_kv_seq"].copy_(bufs["host_kv_seq"], non_blocking=is_cuda)
            bufs["static_rope"].copy_(bufs["host_rope"], non_blocking=is_cuda)
            if pinned_ple is not None and bufs["static_ple"] is not None:
                bufs["static_ple"].copy_(pinned_ple, non_blocking=is_cuda)

        # Eager path (CPU, sparse QSA > indexer_budget, or CUDA graphs disabled)
        if not use_cuda_graph:
            bufs = self._batched_whole_warmed.get(b)
            if bufs is None or bufs["sig"] != full_sig:
                bufs = _alloc_buffers()
                self._batched_whole_warmed[b] = bufs
            _upload_inputs(bufs)
            self._batched_whole_graph_forward_body(
                b,
                bufs["static_tok"],
                bufs["static_kv_pos"],
                bufs["static_kv_seq"],
                bufs["static_rope"],
                bufs["static_ple"],
                bufs["static_kv_arange"],
                rope_table,
                kv_views,
                ple_view,
                exec_dtype,
                bufs["static_logits"],
                bufs["static_next_tok"],
                batched_sparse_seqlens=kv_seqlen_list if use_sparse else None,
            )
            if counters is not None and not capture_only:
                counters.forward_calls += 1
                counters.tokens_processed += sum(1 for a in active_mask if a)
                counters.layers_executed += len(self.layers)
            return bufs["static_logits"], bufs["static_next_tok"]

        # Fast path: captured Whole-Model Batched CUDA Graph for bucket B!
        entry = self._batched_whole_graphs.get(b)
        if entry is not None and entry["sig"] == full_sig and not capture_only:
            _upload_inputs(entry)
            entry["graph"].replay()
            if counters is not None:
                counters.forward_calls += 1
                counters.tokens_processed += sum(1 for a in active_mask if a)
                counters.layers_executed += len(self.layers)
                if hasattr(counters, "whole_graph_replays"):
                    counters.whole_graph_replays += 1
            return entry["static_logits"], entry["static_next_tok"]

        if entry is not None:
            _reset_cuda_graph_entry(entry)
            self._batched_whole_graphs.pop(b, None)

        warm = self._batched_whole_warmed.get(b)
        if warm is None or warm["sig"] != full_sig:
            warm = _alloc_buffers()
            self._batched_whole_warmed[b] = warm
            _upload_inputs(warm)
            self._batched_whole_graph_forward_body(
                b,
                warm["static_tok"],
                warm["static_kv_pos"],
                warm["static_kv_seq"],
                warm["static_rope"],
                warm["static_ple"],
                warm["static_kv_arange"],
                rope_table,
                kv_views,
                ple_view,
                exec_dtype,
                warm["static_logits"],
                warm["static_next_tok"],
            )
            if not capture_only:
                if counters is not None:
                    counters.forward_calls += 1
                    counters.tokens_processed += sum(1 for a in active_mask if a)
                    counters.layers_executed += len(self.layers)
                return warm["static_logits"], warm["static_next_tok"]

        _upload_inputs(warm)
        cap_stream = self._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
        torch.cuda.synchronize(dev)
        cap_stream.wait_stream(cur_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            self._batched_whole_graph_forward_body(
                b,
                warm["static_tok"],
                warm["static_kv_pos"],
                warm["static_kv_seq"],
                warm["static_rope"],
                warm["static_ple"],
                warm["static_kv_arange"],
                rope_table,
                kv_views,
                ple_view,
                exec_dtype,
                warm["static_logits"],
                warm["static_next_tok"],
            )
        cur_stream.wait_stream(cap_stream)
        if not capture_only:
            graph.replay()
        self._batched_whole_graphs[b] = {**warm, "graph": graph}
        if counters is not None and not capture_only:
            counters.forward_calls += 1
            counters.tokens_processed += sum(1 for a in active_mask if a)
            counters.layers_executed += len(self.layers)
            if hasattr(counters, "whole_graph_captures"):
                counters.whole_graph_captures += 1
        return warm["static_logits"], warm["static_next_tok"]

    def sync_batched_slot_k_pools(
        self,
        batched_kv_model: KVCacheModel,
        slot_idx: int,
        seq_len: int,
        exec_dtype: torch.dtype,
    ) -> None:
        """Materialize any unbuilt QSA k_pool blocks for ``slot_idx`` up to ``seq_len // R`` before caching."""
        b = int(slot_idx)
        L = int(seq_len)
        for layer, kv in zip(self.layers, batched_kv_model.caches):
            if not isinstance(kv, QSAKVCache) or kv.k_raw is None or kv.k_pool is None:
                continue
            attn = layer.self_attn
            if attn.indexer is None:
                continue
            R = kv.compress_ratio
            n_pools = L // R
            pool_built = getattr(kv, "_batched_pool_built", None)
            p_done = int(pool_built[b]) if (pool_built is not None and b < len(pool_built)) else 0
            if n_pools > p_done:
                idx_dim = attn.indexer.head_dim
                raw_blks = kv.k_raw[b : b + 1, p_done * R : n_pools * R].view(1, n_pools - p_done, R, idx_dim)
                k_mean = raw_blks.float().mean(dim=2).to(exec_dtype)
                k_normed = attn.indexer.k_layernorm(k_mean).unsqueeze(1)
                pos_b = (
                    kv.pos_raw[b, :, p_done * R : n_pools * R : R]
                    if (kv.pos_raw is not None and kv.pos_raw.ndim == 3)
                    else kv.pos_raw[:, p_done * R : n_pools * R : R]
                )
                pool_freqs = attn._compute_pool_freqs(pos_b, kv.key.device)
                k_rot, _ = apply_partial_rope(k_normed, k_normed, pool_freqs, attn.rotary_dim)
                kv.k_pool[b : b + 1, p_done:n_pools] = k_rot.squeeze(1).to(kv.k_pool.dtype)
                if pool_built is not None and b < len(pool_built):
                    pool_built[b] = n_pools

    def _get_graph_capture_stream(self, device: torch.device):
        key = str(device)
        stream = self._graph_capture_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                torch.cuda.current_blas_handle()
                one = torch.empty((2, 2), device=device, dtype=torch.float32)
                torch.addmm(one[0], one, one)
            self._graph_capture_streams[key] = stream
        return stream

    def _build_block_graph_signature(
        self,
        layer_idx: int,
        layer: Qwen4TransformerBlock,
        res_hc: torch.Tensor,
        past_kv: Any,
        freqs_cis: Any,
        has_padding_mask: bool,
    ) -> Optional[tuple[Any, ...]]:
        """Validate full GPU residency & graph safety for one single-token decode block; return signature or None."""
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
            or getattr(layer, "_v_block", None) is not None
            or not res_hc.is_cuda
            or res_hc.shape[0] != 1
            or res_hc.shape[1] != 1
            or layer.has_ple
            or has_padding_mask
            or past_kv is None
            or int(getattr(past_kv, "index", 0)) <= 0
            or freqs_tensors is None
        ):
            return None

        dev = res_hc.device
        # Attention layer graph safety: require dense KV without active QSA indexer.
        if layer.layer_type != "linear_attention":
            if layer.self_attn.indexer is not None:
                return None
            if past_kv.key is None or past_kv.value is None or past_kv.key.device != dev or past_kv.value.device != dev:
                return None
            if int(past_kv.index) >= int(past_kv.key.shape[2]):
                return None
            kv_sig = (
                "qsa_bf16",
                int(past_kv.key.data_ptr()),
                tuple(past_kv.key.shape),
                str(past_kv.key.dtype),
                int(past_kv.value.data_ptr()),
                tuple(past_kv.value.shape),
                str(past_kv.value.dtype),
            )
        else:
            if (
                past_kv.conv_state is None
                or past_kv.recurrent_state is None
                or past_kv.conv_state.device != dev
                or past_kv.recurrent_state.device != dev
            ):
                return None
            kv_sig = (
                "gdn",
                int(past_kv.conv_state.data_ptr()),
                tuple(past_kv.conv_state.shape),
                str(past_kv.conv_state.dtype),
                int(past_kv.recurrent_state.data_ptr()),
                tuple(past_kv.recurrent_state.shape),
                str(past_kv.recurrent_state.dtype),
            )

        # Verify MoE path is zero-sync CUDA Graph safe (Fast Path 1 grouped NVFP4 OR Fast Path 2 dense BMM).
        mlp = layer.mlp
        if isinstance(mlp, Qwen4SparseMoe):
            if mlp.num_experts != 256 or mlp.top_k != 8:
                return None
            if comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", dev) is None:
                return None
            gu_proj = mlp.experts.gate_up_proj
            dn_proj = mlp.experts.down_proj
            gu_nvfp4 = getattr(gu_proj, "nvfp4_bank", None)
            dn_nvfp4 = getattr(dn_proj, "nvfp4_bank", None)
            if gu_nvfp4 is not None and dn_nvfp4 is not None:
                if comfy.ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_dp4a_ws", dev) is None:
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

        # Validate EVERY submodule, parameter, buffer, VBAR signature, and patch state is resident & unpatched.
        storage_sig: list[Any] = []
        vbar_sig: list[Any] = []
        for sub in layer.modules():
            if len(getattr(sub, "weight_function", ())) > 0 or len(getattr(sub, "bias_function", ())) > 0:
                return None
            if getattr(sub, "weight_lowvram_function", None) is not None:
                return None
            if hasattr(sub, "_v"):
                if getattr(sub, "comfy_cast_weights", False):
                    return None
                vs = getattr(sub, "_v_signature", None)
                if vs is None:
                    return None
                vbar_sig.append((id(sub), id(sub._v), str(vs)))
            for p in sub._parameters.values():
                if p is None:
                    continue
                raw = p._qdata if isinstance(p, comfy.ops.QuantizedTensor) else p
                if raw.is_meta or raw.device != dev:
                    return None
                storage_sig.append((int(raw.data_ptr()), tuple(raw.shape), str(raw.dtype), _tensor_version_safe(raw)))
            for b in sub._buffers.values():
                if b is None:
                    continue
                if b.is_meta or b.device != dev:
                    return None
                storage_sig.append((int(b.data_ptr()), tuple(b.shape), str(b.dtype), _tensor_version_safe(b)))

        freqs_sig = tuple((tuple(t.shape), str(t.dtype)) for t in freqs_tensors)
        return (
            self._graph_generation,
            layer_idx,
            str(dev),
            tuple(res_hc.shape),
            str(res_hc.dtype),
            freqs_sig,
            kv_sig,
            tuple(vbar_sig),
            tuple(storage_sig),
        )

    def _run_block_with_cuda_graph(
        self,
        layer_idx: int,
        layer: Qwen4TransformerBlock,
        res_hc: torch.Tensor,
        past_kv: Any,
        freqs_cis: Any,
        sig: tuple[Any, ...],
        counters: Optional[Any],
    ) -> Optional[torch.Tensor]:
        """Execute a validated resident block via CUDA Graph capture/replay, or warm on first hit."""
        entry = self._block_graphs.get(layer_idx)
        if entry is not None and entry["sig"] == sig:
            entry["static_in"].copy_(res_hc)
            if isinstance(entry["static_freqs"], tuple):
                for dst_f, src_f in zip(entry["static_freqs"], freqs_cis):
                    dst_f.copy_(src_f)
            else:
                entry["static_freqs"].copy_(freqs_cis)
            if entry["static_kv_pos"] is not None:
                entry["static_kv_pos"].fill_(int(past_kv.index))
            entry["graph"].replay()
            if counters is not None and hasattr(counters, "graph_block_replays"):
                counters.graph_block_replays += 1
            return entry["static_out"].clone()

        # Drop any stale graph for this layer_idx before warming/re-capturing.
        if entry is not None:
            _reset_cuda_graph_entry(entry)
            self._block_graphs.pop(layer_idx, None)

        # Warm once eagerly on first encounter of this signature (initializes cuBLAS/NVRTC handles safely).
        if self._block_graph_warmed.get(layer_idx) != sig:
            self._block_graph_warmed[layer_idx] = sig
            return None

        dev = res_hc.device
        cap_stream = self._get_graph_capture_stream(dev)
        static_in = res_hc.detach().clone()
        static_freqs = (
            tuple(t.detach().clone() for t in freqs_cis)
            if isinstance(freqs_cis, tuple)
            else freqs_cis.detach().clone()
        )
        static_out = torch.empty_like(static_in)
        static_kv_pos = None
        static_kv_arange = None
        if layer.layer_type != "linear_attention":
            static_kv_pos = torch.tensor([int(past_kv.index)], dtype=torch.long, device=dev)
            cap = int(past_kv.key.shape[2])
            static_kv_arange = torch.arange(cap, dtype=torch.long, device=dev).view(1, 1, 1, cap)

        cur_stream = torch.cuda.current_stream(dev)
        torch.cuda.synchronize(dev)
        cap_stream.wait_stream(cur_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            out_cap, _ = layer(
                static_in,
                attention_mask=None,
                freqs_cis=static_freqs,
                optimized_attention=None,
                past_key_value=past_kv,
                position_ids=None,
                input_ids=None,
                ple_state=None,
                has_padding_mask=False,
                graph_kv_pos=static_kv_pos,
                graph_kv_arange=static_kv_arange,
            )
            static_out.copy_(out_cap)
        cur_stream.wait_stream(cap_stream)
        # PyTorch graph capture records without executing: replay ONCE to perform the current decode step!
        graph.replay()
        self._block_graphs[layer_idx] = {
            "sig": sig,
            "graph": graph,
            "static_in": static_in,
            "static_freqs": static_freqs,
            "static_out": static_out,
            "static_kv_pos": static_kv_pos,
            "static_kv_arange": static_kv_arange,
        }
        if counters is not None and hasattr(counters, "graph_block_captures"):
            counters.graph_block_captures += 1
        return static_out.clone()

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

        host_token_ids = kwargs.get("host_token_ids", None)
        next_key_values = list(past_key_values) if past_key_values is not None else []
        counters = getattr(self, "execution_counters", None)
        if counters is not None:
            counters.forward_calls += 1
            counters.tokens_processed += int(batch_size * seq_len)
        for i, layer in enumerate(self.layers):
            if counters is not None:
                counters.layers_executed += 1
                if self.config.layer_types[i] == "linear_attention":
                    counters.gdn_layers_executed += 1
                else:
                    counters.qsa_layers_executed += 1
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
                    # Opt-in safe resident block CUDA Graph capture/replay for single-token decode.
                    graph_out = None
                    if self.enable_block_cuda_graphs:
                        gsig = self._build_block_graph_signature(i, layer, res_hc, past_kv, freqs_cis, has_padding_mask)
                        if gsig is not None:
                            graph_out = self._run_block_with_cuda_graph(i, layer, res_hc, past_kv, freqs_cis, gsig, counters)
                        elif counters is not None and hasattr(counters, "graph_block_eager_fallbacks"):
                            counters.graph_block_eager_fallbacks += 1

                    if graph_out is not None:
                        res_hc = graph_out
                        if next_key_values:
                            next_key_values[i] = past_kv
                        return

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

class Qwen4(BaseLlama, BaseGenerate, torch.nn.Module):
    def __init__(self, config_dict: dict, dtype, device, operations=None, ops=None):
        super().__init__()
        self.persist_cuda_graphs: bool = False
        self._mtp_draft_graph: Optional[dict[str, Any]] = None
        self._mtp_draft_warmed: Optional[dict[str, Any]] = None
        self._mtp_sync_graph: Optional[dict[str, Any]] = None
        self._mtp_sync_warmed: Optional[dict[str, Any]] = None
        self._mtp_kv_pool: dict[Any, Any] = {}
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

    def invalidate_cuda_graphs(self) -> int:
        """Reset and clear all MTP and transformer CUDA Graphs, KV pools, and helper buffers."""
        n = (1 if self._mtp_draft_graph is not None else 0) + (
            1 if self._mtp_sync_graph is not None else 0
        )
        _reset_cuda_graph_entry(self._mtp_draft_graph)
        _reset_cuda_graph_entry(self._mtp_sync_graph)
        self._mtp_draft_graph = None
        self._mtp_draft_warmed = None
        self._mtp_sync_graph = None
        self._mtp_sync_warmed = None
        self._mtp_kv_pool.clear()
        if hasattr(self, "model") and self.model is not None:
            n += self.model.invalidate_cuda_graphs()
        return n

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

    def _validate_mtp_draft_graph_eligibility(
        self,
        device: torch.device,
        exec_dtype: torch.dtype,
        mtp_kv: QSAKVCache,
    ) -> Optional[tuple[Any, ...]]:
        if (
            self.mtp is None
            or not self.model.enable_block_cuda_graphs
            or not self.model.enable_whole_model_cuda_graph
            or comfy.model_management.args.disable_cuda_graphs
            or device.type != "cuda"
            or exec_dtype != torch.bfloat16
            or mtp_kv.key is None
            or mtp_kv.value is None
            or mtp_kv.key.is_meta
            or mtp_kv.key.device != device
            or mtp_kv.key.dtype != torch.bfloat16
        ):
            return None
        if comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_qknorm_rope_kv_bf16", device) is None:
            return None
        layer0 = self.mtp.layers[0]
        if (
            layer0.self_attn.indexer is not None
            and mtp_kv.k_raw is not None
            and comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_indexer_update_step_bf16", device) is None
        ):
            return None
        mlp = layer0.mlp
        if isinstance(mlp, Qwen4SparseMoe):
            if mlp.num_experts != 256 or mlp.top_k != 8:
                return None
            if comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", device) is None:
                return None
        weight_sig: list[Any] = []
        mods_to_check = [self.mtp, self.model.embed_tokens]
        if hasattr(self.model, "lm_head"):
            mods_to_check.append(self.model.lm_head)
        for root in mods_to_check:
            for sub in root.modules():
                if len(getattr(sub, "weight_function", ())) > 0 or len(getattr(sub, "bias_function", ())) > 0:
                    return None
                if getattr(sub, "weight_lowvram_function", None) is not None:
                    return None
                if hasattr(sub, "_v") and getattr(sub, "comfy_cast_weights", False):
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
        kv_cap = int(mtp_kv.key.shape[2])
        return (
            self.model._graph_generation,
            str(device),
            str(exec_dtype),
            kv_cap,
            int(mtp_kv.key.data_ptr()),
            int(mtp_kv.value.data_ptr()),
            tuple(weight_sig),
        )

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
        static_logits: torch.Tensor,
        static_next_tok: torch.Tensor,
        static_out_hc: torch.Tensor,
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
        static_out_hc.copy_(out_hc)
        if hasattr(self.model, "lm_head"):
            logits = self.model.lm_head(out)[:, -1]
        else:
            emb = self.model.embed_tokens
            if not getattr(emb, "comfy_cast_weights", False):
                logits = F.linear(out[:, -1], emb.weight.to(out), None)
            else:
                with comfy.ops.CastBiasWeightContext(emb, out[:, -1], offloadable=True) as (weight, _bias):
                    logits = F.linear(out[:, -1], weight, None)
        static_logits.copy_(logits)
        torch.argmax(logits, dim=-1, keepdim=True, out=static_next_tok)

    def _run_mtp_draft_graph_step(
        self,
        sig: tuple[Any, ...],
        host_tok_id: int,
        in_hc: torch.Tensor,
        kv_pos: int,
        rope_pos_int: int,
        mtp_kv: QSAKVCache,
        exec_dtype: torch.dtype,
        counters: Optional[Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.mtp is not None
        dev = self.model.embed_tokens.weight.device
        kv_cap = int(sig[3])
        rope_table = self.model._get_rope_cos_sin_table(dev, max(kv_cap, rope_pos_int + 1))
        full_sig = (sig, int(rope_table.data_ptr()), int(rope_table.shape[0]))

        def _update(entry_dict: dict[str, Any]) -> None:
            hm = entry_dict["host_meta_i32"]
            hm[0] = int(host_tok_id)
            hm[1] = int(kv_pos)
            hm[2] = int(kv_pos + 1)
            hm[3] = int(rope_pos_int)
            hm[4] = int(rope_pos_int)
            hm[5] = int(rope_pos_int)
            entry_dict["static_meta_gpu"].copy_(hm, non_blocking=True)
            entry_dict["static_in_hc"].copy_(in_hc)

        entry = self._mtp_draft_graph
        if entry is not None and entry["sig"] == full_sig:
            _update(entry)
            entry["graph"].replay()
            if counters is not None and hasattr(counters, "mtp_draft_graph_replays"):
                counters.mtp_draft_graph_replays += 1
            return entry["static_logits"], entry["static_next_tok"], entry["static_out_hc"]

        if entry is not None:
            _reset_cuda_graph_entry(entry)
            self._mtp_draft_graph = None

        warm = self._mtp_draft_warmed
        if warm is None or warm["sig"] != full_sig:
            with torch.inference_mode(False), torch.no_grad():
                host_meta_i32 = torch.zeros((8,), dtype=torch.int32, device="cpu", pin_memory=True)
                static_meta_gpu = torch.zeros((8,), dtype=torch.int32, device=dev)
                static_in_hc = torch.empty_like(in_hc, device=dev)
                static_out_hc = torch.empty_like(in_hc, device=dev)
                static_logits = torch.empty((1, int(self.model.vocab_size)), dtype=exec_dtype, device=dev)
                static_next_tok = torch.empty((1, 1), dtype=torch.long, device=dev)
                need_arange = (
                    self.mtp.layers[0].self_attn.head_dim != 256
                    or comfy_kitchen is None
                    or not comfy_kitchen.flash_attention_decode_gqa_is_available(dev, exec_dtype)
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
                "static_in_hc": static_in_hc,
                "static_out_hc": static_out_hc,
                "static_logits": static_logits,
                "static_next_tok": static_next_tok,
                "static_kv_arange": static_kv_arange,
            }
            self._mtp_draft_warmed = warm
            _update(warm)
            sm = warm["static_meta_gpu"]
            self._mtp_draft_graph_body(
                sm[0:1].view(1, 1),
                warm["static_in_hc"],
                sm[1:2],
                sm[2:3],
                sm[3:6],
                warm["static_kv_arange"],
                rope_table,
                mtp_kv,
                exec_dtype,
                warm["static_logits"],
                warm["static_next_tok"],
                warm["static_out_hc"],
            )
            return warm["static_logits"], warm["static_next_tok"], warm["static_out_hc"]

        _update(warm)
        sm = warm["static_meta_gpu"]
        cap_stream = self.model._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
        torch.cuda.synchronize(dev)
        cap_stream.wait_stream(cur_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            self._mtp_draft_graph_body(
                sm[0:1].view(1, 1),
                warm["static_in_hc"],
                sm[1:2],
                sm[2:3],
                sm[3:6],
                warm["static_kv_arange"],
                rope_table,
                mtp_kv,
                exec_dtype,
                warm["static_logits"],
                warm["static_next_tok"],
                warm["static_out_hc"],
            )
        cur_stream.wait_stream(cap_stream)
        graph.replay()
        self._mtp_draft_graph = {**warm, "graph": graph}
        if counters is not None and hasattr(counters, "mtp_draft_graph_captures"):
            counters.mtp_draft_graph_captures += 1
        return warm["static_logits"], warm["static_next_tok"], warm["static_out_hc"]

    def _run_mtp_kv_sync_graph_step(
        self,
        sig: tuple[Any, ...],
        host_tok_id: int,
        in_hc: torch.Tensor,
        kv_pos: int,
        rope_pos_int: int,
        mtp_kv: QSAKVCache,
        exec_dtype: torch.dtype,
    ) -> None:
        """Populate one MTP KV slot without running lm_head/argmax."""
        assert self.mtp is not None
        dev = self.model.embed_tokens.weight.device
        kv_cap = int(sig[3])
        rope_table = self.model._get_rope_cos_sin_table(dev, max(kv_cap, rope_pos_int + 1))
        full_sig = (sig, int(rope_table.data_ptr()), int(rope_table.shape[0]))

        def _update(entry_dict: dict[str, Any]) -> None:
            hm = entry_dict["host_meta_i32"]
            hm[0] = int(host_tok_id)
            hm[1] = int(kv_pos)
            hm[2] = int(kv_pos + 1)
            hm[3] = int(rope_pos_int)
            hm[4] = int(rope_pos_int)
            hm[5] = int(rope_pos_int)
            entry_dict["static_meta_gpu"].copy_(hm, non_blocking=True)
            entry_dict["static_in_hc"].copy_(in_hc)

        def _body(entry_dict: dict[str, Any]) -> None:
            sm = entry_dict["static_meta_gpu"]
            h_emb = self.model.embed_tokens(sm[0:1].view(1, 1), out_dtype=exec_dtype)
            if h_emb.dtype != exec_dtype:
                h_emb = h_emb.to(exec_dtype)
            half_rot = int(rope_table.shape[-1])
            step_rope_cs = rope_table.index_select(0, sm[3:4]).view(2, half_rot)
            self.mtp(
                h_emb,
                entry_dict["static_in_hc"],
                None,
                past_key_value=mtp_kv,
                graph_kv_pos=sm[1:2],
                graph_kv_seqlen=sm[2:3],
                graph_rope_pos=sm[3:6],
                graph_rope_cs=step_rope_cs,
                graph_kv_arange=entry_dict["static_kv_arange"],
            )

        entry = self._mtp_sync_graph
        if entry is not None and entry["sig"] == full_sig:
            _update(entry)
            entry["graph"].replay()
            return

        if entry is not None:
            _reset_cuda_graph_entry(entry)
            self._mtp_sync_graph = None

        warm = self._mtp_sync_warmed
        if warm is None or warm["sig"] != full_sig:
            with torch.inference_mode(False), torch.no_grad():
                host_meta_i32 = torch.zeros((8,), dtype=torch.int32, device="cpu", pin_memory=True)
                static_meta_gpu = torch.zeros((8,), dtype=torch.int32, device=dev)
                static_in_hc = torch.empty_like(in_hc, device=dev)
                need_arange = (
                    self.mtp.layers[0].self_attn.head_dim != 256
                    or comfy_kitchen is None
                    or not comfy_kitchen.flash_attention_decode_gqa_is_available(dev, exec_dtype)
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
                "static_in_hc": static_in_hc,
                "static_kv_arange": static_kv_arange,
            }
            self._mtp_sync_warmed = warm
            _update(warm)
            _body(warm)
            return

        _update(warm)
        cap_stream = self.model._get_graph_capture_stream(dev)
        cur_stream = torch.cuda.current_stream(dev)
        torch.cuda.synchronize(dev)
        cap_stream.wait_stream(cur_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            _body(warm)
        cur_stream.wait_stream(cap_stream)
        graph.replay()
        self._mtp_sync_graph = {**warm, "graph": graph}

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

    def _apply(self, fn, recurse=True):
        self.invalidate_cuda_graphs()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.invalidate_cuda_graphs()
        return super()._load_from_state_dict(state_dict, prefix, *args)

    def get_dynamic_vram__units(self):
        units, last_units = self.model.get_dynamic_vram__units()
        head = self.model.lm_head if hasattr(self.model, "lm_head") else self.model.embed_tokens
        hot = head if self.mtp is None else (head, self.mtp)
        extra_last = list(last_units)
        if hasattr(self.model, "lm_head"):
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
                sv = saved_fp.get(key)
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

    def forward_logits(self, input_ids: torch.Tensor, past_key_values=None, *, last_only: bool = False):
        """Run a forward pass over token IDs and return (logits [B, S_or_1, V], past_key_values)."""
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
        return logits, past_key_values

    def logits(self, x):
        inp = x[:, -1:]
        if hasattr(self.model, "lm_head"):
            out = self.model.lm_head(inp)
            counters = getattr(self.model, "execution_counters", None)
            if counters is not None:
                counters.dense_lm_head_calls += 1
            return out
        return super().logits(x)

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
        **kwargs,
    ):
        kwargs.pop("mtp", None)
        device = embeds.device
        if stop_tokens is None:
            stop_tokens = self.model.config.stop_tokens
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
        initial_tokens = state.get("penalty_tokens", initial_tokens)
        if do_sample:
            generator = torch.Generator(device=device)
            if seed is not None:
                generator.manual_seed(int(seed))
        else:
            generator = None

        dynamic_vram = comfy.memory_management.aimdo_enabled and not comfy.model_management.is_device_cpu(device)
        is_ephemeral_state = (
            model_state is None
            or (model_state in comfy.model_management.EPHEMERAL_MODELS and not bool(state))
        )
        use_pooled_kv = (
            not dynamic_vram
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
        next_pos = int(position_ids[:, -1].max()) + 1 if position_ids is not None else None
        decode_tokens = torch.empty((embeds.shape[0], 1), dtype=torch.long, device=device)
        penalize = penalty_active(repetition_penalty, presence_penalty)
        penalty_mask = None
        last_host_token_id: Optional[int] = None
        counters = getattr(self.model, "execution_counters", None)

        # Compute max dense whole-model graph past_len (exact handoff to eager sparse QSA at indexer_budget).
        cfg = self.model.config
        has_qsa_indexer = (
            cfg.indexer_n_heads > 0
            and cfg.indexer_head_dim > 0
            and cfg.indexer_compress_ratio > 1
            and cfg.indexer_budget >= cfg.indexer_compress_ratio
        )
        indexer_dense_limit = int(cfg.indexer_budget) if has_qsa_indexer else max_cache_len

        whole_graph_stack: Optional[contextlib.ExitStack] = None
        whole_graph_sig: Optional[tuple[Any, ...]] = None
        whole_graph_kv_cap = max_cache_len
        whole_graph_checked = False
        pending_graph_out: Optional[tuple[torch.Tensor, torch.Tensor]] = None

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
            for step in tqdm(range(max_length), desc="Generating tokens"):
                if step == 0:
                    x, _, past_key_values = self.prefill(
                        embeds,
                        past_key_values,
                        position_ids=position_ids,
                        input_ids=initial_input_ids,
                        ple_state=ple_state,
                        embeds_info=embeds_info,
                    )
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
                    token_id = int(decode_tokens[0].item())
                    last_host_token_id = token_id
                    generated_token_ids.append(token_id)
                    report_generated_tokens(generated_token_ids)
                    if hasattr(self.model.embed_tokens, "_v"):
                        vbar = self.model.embed_tokens._v[0]
                        comfy.model_management.reset_cast_buffers()
                        vbar.set_watermark(vbar.max_size)
                    pbar.update(1)
                    if token_id in stop_tokens:
                        break
                    continue

                # Decode steps (step >= 1): try Whole-Model 40-Layer + lm_head + argmax CUDA Graph!
                comfy.model_management.throw_exception_if_processing_interrupted()
                past_len = int(past_key_values[0].index) if past_key_values else 0

                if not whole_graph_checked and decode_tokens.shape[0] == 1:
                    whole_graph_checked = True
                    # Check that no KV WritableWeight uses DynamicVRAM cast before opening persistent cast context.
                    kv_all_resident = True
                    if isinstance(cache, KVCacheModel):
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

                max_graph_past = min(whole_graph_kv_cap, indexer_dense_limit)
                if pending_graph_out is not None or (
                    whole_graph_sig is not None
                    and last_host_token_id is not None
                    and past_len > 0
                    and past_len < max_graph_past
                ):
                    if pending_graph_out is not None:
                        static_logits, static_next_tok = pending_graph_out
                        pending_graph_out = None
                    else:
                        cur_rope_pos = next_pos if next_pos is not None else past_len
                        static_logits, static_next_tok = self.model._run_whole_model_graph_step(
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

                    # Pipeline: launch step+1's captured graph BEFORE report_generated_tokens / pbar / tqdm
                    # so host/WebSocket overhead overlaps completely with GPU execution!
                    next_step_past = int(past_key_values[0].index) if past_key_values else 0
                    if (
                        token_id not in stop_tokens
                        and (step + 1) < max_length
                        and whole_graph_sig is not None
                        and self.model._whole_graph is not None
                        and next_step_past < max_graph_past
                    ):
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
                    # Seamless handoff to eager decode (DynamicVRAM, CPU, >= indexer_budget, LoRA, --disable-cuda-graphs).
                    _exit_whole_graph_stack()
                    if last_host_token_id is not None and decode_tokens.shape[0] == 1:
                        decode_tokens.fill_(int(last_host_token_id))
                    embed = self.model.embed_tokens
                    if (
                        hasattr(embed, "_v")
                        and embed.weight_lowvram_function is None
                        and len(embed.weight_function) == 0
                        and comfy.ops.vbar_above_watermark(embed)
                    ):
                        step_embeds = embed.host_rows(decode_tokens, out_dtype=execution_dtype)
                    else:
                        step_embeds = embed(decode_tokens).to(execution_dtype)
                    current_input_ids = decode_tokens if initial_input_ids is not None else None
                    step_pos_ids = torch.tensor([[next_pos]], device=device) if next_pos is not None else None
                    extra = {}
                    if last_host_token_id is not None:
                        extra["host_token_ids"] = [last_host_token_id]
                    x, _, past_key_values = self.model.forward(
                        None,
                        embeds=step_embeds,
                        attention_mask=None,
                        past_key_values=past_key_values,
                        input_ids=current_input_ids,
                        position_ids=step_pos_ids,
                        ple_state=ple_state,
                        embeds_info=None,
                        **extra,
                    )
                    logits = self.logits(x)[:, -1]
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
                    del next_token, logits, x, step_embeds, step_pos_ids
                    token_id = int(decode_tokens[0].item())

                last_host_token_id = token_id
                generated_token_ids.append(token_id)
                report_generated_tokens(generated_token_ids)
                if next_pos is not None:
                    next_pos += 1
                pbar.update(1)
                if token_id in stop_tokens:
                    break
        finally:
            _exit_whole_graph_stack()
            comfy.model_prefetch.cleanup_prefetch_queues()
            if not (self.persist_cuda_graphs or getattr(self.model, "persist_cuda_graphs", False)):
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
        if len(tokens_only) != 1:
            raise ValueError(f"Qwen4 PLE token expansion requires batch_size == 1, got batch_size={len(tokens_only)}")
        cfg = self.transformer.model.config
        img_id = cfg.ple_image_token_id if cfg.ple_image_token_id is not None else cfg.ple_eos_token_id
        ids: list[int] = []
        embed_map = {int(info["index"]): int(info["size"]) for info in embeds_info}
        for t in tokens_only[0]:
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
            eff_cfg = {**cfg, **mo.get("qwen4_model_config", {})}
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
    whole_graph_captures: int = 0
    whole_graph_replays: int = 0
    whole_graph_eager_fallbacks: int = 0

    def reset(self) -> None:
        for fname in self.__dataclass_fields__:
            setattr(self, fname, 0)

    def as_dict(self) -> dict[str, int]:
        return {fname: int(getattr(self, fname)) for fname in self.__dataclass_fields__}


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
                if nvfp4_bank is not None:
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
