"""
The Ideogram 4 transformer is a NextDiT/Lumina2-family single-stream model
consumes Qwen3-VL hidden-state features (concatenated from 13 layers -> 53248 dims)
packs ``[text tokens, image tokens]`` into one sequence with block-diagonal segment attention and 3D interleaved MRoPE.
Ideogram 4.6 adds VAE-latent reference image tokens between the text and the image: ``[text, references, image]``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.lumina.model import FeedForward
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_masked
from comfy.ldm.modules.torus import torus_layout
from comfy.text_encoders.llama import precompute_freqs_cis

SEQUENCE_PADDING_INDICATOR = -1
# Image grid coordinates are offset so they never collide with text positions
IMAGE_POSITION_OFFSET = 65536
# Ideogram 4.6 references continue the user turn, so the prompt template's trailing "<|im_start|>assistant\n" is dropped
ASSISTANT_PROMPT_TOKENS = 3


def _split_half_rope_matrix(freqs_cis):
    cos, sin, neg_sin = freqs_cis
    half_dim = sin.shape[-1]
    matrix = torch.stack(
        (cos[..., :half_dim], neg_sin, sin, cos[..., half_dim:]), dim=-1
    )
    return matrix.reshape(*matrix.shape[:-1], 2, 2).unsqueeze(2)


def _apply_rope_split_half1(x, freqs_cis):
    x_dtype = x.dtype
    x = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(freqs_cis.dtype)
    output = freqs_cis[..., 0] * x[..., 0] + freqs_cis[..., 1] * x[..., 1]
    return output.movedim(-1, -2).reshape(*x.shape[:-3], -1).to(x_dtype)


class Ideogram4Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, eps=1e-5, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.hidden_size = hidden_size

        self.qkv = operations.Linear(hidden_size, hidden_size * 3, bias=False, dtype=dtype, device=device)
        self.norm_q = operations.RMSNorm(self.head_dim, eps=eps, elementwise_affine=True, dtype=dtype, device=device)
        self.norm_k = operations.RMSNorm(self.head_dim, eps=eps, elementwise_affine=True, dtype=dtype, device=device)
        self.o = operations.Linear(hidden_size, hidden_size, bias=False, dtype=dtype, device=device)

    def forward(self, x, attn_mask, freqs_cis, transformer_options={}):
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)

        if comfy.model_management.in_training:
            q = _apply_rope_split_half1(self.norm_q(q), freqs_cis)
            k = _apply_rope_split_half1(self.norm_k(k), freqs_cis)
        else:
            q_scale, _, q_offload_stream = comfy.ops.cast_bias_weight(self.norm_q, q, offloadable=True)
            k_scale, _, k_offload_stream = comfy.ops.cast_bias_weight(self.norm_k, k, offloadable=True)
            q, k = comfy.quant_ops.ck.rms_rope_split_half(
                q, k, freqs_cis, q_scale, k_scale, self.norm_q.eps
            )
            comfy.ops.uncast_bias_weight(self.norm_q, q_scale, None, q_offload_stream)
            comfy.ops.uncast_bias_weight(self.norm_k, k_scale, None, k_offload_stream)

        # (B, heads, L, head_dim)
        q = AttentionTensorContainer(q.transpose(1, 2))
        k = AttentionTensorContainer(k.transpose(1, 2))
        v = AttentionTensorContainer(v.transpose(1, 2))
        del qkv

        out = optimized_attention_masked(q, k, v, self.num_heads, attn_mask, skip_reshape=True, preferred_attention=self.comfy_attention, transformer_options=transformer_options)
        return self.o(out)


class Ideogram4TransformerBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_heads, norm_eps, adaln_dim, dtype=None, device=None, operations=None):
        super().__init__()
        self.attention = Ideogram4Attention(hidden_size, num_heads, eps=1e-5, dtype=dtype, device=device, operations=operations)
        self.feed_forward = FeedForward(
            dim=hidden_size, hidden_dim=intermediate_size, multiple_of=1, ffn_dim_multiplier=None,
            operation_settings={"operations": operations, "dtype": dtype, "device": device},
        )

        self.attention_norm1 = operations.RMSNorm(hidden_size, eps=norm_eps, elementwise_affine=True, dtype=dtype, device=device)
        self.ffn_norm1 = operations.RMSNorm(hidden_size, eps=norm_eps, elementwise_affine=True, dtype=dtype, device=device)
        self.attention_norm2 = operations.RMSNorm(hidden_size, eps=norm_eps, elementwise_affine=True, dtype=dtype, device=device)
        self.ffn_norm2 = operations.RMSNorm(hidden_size, eps=norm_eps, elementwise_affine=True, dtype=dtype, device=device)

        self.adaln_modulation = operations.Linear(adaln_dim, 4 * hidden_size, bias=True, dtype=dtype, device=device)

    def forward(self, x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
        mod = self.adaln_modulation(adaln_input)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
        gate_msa = torch.tanh(gate_msa)
        gate_mlp = torch.tanh(gate_mlp)
        scale_msa = 1.0 + scale_msa
        scale_mlp = 1.0 + scale_mlp

        attn_out = self.attention(self.attention_norm1(x) * scale_msa, attn_mask, freqs_cis, transformer_options=transformer_options)
        x = x + gate_msa * self.attention_norm2(attn_out)
        x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        return x


def _sinusoidal_embedding(t, dim, scale=1e4):
    t = t.to(torch.float32)
    half = dim // 2
    freq = math.log(scale) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class Ideogram4EmbedScalar(nn.Module):
    def __init__(self, dim, input_range=(0.0, 1.0), dtype=None, device=None, operations=None):
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        self.mlp_in = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)
        self.mlp_out = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)

    def forward(self, x, dtype):
        x = x.to(torch.float32)
        scaled = 1e4 * (x - self.range_min) / (self.range_max - self.range_min)
        emb = _sinusoidal_embedding(scaled, self.dim)
        emb = emb.to(dtype)
        emb = F.silu(self.mlp_in(emb))
        return self.mlp_out(emb)


class Ideogram4FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, adaln_dim, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm_final = operations.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False, dtype=dtype, device=device)
        self.linear = operations.Linear(hidden_size, out_channels, bias=True, dtype=dtype, device=device)
        self.adaln_modulation = operations.Linear(adaln_dim, hidden_size, bias=True, dtype=dtype, device=device)

    def forward(self, x, c):
        scale = 1.0 + self.adaln_modulation(F.silu(c))
        return self.linear(self.norm_final(x) * scale)


class Ideogram4Transformer(nn.Module):
    """A single Ideogram 4 backbone operating on a packed token sequence."""

    def __init__(self, emb_dim, num_layers, num_heads, intermediate_size, adaln_dim,
                 in_channels, llm_features_dim, rope_theta, mrope_section, norm_eps, ref_in_channels=None,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.head_dim = emb_dim // num_heads
        self.rope_theta = rope_theta
        self.mrope_section = tuple(mrope_section)

        self.input_proj = operations.Linear(in_channels, emb_dim, bias=True, dtype=dtype, device=device)
        self.llm_cond_norm = operations.RMSNorm(llm_features_dim, eps=1e-6, elementwise_affine=True, dtype=dtype, device=device)
        self.llm_cond_proj = operations.Linear(llm_features_dim, emb_dim, bias=True, dtype=dtype, device=device)
        self.t_embedding = Ideogram4EmbedScalar(emb_dim, input_range=(0.0, 1.0), dtype=dtype, device=device, operations=operations)
        self.adaln_proj = operations.Linear(emb_dim, adaln_dim, bias=True, dtype=dtype, device=device)

        self.embed_image_indicator = operations.Embedding(2, emb_dim, dtype=dtype, device=device)

        self.ref_latent_proj = None
        self.reference_latent_indicator = None
        if ref_in_channels is not None:  # Ideogram 4.6
            self.ref_latent_proj = operations.Linear(ref_in_channels, emb_dim, bias=True, dtype=dtype, device=device)
            self.reference_latent_indicator = operations.Embedding(2, emb_dim, dtype=dtype, device=device)

        self.layers = nn.ModuleList([
            Ideogram4TransformerBlock(emb_dim, intermediate_size, num_heads, norm_eps, adaln_dim,
                                      dtype=dtype, device=device, operations=operations)
            for _ in range(num_layers)
        ])

        self.final_layer = Ideogram4FinalLayer(emb_dim, in_channels, adaln_dim, dtype=dtype, device=device, operations=operations)

    def _backbone(self, llm_features, ref_tokens, img_tokens, t, position_ids, text_mask, grid, transformer_options={}):
        """Runs the packed ``[text, references, image]`` sequence, any of text/references may be None. Returns the image tokens."""
        B, L_img, _ = img_tokens.shape
        device = img_tokens.device

        t_cond = self.t_embedding(t, dtype=img_tokens.dtype)
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))

        parts = []
        L_text = 0
        if llm_features is not None:
            L_text = llm_features.shape[1]
            if text_mask is None:
                parts.append(self.llm_cond_proj(self.llm_cond_norm(llm_features)))
            else:
                text_mask = text_mask.to(llm_features.dtype).unsqueeze(-1)
                parts.append(self.llm_cond_proj(self.llm_cond_norm(llm_features * text_mask)) * text_mask)
        if ref_tokens is not None:
            parts.append(self.ref_latent_proj(ref_tokens))
        parts.append(self.input_proj(img_tokens))
        h = torch.cat(parts, dim=1)
        del parts
        L_cond = h.shape[1] - L_img

        is_image = torch.zeros(h.shape[1], dtype=torch.long, device=device)
        is_image[L_cond:] = 1
        h = h + self.embed_image_indicator(is_image, out_dtype=h.dtype)
        if self.reference_latent_indicator is not None:  # 4.6 adds it to every token, index 0 off the references
            is_ref = torch.zeros(h.shape[1], dtype=torch.long, device=device)
            is_ref[L_text:L_cond] = 1
            h = h + self.reference_latent_indicator(is_ref, out_dtype=h.dtype)

        # Qwen3-VL interleaved MRoPE; position_ids (L, 3) -> (3, L) (same across batch).
        freqs_cis = precompute_freqs_cis(
            self.head_dim, position_ids.transpose(0, 1), self.rope_theta,
            rope_dims=self.mrope_section, interleaved_mrope=True, device=device,
        )
        freqs_cis = _split_half_rope_matrix(freqs_cis)
        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            # references (a coarser grid) stay put, and with them so does the text, which keeps edits aligned
            texts = [(0, L_text)] if ref_tokens is None else []
            transformer_options["torus"] = [torus_layout(h.shape[1], [(L_cond, 1)], texts, (1,) + grid, tiling, freqs_cis[0, L_cond:, 0], split_half=True)]

        # Block-diagonal mask from segment ids: padded text tokens form their own segment.
        attn_mask = None
        if text_mask is not None:
            segment_ids = torch.ones(B, h.shape[1], dtype=torch.long, device=device)
            segment_ids[:, :L_text][text_mask[..., 0] == 0] = SEQUENCE_PADDING_INDICATOR
            attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
            attn_mask = torch.zeros_like(attn_mask, dtype=h.dtype).masked_fill_(~attn_mask, -torch.finfo(h.dtype).max)

        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), device, transformer_options)
        for i, layer in enumerate(self.layers):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, layer, h.dtype)
            transformer_options["block_index"] = i
            h = layer(h, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)

        return self.final_layer(h[:, L_cond:], adaln_input)


class Ideogram4Transformer2DModel(Ideogram4Transformer):
    """Ideogram 4 single-stream DiT.

    Runs a packed ``[text, references, image]`` sequence; references only with Ideogram 4.6 (``ref_in_channels``),
    an image-only sequence when ``context is None``.
    """

    def __init__(self, image_model=None, in_channels=128, num_layers=34, num_attention_heads=18, attention_head_dim=256, intermediate_size=12288,
                 adaln_dim=512, llm_features_dim=53248, rope_theta=5000000, mrope_section=(24, 20, 20), norm_eps=1e-5, ref_in_channels=None,
                 dtype=None, device=None, operations=None, **kwargs):
        emb_dim = num_attention_heads * attention_head_dim
        super().__init__(
            emb_dim=emb_dim, num_layers=num_layers, num_heads=num_attention_heads,
            intermediate_size=intermediate_size, adaln_dim=adaln_dim, in_channels=in_channels,
            llm_features_dim=llm_features_dim, rope_theta=rope_theta, mrope_section=mrope_section,
            norm_eps=norm_eps, ref_in_channels=ref_in_channels, dtype=dtype, device=device, operations=operations)
        self.dtype = dtype
        self.in_channels = in_channels
        self.out_channels = in_channels
        # 128-dim token = patch (2x2) * ae_channels (32).
        self.patch_size = 2
        self.ae_channels = in_channels // (self.patch_size * self.patch_size)

    def _img_to_tokens(self, x):
        B, C, gh, gw = x.shape
        x = x.view(B, self.ae_channels, self.patch_size, self.patch_size, gh, gw)
        x = x.permute(0, 4, 5, 2, 3, 1)  # (B, gh, gw, pi, pj, c)
        return x.reshape(B, gh * gw, C)

    def _tokens_to_img(self, tokens, gh, gw):
        B = tokens.shape[0]
        C = tokens.shape[-1]
        x = tokens.reshape(B, gh, gw, self.patch_size, self.patch_size, self.ae_channels)
        x = x.permute(0, 5, 3, 4, 1, 2)  # (B, c, pi, pj, gh, gw)
        return x.reshape(B, C, gh, gw)

    def _ref_to_tokens(self, ref):
        # A reference token is a 4x4 patch of the /8 VAE latent (2x2 cells of the packed latent), laid out (patch row, patch col, c).
        ref = comfy.ldm.common_dit.pad_to_patch_size(ref, (2, 2))
        B, C, h, w = ref.shape
        ref = ref.view(B, self.ae_channels, self.patch_size, self.patch_size, h // 2, 2, w // 2, 2)
        ref = ref.permute(0, 4, 6, 5, 2, 7, 3, 1)  # (B, gh, gw, row cell, pi, col cell, pj, c)
        return ref.reshape(B, (h // 2) * (w // 2), C * 4), h // 2, w // 2

    def _grid_position_ids(self, gh, gw, offset, device):
        h_idx = torch.arange(gh, device=device).view(-1, 1).expand(gh, gw).reshape(-1)
        w_idx = torch.arange(gw, device=device).view(1, -1).expand(gh, gw).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        return torch.stack([t_idx, h_idx, w_idx], dim=1) + offset  # (gh * gw, 3)

    def forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options),
        ).execute(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    def _forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={}, ref_latents=None, **kwargs):
        gh, gw = x.shape[-2:]
        device = x.device
        timesteps = 1.0 - timesteps
        if not ref_latents or self.ref_latent_proj is None:  # only Ideogram 4.6 reads references
            ref_latents = None

        positions = []
        L_text = 0
        if context is not None:  # no context: image-only unconditional pass
            if ref_latents is not None:
                # the encoder is causal, so dropping the trailing tokens equals encoding the prompt without them
                context = context[:, :-ASSISTANT_PROMPT_TOKENS]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, :-ASSISTANT_PROMPT_TOKENS]
            L_text = context.shape[1]
            positions.append(torch.arange(L_text, device=device).view(-1, 1).expand(L_text, 3))

        ref_tokens = None
        if ref_latents is not None:
            # Qwen-VL style: each reference grid starts one position past the previous one's extent, the first right after the text.
            ref_tokens = []
            start = L_text
            for ref in ref_latents:
                tokens, rh, rw = self._ref_to_tokens(ref)
                ref_tokens.append(tokens)
                positions.append(self._grid_position_ids(rh, rw, start, device))
                start += max(rh, rw) + 1
            ref_tokens = torch.cat(ref_tokens, dim=1)

        positions.append(self._grid_position_ids(gh, gw, IMAGE_POSITION_OFFSET, device))
        out = self._backbone(context, ref_tokens, self._img_to_tokens(x), timesteps, torch.cat(positions), attention_mask, (gh, gw),
                             transformer_options=transformer_options)
        return -self._tokens_to_img(out, gh, gw)
