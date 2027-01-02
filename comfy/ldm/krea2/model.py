"""Krea 2 (K2) — single-stream MMDiT.

Text tokens produced by a Qwen3-VL-4B 12-layer ``txtfusion`` adapter and patchified image tokens are
concatenated into one sequence and run through ``layers`` shared transformer blocks with
AdaLN-single modulation, GQA + per-head QK-norm + sigmoid-gated attention, SwiGLU MLP, and 3-axis RoPE.
"""

import functools
import logging
import os
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
import comfy.ldm.common_dit
import comfy.utils
from comfy.ldm.flux.layers import EmbedND, timestep_embedding
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_masked
from comfy.ldm.modules.torus import torus_layout


class RMSNorm(nn.Module):
    """RMSNorm with the reference ``(1 + scale)`` weight convention (scale stored zero-centered)."""

    def __init__(self, features: int, eps: float = 1e-5, device=None, dtype=None, operations=None):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.empty(features, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        weight = comfy.model_management.cast_to(self.scale, dtype=torch.float32, device=x.device) + 1.0
        return F.rms_norm(x.float(), (x.shape[-1],), weight=weight, eps=self.eps).to(dtype)


class QKNorm(nn.Module):
    def __init__(self, dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.qnorm = RMSNorm(dim, device=device, dtype=dtype, operations=operations)
        self.knorm = RMSNorm(dim, device=device, dtype=dtype, operations=operations)

    def forward(self, q, k):
        return self.qnorm(q), self.knorm(k)


_SHARE_INT8 = os.getenv("COMFY_KREA2_SHARED_INT8") == "1"
_GATED_INT8 = os.getenv("COMFY_KREA2_GATED_INT8", "").lower()


_NVTX = os.getenv("COMFY_KREA2_NVTX") == "1"


def _range(x, name):
    if _NVTX and x.is_cuda and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing():
        return torch.cuda.nvtx.range("Krea2/" + name)
    return nullcontext()


@functools.lru_cache(maxsize=16)
def _report_group(width, count, active):
    logging.info("Krea 2 shared INT8 requested for width=%d, %d projections, route=%s",
                 width, count, "shared" if active else "standard")


def _project_group(x, *linears):
    if torch.compiler.is_compiling() or not x.is_cuda or torch.cuda.is_current_stream_capturing():
        return NotImplemented
    if not isinstance(linears[0], comfy.ops.MixedPrecisionOp):
        return NotImplemented
    project = getattr(type(linears[0]), "shared_int8_input", None)
    outputs = project(x, linears) if project is not None else NotImplemented
    _report_group(x.shape[-1], len(linears), outputs is not NotImplemented)
    return outputs


@functools.lru_cache(maxsize=32)
def _report_gate(transform, width, reason):
    logging.info("Krea 2 gated INT8 requested: transform=%s width=%d route=%s",
                 transform, width, reason)


def _prepare_gate(x, other, linear, transform):
    if _GATED_INT8 not in ("1", transform):
        return nullcontext(("disabled", NotImplemented))
    if torch.compiler.is_compiling() or not x.is_cuda:
        return nullcontext(("device_or_compile", NotImplemented))
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return nullcontext(("stream_capture", NotImplemented))
    if not isinstance(linear, comfy.ops.MixedPrecisionOp) or not hasattr(linear, "gated_int8_input"):
        return nullcontext(("module_type", NotImplemented))
    return linear.gated_int8_input(x, other, transform)


def _gate_result(transform, width, reason):
    if reason != "disabled" and not torch.compiler.is_compiling():
        _report_gate(transform, width, reason)


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128,
                 device=None, dtype=None, operations=None):
        super().__init__()
        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.gate = operations.Linear(features, mlpdim, bias=bias, device=device, dtype=dtype)
        self.up = operations.Linear(features, mlpdim, bias=bias, device=device, dtype=dtype)
        self.down = operations.Linear(mlpdim, features, bias=bias, device=device, dtype=dtype)

    def forward(self, x):
        with _range(x, "mlp_gate_up"):
            pair = _project_group(x, self.gate, self.up) if _SHARE_INT8 else NotImplemented
            if pair is NotImplemented:
                active = F.silu(self.gate(x)).mul_(self.up(x))
            else:
                with _prepare_gate(*pair, self.down, "swiglu") as (reason, project):
                    if project is not NotImplemented:
                        del pair
                        with _range(x, "mlp_down"):
                            out = project()
                        _gate_result("swiglu", self.down.in_features, "fused")
                        return out
                _gate_result("swiglu", pair[0].shape[-1], reason)
                # The shared projections produce fresh, private allocations.
                active = F.silu(pair[0], inplace=True).mul_(pair[1])
                del pair
        with _range(x, "mlp_down"):
            return self.down(active)



class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: Optional[int] = None, bias: bool = False,
                 device=None, dtype=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads
        self.wq = operations.Linear(dim, self.headdim * self.heads, bias=bias, device=device, dtype=dtype)
        self.wk = operations.Linear(dim, self.headdim * self.kvheads, bias=bias, device=device, dtype=dtype)
        self.wv = operations.Linear(dim, self.headdim * self.kvheads, bias=bias, device=device, dtype=dtype)
        self.gate = operations.Linear(dim, dim, bias=bias, device=device, dtype=dtype)
        self.qknorm = QKNorm(self.headdim, device=device, dtype=dtype, operations=operations)
        self.wo = operations.Linear(dim, dim, bias=bias, device=device, dtype=dtype)

    def forward(self, x, freqs=None, mask=None, transformer_options={}):
        transformer_patches = transformer_options.get("patches", {})
        extra_options = transformer_options.copy()
        with _range(x, "qkv_gate"):
            group = _project_group(x, self.wq, self.wk, self.wv, self.gate) if _SHARE_INT8 else NotImplemented
            if group is NotImplemented:
                q, k, v, gate = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
            else:
                q, k, v, gate = group
                del group
        q = rearrange(q, "B L (H D) -> B H L D", H=self.heads)
        k = rearrange(k, "B L (H D) -> B H L D", H=self.kvheads)
        v = rearrange(v, "B L (H D) -> B H L D", H=self.kvheads)
        with _range(x, "qk_norm"):
            q, k = self.qknorm(q, k)

        if "block_index" in transformer_options and "attn1_patch" in transformer_patches:
            for p in transformer_patches["attn1_patch"]:
                out = p(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra_options)
                q, k, v = out.get("q", q), out.get("k", k), out.get("v", v)
                freqs, mask = out.get("pe", freqs), out.get("attn_mask", mask)

        with _range(x, "rope_and_gqa"):
            if freqs is not None:
                q, k = apply_rope(q, k, freqs)
            if self.kvheads != self.heads:
                rep = self.heads // self.kvheads
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        out = optimized_attention_masked(q, k, v, self.heads, mask=mask, skip_reshape=True,
                                         preferred_attention=self.comfy_attention, transformer_options=transformer_options)

        if "block_index" in transformer_options and "attn1_output_patch" in transformer_patches:
            for p in transformer_patches["attn1_output_patch"]:
                out = p(out, extra_options)

        with _range(x, "attention_out"):
            with _prepare_gate(out, gate, self.wo, "sigmoid_gate") as (reason, project):
                if project is not NotImplemented:
                    del out, gate
                    projected = project()
                    _gate_result("sigmoid_gate", x.shape[-1], "fused")
                    return projected
            _gate_result("sigmoid_gate", x.shape[-1], reason)
            return self.wo(out * F.sigmoid(gate))


class SimpleModulation(nn.Module):
    def __init__(self, dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.lin = nn.Parameter(torch.empty(2, dim, device=device, dtype=dtype))

    def forward(self, vec):
        out = vec + comfy.model_management.cast_to(self.lin, dtype=vec.dtype, device=vec.device).unsqueeze(0)
        scale, shift = out.chunk(2, dim=1)
        return scale, shift


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.lin = nn.Parameter(torch.empty(6 * dim, device=device, dtype=dtype))

    def forward(self, vec):
        out = vec + comfy.model_management.cast_to(self.lin, dtype=vec.dtype, device=vec.device)
        return out.chunk(6, dim=-1)


class TextFusionBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None, device=None, dtype=None, operations=None):
        super().__init__()
        self.prenorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.postnorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias, device=device, dtype=dtype, operations=operations)
        self.mlp = SwiGLU(features, multiplier, bias, device=device, dtype=dtype, operations=operations)

    def forward(self, x, mask=None, transformer_options={}):
        x = x + self.attn(self.prenorm(x), mask=mask, transformer_options=transformer_options)
        x = x + self.mlp(self.postnorm(x))
        return x


class TextFusionTransformer(nn.Module):
    def __init__(self, num_txt_layers, txt_dim, heads, multiplier, bias=False, kvheads=None, device=None, dtype=None, operations=None):
        super().__init__()
        self.layerwise_blocks = nn.ModuleList([
            TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads, device=device, dtype=dtype, operations=operations)
            for _ in range(2)
        ])
        self.projector = operations.Linear(num_txt_layers, 1, bias=False, device=device, dtype=dtype)
        self.refiner_blocks = nn.ModuleList([
            TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads, device=device, dtype=dtype, operations=operations)
            for _ in range(2)
        ])

    def forward(self, x, mask=None, transformer_options={}):
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x.contiguous(), mask=None, transformer_options=transformer_options)
        x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
        x = self.projector(x).squeeze(-1)
        for block in self.refiner_blocks:
            x = block(x, mask=mask, transformer_options=transformer_options)
        return x


class SingleStreamBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None, device=None, dtype=None, operations=None):
        super().__init__()
        self.mod = DoubleSharedModulation(features, device=device, dtype=dtype, operations=operations)
        self.prenorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.postnorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias, device=device, dtype=dtype, operations=operations)
        self.mlp = SwiGLU(features, multiplier, bias, device=device, dtype=dtype, operations=operations)

    def forward(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        if timestep_zero_index is not None:
            bs = x.shape[0]
            ref_prescale = prescale[bs:]
            ref_preshift = preshift[bs:]
            ref_pregate = pregate[bs:]
            ref_postscale = postscale[bs:]
            ref_postshift = postshift[bs:]
            ref_postgate = postgate[bs:]
            prescale = prescale[:bs]
            preshift = preshift[:bs]
            pregate = pregate[:bs]
            postscale = postscale[:bs]
            postshift = postshift[:bs]
            postgate = postgate[:bs]

            pre = self.prenorm(x)
            pre[:, :timestep_zero_index].mul_(1 + prescale).add_(preshift)
            pre[:, timestep_zero_index:].mul_(1 + ref_prescale).add_(ref_preshift)
            attn = self.attn(pre, freqs, mask, transformer_options=transformer_options)
            del pre
            attn[:, :timestep_zero_index].mul_(pregate)
            attn[:, timestep_zero_index:].mul_(ref_pregate)
            x = x + attn
            del attn

            post = self.postnorm(x)
            post[:, :timestep_zero_index].mul_(1 + postscale).add_(postshift)
            post[:, timestep_zero_index:].mul_(1 + ref_postscale).add_(ref_postshift)
            mlp = self.mlp(post)
            del post
            mlp[:, :timestep_zero_index].mul_(postgate)
            mlp[:, timestep_zero_index:].mul_(ref_postgate)
            x = x + mlp
            del mlp
            return x

        x = x + pregate * self.attn((1 + prescale) * self.prenorm(x) + preshift, freqs, mask, transformer_options=transformer_options)
        x = x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)
        return x


class LastLayer(nn.Module):
    def __init__(self, features, patch, channels, device=None, dtype=None, operations=None):
        super().__init__()
        self.norm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.linear = operations.Linear(features, patch * patch * channels, bias=True, device=device, dtype=dtype)
        self.modulation = SimpleModulation(features, device=device, dtype=dtype, operations=operations)

    def forward(self, x, tvec):
        scale, shift = self.modulation(tvec)
        x = (1 + scale) * self.norm(x) + shift
        return self.linear(x)


class SingleStreamDiT(nn.Module):
    def __init__(self, features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, multiplier=4,
                 layers=28, patch=2, channels=16, bias=False, theta=1e3, txtlayers=12,
                 txtheads=20, txtkvheads=20, default_ref_method=None, image_model=None,
                 device=None, dtype=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.diffusion_graphs = comfy.model_prefetch.diffusion_graphs_enabled()
        self.patch = patch
        self.channels = channels
        self.tdim = tdim
        self.heads = heads
        self.txtdim = txtdim
        self.txtlayers = txtlayers
        self.default_ref_method = default_ref_method

        headdim = features // heads
        axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
        assert sum(axes) == headdim, f"axes {axes} sum != headdim {headdim}"
        self.pe_embedder = EmbedND(dim=headdim, theta=int(theta), axes_dim=axes)

        self.first = operations.Linear(channels * patch ** 2, features, bias=True, device=device, dtype=dtype)
        self.blocks = nn.ModuleList([
            SingleStreamBlock(features, heads, multiplier, bias, kvheads, device=device, dtype=dtype, operations=operations)
            for _ in range(layers)
        ])
        self.tmlp = nn.Sequential(
            operations.Linear(tdim, features, device=device, dtype=dtype),
            nn.GELU(approximate="tanh"),
            operations.Linear(features, features, device=device, dtype=dtype),
        )
        self.txtfusion = TextFusionTransformer(txtlayers, txtdim, txtheads, multiplier, bias, txtkvheads,
                                               device=device, dtype=dtype, operations=operations)
        self.txtmlp = nn.Sequential(
            RMSNorm(txtdim, device=device, dtype=dtype, operations=operations),
            operations.Linear(txtdim, features, device=device, dtype=dtype),
            nn.GELU(approximate="tanh"),
            operations.Linear(features, features, device=device, dtype=dtype),
        )
        self.last = LastLayer(features, patch, channels, device=device, dtype=dtype, operations=operations)
        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"),
            operations.Linear(features, features * 6, device=device, dtype=dtype),
        )

    def forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        # Attention patches can retain KV tensors across steps and training saves activations for backward.
        compile_allocations = not comfy.model_management.in_training and not transformer_options.get("patches")
        with comfy.model_prefetch.malloc_graph_scope(x.device) if compile_allocations else nullcontext():
            return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                self._forward,
                self,
                comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options),
            ).execute(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

    def process_img(self, x, index=0):
        patch = self.patch
        x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch, patch))
        h, w = x.shape[-2] // patch, x.shape[-1] // patch
        img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)

        img_ids = torch.zeros(h, w, 3, device=x.device, dtype=torch.float32)
        img_ids[..., 0] = index
        img_ids[..., 1] = torch.arange(h, device=x.device, dtype=torch.float32)[:, None]
        img_ids[..., 2] = torch.arange(w, device=x.device, dtype=torch.float32)[None, :]
        return img, img_ids.reshape(1, h * w, 3).repeat(x.shape[0], 1, 1), h, w

    def _forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        with _range(x, "native_forward"):
            return self._forward_native(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

    def _forward_native(self, x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs):
        transformer_options = transformer_options.copy()
        temporal = x.ndim == 5
        if temporal:
            b5, c5, t5, h5, w5 = x.shape
            x = x.reshape(b5 * t5, c5, h5, w5)
        bs, _, h_orig, w_orig = x.shape
        patch = self.patch

        # context arrives as (B, seq, txtlayers*txtdim); reshape to (B, txtlayers, seq, txtdim).
        context = self._unpack_context(context)

        img, imgpos, h_, w_ = self.process_img(x)
        img_tokens = img.shape[1]
        grids = [0]  # target and same-size references, which wrap together
        timestep_zero_index = None
        ref_method = kwargs.get("ref_latents_method", self.default_ref_method)
        if ref_method is not None and ref_latents is not None and len(ref_latents) > 0:
            ref_tokens = []
            ref_pos = []
            ref_num_tokens = []
            for index, ref in enumerate(ref_latents, 1):
                if ref.ndim == 5:
                    rb, rc, rt, rh5, rw5 = ref.shape
                    ref = ref.reshape(rb * rt, rc, rh5, rw5)
                ref = comfy.utils.repeat_to_batch_size(ref, bs)
                kontext, kontext_ids, ref_h, ref_w = self.process_img(ref, index=index)
                if (ref_h, ref_w) == (h_, w_):
                    grids.append(img_tokens + sum(ref_num_tokens))
                ref_tokens.append(kontext)
                ref_pos.append(kontext_ids)
                ref_num_tokens.append(kontext.shape[1])
            img = torch.cat([img] + ref_tokens, dim=1)
            imgpos = torch.cat([imgpos] + ref_pos, dim=1)
            del ref_tokens, ref_pos
            if ref_method == "index_timestep_zero":
                timestep_zero_index = img_tokens
            transformer_options["reference_image_num_tokens"] = ref_num_tokens

        img = self.first(img)

        t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
        tvec = self.tproj(t)
        if timestep_zero_index is not None:
            t0 = self.tmlp(timestep_embedding(torch.zeros_like(timesteps), self.tdim).unsqueeze(1).to(img.dtype))
            tvec = torch.cat((tvec, self.tproj(t0)), dim=0)

        context = self.txtfusion(context, mask=None, transformer_options=transformer_options)
        context = self.txtmlp(context)

        txtlen = context.shape[1]
        device = context.device
        txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)

        patches = transformer_options.get("patches", {})
        if "post_input" in patches:
            for p in patches["post_input"]:
                out = p({"img": img, "txt": context, "img_ids": imgpos, "txt_ids": txtpos, "transformer_options": transformer_options})
                img, context = out["img"], out["txt"]
                imgpos, txtpos = out["img_ids"], out["txt_ids"]

        combined = torch.cat((context, img), dim=1)
        del context, img
        if timestep_zero_index is not None:
            timestep_zero_index += txtlen

        # Position ids: text at 0, image at (0, h_idx, w_idx).
        pos = torch.cat((txtpos, imgpos), dim=1)
        del txtpos, imgpos

        freqs = self.pe_embedder(pos)
        del pos

        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            # one key per position: a KV cache drops the reference tokens but keeps their keys
            transformer_options["torus"] = [torus_layout(freqs.shape[2], [(txtlen + g, 1) for g in grids], [(0, txtlen)], (1, h_, w_), tiling, freqs[0, 0, txtlen:txtlen + h_ * w_])]

        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "single"
        transformer_options["img_slice"] = [txtlen, combined.shape[1]]
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), x.device, transformer_options)
        enable_graph = self.diffusion_graphs and not patches and "optimized_attention_override" not in transformer_options
        for i, block in enumerate(self.blocks):
            transformer_options["block_index"] = i
            def core():
                nonlocal combined
                output = block(combined, tvec, freqs, None, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
                if comfy.model_management.in_training:
                    combined = output
                else:
                    combined.copy_(output)

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, x.device, block, combined.dtype, core=core, enable_graph=enable_graph,
                malloc_scope="block",
            )

        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")

        with comfy.model_prefetch.pause_malloc_graph():
            final = self.last(combined, t)
            out = final[:, txtlen:txtlen + img_tokens, :]
            out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                            h=h_, w=w_, ph=patch, pw=patch, c=self.channels)
            out = out[:, :, :h_orig, :w_orig]
            if temporal:
                out = out.reshape(b5, t5, self.channels, h_orig, w_orig).movedim(1, 2)
        return out

    def _unpack_context(self, context):
        # context: (B, seq, txtlayers*txtdim) -> (B, seq, txtlayers, txtdim).
        b, seq, fused = context.shape
        if fused != self.txtlayers * self.txtdim:
            raise ValueError(
                f"Krea2 expects conditioning with {self.txtlayers}x{self.txtdim}={self.txtlayers * self.txtdim} "
                f"features (a {self.txtlayers}-layer Qwen3-VL stack) but got {fused}. "
                f"Load the text encoder with CLIPLoader type 'krea2'."
            )
        return context.reshape(b, seq, self.txtlayers, self.txtdim)
