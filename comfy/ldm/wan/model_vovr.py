# Wan2.1 DiT backbone for VOVR-Fast (Vision-Only Video Restoration)
# Reference: https://github.com/PolyU-VCLab/VOVR (MIT model card: VCLab-PolyU/VOVR)
from dataclasses import dataclass
import math
import torch
import torch.nn as nn

from comfy.ldm.flux.math import apply_rope1
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.wan.model import (
    WanAttentionBlock,
    WanModel,
    WanSelfAttention,
    modulate,
    repeat_e,
    sinusoidal_embedding_1d,
)
import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
import comfy.utils


VOVR_CHUNK_ATTN_SIZES = (2, 2, 2)


def vovr_nlatent(num_frames: int) -> int:
    return 1 + (num_frames + 2) // 4


def vovr_chunk_ranges(latent_frames: int, sizes: tuple[int, int, int] = VOVR_CHUNK_ATTN_SIZES) -> list[tuple[int, int, int]]:
    """Global (query_start, query_end, key_start) ranges in latent frames."""
    first, chunk, window = (int(s) for s in sizes)
    if min(first, chunk, window) <= 0 or latent_frames <= 0:
        raise ValueError(f"Invalid VOVR chunk parameters: latent_frames={latent_frames}, sizes={sizes}")
    history = max(0, (window - 1) * chunk)
    first_end = min(first, latent_frames)
    spans = [(0, first_end)]
    start = first_end
    while start < latent_frames:
        end = min(start + chunk, latent_frames)
        spans.append((start, end))
        start = end
    return [(s, e, max(0, s - history)) for s, e in spans]


def _tile_starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size - overlap))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def _cosine_feather(starts: list[int], idx: int, size: int, scale: int) -> torch.Tensor:
    w = torch.ones(size, dtype=torch.float32)
    for nb in (idx - 1, idx + 1):
        if not 0 <= nb < len(starts):
            continue
        n = size - abs(starts[idx] - starts[nb]) // scale
        if n > 0:
            ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0.0, math.pi, n + 2)[1:-1])
            if nb < idx:
                w[:n] = torch.minimum(w[:n], ramp)
            else:
                w[-n:] = torch.minimum(w[-n:], ramp.flip(0))
    return w


@dataclass
class VOVRGrid:
    """Spatial tiling and temporal chunk schedule shared across DINOv2, DiT, and decoders."""

    shape: tuple[int, int, int]
    tile: int
    overlap: int
    chunk_attn_sizes: tuple[int, int, int] = VOVR_CHUNK_ATTN_SIZES

    def __post_init__(self):
        if self.tile % 16 or self.overlap % 16 or not 0 <= self.overlap < self.tile:
            raise ValueError("VOVR tile and overlap must be multiples of 16 with 0 <= overlap < tile.")
        t, h, w = self.shape
        self.h = (h + 15) // 16 * 16
        self.w = (w + 15) // 16 * 16
        self.ys = _tile_starts(self.h, self.tile, self.overlap)
        self.xs = _tile_starts(self.w, self.tile, self.overlap)
        self.coords = [(i, j) for i in range(len(self.ys)) for j in range(len(self.xs))]
        self.chunks = vovr_chunk_ranges(vovr_nlatent(t), self.chunk_attn_sizes)

    def region(self, ij: tuple[int, int], scale: int = 1) -> tuple[slice, slice]:
        i, j = ij
        y = self.ys[i] // scale
        x = self.xs[j] // scale
        return (
            slice(y, y + min(self.h, self.tile) // scale),
            slice(x, x + min(self.w, self.tile) // scale),
        )

    def weight(self, ij: tuple[int, int], scale: int = 1) -> torch.Tensor:
        i, j = ij
        return (
            _cosine_feather(self.ys, i, min(self.h, self.tile) // scale, scale)[:, None]
            * _cosine_feather(self.xs, j, min(self.w, self.tile) // scale, scale)[None, :]
        )


class VOVRMLPProj(nn.Module):
    """Projects DINOv2 ViT-B/14 patch tokens (768) into the Wan DiT hidden dimension."""

    def __init__(self, in_dim: int, out_dim: int, operation_settings: dict = {}):
        super().__init__()
        ops = operation_settings.get("operations")
        device = operation_settings.get("device")
        dtype = operation_settings.get("dtype")
        self.proj = nn.Sequential(
            ops.LayerNorm(in_dim, device=device, dtype=dtype),
            ops.Linear(in_dim, in_dim, device=device, dtype=dtype),
            nn.GELU(),
            ops.Linear(in_dim, out_dim, device=device, dtype=dtype),
            ops.LayerNorm(out_dim, device=device, dtype=dtype),
        )

    def forward(self, image_embeds: torch.Tensor) -> torch.Tensor:
        return self.proj(image_embeds)


class VOVRSelfAttention(WanSelfAttention):
    """Window-causal chunk self-attention with per-layer RoPE'd KV cache."""

    def forward(self, x, freqs, chunk_attn=None, kv_cache=None, transformer_options={}):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = apply_rope1(self.norm_q(self.q(x)).view(b, s, n, d), freqs)
        k = apply_rope1(self.norm_k(self.k(x)).view(b, s, n, d), freqs)
        v = self.v(x).view(b, s, n, d)

        if chunk_attn is None:
            out = optimized_attention(
                AttentionTensorContainer(q.reshape(b, s, n * d)),
                AttentionTensorContainer(k.reshape(b, s, n * d)),
                AttentionTensorContainer(v.reshape(b, s, n * d)),
                heads=n,
                preferred_attention=self.comfy_attention,
                transformer_options=transformer_options,
            )
            return self.o(out)

        frame_offset = chunk_attn["frame_offset"]
        ft = chunk_attn["frame_tokens"]
        k_all, v_all = k, v
        if kv_cache is not None and "k" in kv_cache:
            k_all = torch.cat((kv_cache["k"], k), dim=1)
            v_all = torch.cat((kv_cache["v"], v), dim=1)
        kv_start = frame_offset - (k_all.size(1) - s) // ft

        outs = []
        for start, end, lo in chunk_attn["ranges"]:
            qc = q[:, (start - frame_offset) * ft:(end - frame_offset) * ft].reshape(b, -1, n * d)
            kc = k_all[:, (lo - kv_start) * ft:(end - kv_start) * ft].reshape(b, -1, n * d)
            vc = v_all[:, (lo - kv_start) * ft:(end - kv_start) * ft].reshape(b, -1, n * d)
            outs.append(
                optimized_attention(
                    AttentionTensorContainer(qc),
                    AttentionTensorContainer(kc),
                    AttentionTensorContainer(vc),
                    heads=n,
                    preferred_attention=self.comfy_attention,
                    transformer_options=transformer_options,
                )
            )
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

        if kv_cache is not None and chunk_attn["write_kv_cache"]:
            keep = chunk_attn["history_tokens"]
            if keep > 0:
                kv_cache["k"] = k_all[:, -keep:].detach()
                kv_cache["v"] = v_all[:, -keep:].detach()
            else:
                kv_cache.pop("k", None)
                kv_cache.pop("v", None)

        return self.o(out)


class VOVRAttentionBlock(WanAttentionBlock):
    """Wan attention block with chunked causal self-attention and chunk-aligned DINOv2 cross-attention."""

    def __init__(self, cross_attn_type, dim, ffn_dim, num_heads, window_size=(-1, -1),
                 qk_norm=True, cross_attn_norm=False, eps=1e-6, operation_settings={}):
        super().__init__(cross_attn_type, dim, ffn_dim, num_heads, window_size,
                         qk_norm, cross_attn_norm, eps, operation_settings=operation_settings)
        self.self_attn = VOVRSelfAttention(dim, num_heads, window_size, qk_norm, eps,
                                           operation_settings=operation_settings)

    def forward(self, x, e, freqs, context, chunk_attn=None, kv_cache=None, transformer_options={}):
        e = (comfy.model_management.cast_to(self.modulation, dtype=x.dtype, device=x.device).unsqueeze(0) + e).unbind(2)
        y = self.self_attn(
            modulate(x, self.norm1, e[0], e[1]),
            freqs,
            chunk_attn=chunk_attn,
            kv_cache=kv_cache,
            transformer_options=transformer_options,
        )
        x = torch.addcmul(x, y, repeat_e(e[2], x))
        del y

        norm_x = self.norm3(x)
        if chunk_attn is None or context.dim() == 3:
            x = x + self.cross_attn(norm_x, context, context_img_len=None, transformer_options=transformer_options)
        else:
            ft = chunk_attn["frame_tokens"]
            offset = chunk_attn["frame_offset"]
            ranges = chunk_attn["ranges"]
            if len(ranges) == 1:
                x = x + self.cross_attn(norm_x, context[:, 0], context_img_len=None, transformer_options=transformer_options)
            else:
                cross = []
                for i, (start, end, _) in enumerate(ranges):
                    lo, hi = (start - offset) * ft, (end - offset) * ft
                    cross.append(self.cross_attn(norm_x[:, lo:hi], context[:, i], context_img_len=None, transformer_options=transformer_options))
                x = x + torch.cat(cross, dim=1)

        y = self.ffn(modulate(x, self.norm2, e[3], e[4]))
        x = torch.addcmul(x, y, repeat_e(e[5], x))
        return x


class VOVRWanModel(WanModel):
    """Wan2.1-1.3B DiT adapted for one-step vision-only video restoration (VOVR-Fast)."""

    def __init__(self, model_type=None, dino_dim=768, chunk_attn_sizes=VOVR_CHUNK_ATTN_SIZES,
                 operations=None, device=None, dtype=None, **kwargs):
        super().__init__(
            model_type="t2v",
            wan_attn_block_class=VOVRAttentionBlock,
            operations=operations,
            device=device,
            dtype=dtype,
            **kwargs,
        )
        self.text_embedding = None
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}
        self.img_emb = VOVRMLPProj(dino_dim, self.dim, operation_settings=operation_settings)
        self.chunk_attn_sizes = tuple(int(s) for s in chunk_attn_sizes)

    def _run_chunk(self, inp, e, e0, context, frame_offset, kv_cache, transformer_options):
        hidden = self.patch_embedding(inp.float()).to(inp.dtype)
        grid_sizes = tuple(hidden.shape[2:])
        f, h, w = grid_sizes
        hidden = hidden.flatten(2).transpose(1, 2)
        freqs = self.rope_encode(inp.shape[2], inp.shape[3], inp.shape[4], t_start=frame_offset, device=hidden.device, dtype=hidden.dtype,
                                 transformer_options=transformer_options)

        _, chunk, window = self.chunk_attn_sizes
        history = max(0, (window - 1) * chunk)
        ranges = [r for r in vovr_chunk_ranges(frame_offset + f, self.chunk_attn_sizes) if r[1] > frame_offset]
        chunk_attn = {
            "ranges": ranges,
            "frame_offset": int(frame_offset),
            "frame_tokens": h * w,
            "history_tokens": history * h * w,
            "write_kv_cache": True,
        }

        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "double"
        transformer_options["grid_sizes"] = grid_sizes

        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), hidden.device, transformer_options)
        comfy.model_prefetch.malloc_graph_begin(hidden.device)
        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, hidden.device, block, hidden.dtype, malloc_scope="block")
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return {
                        "img": block(
                            args["img"], args["vec"], args["pe"], args["txt"],
                            chunk_attn=chunk_attn, kv_cache=kv_cache[i],
                            transformer_options=args["transformer_options"],
                        )
                    }
                hidden = blocks_replace[("double_block", i)](
                    {"img": hidden, "txt": context, "vec": e0, "pe": freqs, "transformer_options": transformer_options},
                    {"original_block": block_wrap},
                )["img"]
            else:
                hidden = block(
                    hidden, e0, freqs, context,
                    chunk_attn=chunk_attn, kv_cache=kv_cache[i],
                    transformer_options=transformer_options,
                )
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, hidden.device, None, malloc_scope="block")
        comfy.model_prefetch.malloc_graph_end()
        return self.unpatchify(self.head(hidden, e), grid_sizes)

    def forward_orig(self, x, t, context, freqs=None, vovr_lq_latent=None, vovr_dino=None,
                     vovr_grid=None, transformer_options={}, **kwargs):
        if vovr_lq_latent is None or vovr_dino is None:
            raise ValueError("VOVR requires conditioning from the VOVR Conditioning node.")

        b, _, f, h, w = x.shape
        device, dtype = x.device, x.dtype

        # Time embeddings are uniform across tokens for scalar flow time t.
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).to(dtype=dtype))
        e = e.reshape(b, 1, e.shape[-1])
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))

        if vovr_grid is not None:
            shape_thw, tile_size, tile_overlap = vovr_grid
            grid = VOVRGrid(shape_thw, tile_size, tile_overlap, self.chunk_attn_sizes)
        else:
            grid = VOVRGrid((max(1, f * 4 - 3), h * 8, w * 8), max(h * 8, w * 8), 0, self.chunk_attn_sizes)

        num_tiles = len(grid.coords)
        num_chunks = len(grid.chunks)
        dino = vovr_dino.reshape(b, num_tiles, num_chunks, vovr_dino.shape[-2], vovr_dino.shape[-1])

        lq = vovr_lq_latent.to(device=device, dtype=dtype)
        total = torch.zeros((b, self.out_dim, f, h, w), device=device, dtype=torch.float32)
        weights = torch.zeros((h, w), device=device, dtype=torch.float32)

        total_steps = num_tiles * num_chunks
        pbar = comfy.utils.ProgressBar(total_steps) if total_steps > 1 else None
        for tile_idx, ij in enumerate(grid.coords):
            ys, xs = grid.region(ij, 8)
            weight = grid.weight(ij, 8).to(device=device, dtype=torch.float32)
            weights[ys, xs] += weight
            kv_cache = [{} for _ in self.blocks]
            for chunk_idx, (a, end, _) in enumerate(grid.chunks):
                comfy.model_management.throw_exception_if_processing_interrupted()
                inp = torch.cat((lq[:, :, a:end, ys, xs], x[:, :, a:end, ys, xs]), dim=1)
                ctx = self.img_emb(dino[:, tile_idx, chunk_idx:chunk_idx + 1].to(device=device, dtype=dtype))
                u = self._run_chunk(inp, e, e0, ctx, a, kv_cache, transformer_options)
                total[:, :, a:end, ys, xs] += u.float() * weight
                if pbar is not None:
                    pbar.update(1)

        return total.div_(weights).to(dtype=dtype)

    def _forward(self, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={},
                 vovr_lq_latent=None, vovr_dino=None, vovr_grid=None, **kwargs):
        t, h, w = x.shape[2:]
        x = comfy.ldm.common_dit.pad_to_patch_size(x, self.patch_size, padding_mode="replicate")
        if vovr_lq_latent is not None:
            vovr_lq_latent = comfy.ldm.common_dit.pad_to_patch_size(vovr_lq_latent, self.patch_size, padding_mode="replicate")
        out = self.forward_orig(
            x, timestep, context,
            vovr_lq_latent=vovr_lq_latent,
            vovr_dino=vovr_dino,
            vovr_grid=vovr_grid,
            transformer_options=transformer_options,
            **kwargs,
        )
        return out[:, :, :t, :h, :w]
