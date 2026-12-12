"""MoBack / MoBack-Turbo (arXiv:2612.03507) Wan 2.2 In-Context DiT for ComfyUI.

End-to-end video background replacement and foreground relighting built on
Wan 2.2 T2V A14B with segment-aware 4x4x4 Video Sparse Attention (VSA),
in-context [reference, target, source] token concatenation, frame-aligned 3D RoPE,
and three lightweight segment/reference/subframe embeddings.
"""

from dataclasses import dataclass
import logging
import math

import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
from comfy.ldm.flux.math import apply_rope1
from comfy.ldm.modules.attention import (
    AttentionTensorContainer,
    attention_pytorch,
    optimized_attention,
    optimized_attention_masked,
)

from .model import (
    WanAttentionBlock,
    WanModel,
    WanSelfAttention,
    modulate,
    repeat_e,
    sinusoidal_embedding_1d,
)


def pixel_frame_to_vae_anchor(frame_index: int) -> tuple[int, int]:
    """Map a zero-based pixel frame index to (vae_latent_frame_index, subframe_slot_id)."""
    index = int(frame_index)
    if index < 0:
        raise ValueError(f"Frame index must be non-negative, got {index}")
    if index == 0:
        return 0, 0
    return (index - 1) // 4 + 1, (index - 1) % 4 + 1


@dataclass(frozen=True)
class VSALayout:
    source: torch.Tensor
    restore: torch.Tensor
    block_sizes: torch.Tensor
    segment_shapes: tuple
    has_partial: bool


def build_vsa_layout(segment_shapes: tuple, device: torch.device) -> VSALayout:
    """Pack each (T, H, W) segment independently into 4x4x4 tiles (64 tokens per block)."""
    order, positions, sizes = [], [], []
    offset = 0
    for time, height, width in segment_shapes:
        grid = torch.arange(time * height * width).reshape(time, height, width) + offset
        for t in range(0, time, 4):
            for h in range(0, height, 4):
                for w in range(0, width, 4):
                    block = grid[t : t + 4, h : h + 4, w : w + 4].flatten()
                    positions.append(torch.arange(block.numel()) + len(sizes) * 64)
                    order.append(block)
                    sizes.append(block.numel())
        offset += time * height * width

    order_t = torch.cat(order).to(device=device)
    positions_t = torch.cat(positions).to(device=device)
    source = torch.full((len(sizes) * 64,), -1, dtype=torch.int64, device=device)
    source[positions_t] = order_t
    restore = positions_t[torch.argsort(order_t)]
    block_sizes = torch.tensor(sizes, dtype=torch.int32, device=device)
    return VSALayout(
        source=source,
        restore=restore,
        block_sizes=block_sizes,
        segment_shapes=segment_shapes,
        has_partial=any(s < 64 for s in sizes),
    )


def _pack_and_mean(x: torch.Tensor, layout: VSALayout) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [B, L, H, D] into [B, H, P, D] 4x4x4 tiles and compute [B, H, M, D] tile means."""
    b, _, h, d = x.shape
    p = layout.source.numel()
    num_blocks = p // 64
    valid = layout.source >= 0
    idx = layout.source.clamp(min=0)
    gathered = x.index_select(1, idx)
    gathered = gathered.masked_fill(~valid.view(1, p, 1, 1), 0)
    packed = gathered.permute(0, 2, 1, 3).contiguous()
    sizes = layout.block_sizes.to(device=x.device, dtype=torch.float32).view(1, 1, num_blocks, 1)
    means = (packed.view(b, h, num_blocks, 64, d).float().sum(dim=3) / sizes).to(x.dtype)
    return packed, means


class _MaskedPreferredAttention:
    """Routes masked VSA chunks directly to SDPA when Flash Attention is active (avoiding per-chunk fallback warnings)."""

    function = staticmethod(attention_pytorch)


_MASKED_SDPA_PREFERRED = _MaskedPreferredAttention()


def _segmented_vsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    layout: VSALayout,
    sparsity: float,
    preferred_attention=None,
    transformer_options: dict = {},
) -> torch.Tensor:
    """Exact segment-aware 4x4x4 Video Sparse Attention via memory-bounded chunked attention."""
    b, l, h, d = q.shape
    pq, mq = _pack_and_mean(q, layout)
    pk, mk = _pack_and_mean(k, layout)
    pv, mv = _pack_and_mean(v, layout)

    num_blocks = layout.block_sizes.numel()
    topk = max(1, min(math.ceil((1.0 - sparsity) * num_blocks), num_blocks))
    bh = b * h
    scale = d**-0.5

    mq_bh = mq.reshape(bh, num_blocks, d)
    mk_t_bh = mk.reshape(bh, num_blocks, d).transpose(-2, -1)
    mv_bh = mv.reshape(bh, num_blocks, d)
    pq_blk = pq.reshape(bh, num_blocks, 64, d)
    pk_flat = pk.reshape(bh * num_blocks, 64, d)
    pv_flat = pv.reshape(bh * num_blocks, 64, d)
    del pq, pk, pv, mq, mk, mv

    if layout.has_partial:
        kv_valid = torch.arange(64, device=q.device)[None, :] < layout.block_sizes[:, None]
        kv_bias = torch.zeros((num_blocks, 64), device=q.device, dtype=q.dtype).masked_fill_(~kv_valid, float("-inf"))
        del kv_valid
        fine_preferred = (
            _MASKED_SDPA_PREFERRED
            if (
                comfy.model_management.flash_attention_enabled()
                and (preferred_attention is None or getattr(preferred_attention, "function", None) is None)
            )
            else preferred_attention
        )
    else:
        kv_bias = None
        fine_preferred = preferred_attention

    coarse_bh = torch.empty_like(mq_bh)
    fine_blk = torch.empty_like(pq_blk)
    kv_tokens = topk * 64
    # Bound both coarse score chunk [ch, cq, num_blocks] and gathered fine KV buffer [ch * cq, kv_tokens, d].
    max_fine_tokens = 524288
    max_coarse_elems = 8 * 1024 * 1024
    h_chunk = min(bh, max(1, max_fine_tokens // max(1, kv_tokens)), max(1, max_coarse_elems // max(1, num_blocks)))
    q_chunk = max(
        1,
        min(
            num_blocks,
            max_fine_tokens // max(1, h_chunk * kv_tokens),
            max_coarse_elems // max(1, h_chunk * num_blocks),
        ),
    )

    for hs in range(0, bh, h_chunk):
        he = min(hs + h_chunk, bh)
        ch = he - hs
        bh_base = (torch.arange(hs, he, device=q.device, dtype=torch.long) * num_blocks).view(ch, 1, 1)
        mk_t_h = mk_t_bh[hs:he]
        mv_h = mv_bh[hs:he]
        for qs in range(0, num_blocks, q_chunk):
            qe = min(qs + q_chunk, num_blocks)
            cq = qe - qs

            scores_c = torch.matmul(mq_bh[hs:he, qs:qe], mk_t_h)
            scores_c.mul_(scale)
            idx_c = torch.topk(scores_c, topk, dim=-1, largest=True, sorted=False).indices
            idx_c, _ = torch.sort(idx_c, dim=-1)
            coarse_bh[hs:he, qs:qe] = torch.matmul(scores_c.softmax(dim=-1), mv_h)
            del scores_c

            flat_idx = (idx_c + bh_base).reshape(-1)
            q_c = AttentionTensorContainer(pq_blk[hs:he, qs:qe].reshape(ch * cq, 1, 64, d))
            k_c = AttentionTensorContainer(pk_flat.index_select(0, flat_idx).view(ch * cq, 1, kv_tokens, d))
            v_c = AttentionTensorContainer(pv_flat.index_select(0, flat_idx).view(ch * cq, 1, kv_tokens, d))
            m_c = None if kv_bias is None else kv_bias[idx_c].reshape(ch * cq, 1, 1, kv_tokens)
            out_c = optimized_attention_masked(
                q_c,
                k_c,
                v_c,
                heads=1,
                mask=m_c,
                skip_reshape=True,
                skip_output_reshape=True,
                preferred_attention=fine_preferred,
                transformer_options=transformer_options,
            )
            fine_blk[hs:he, qs:qe] = out_c.view(ch, cq, 64, d)

    del pq_blk, pk_flat, pv_flat, mq_bh, mk_t_bh, mv_bh, kv_bias
    coarse = coarse_bh.view(b, h, num_blocks, d)
    fine = fine_blk.view(b, h, num_blocks * 64, d)
    del coarse_bh, fine_blk

    restore_idx = layout.restore
    tile_idx = torch.div(restore_idx, 64, rounding_mode="floor")
    f_unpacked = fine.index_select(2, restore_idx).permute(0, 2, 1, 3)
    c_unpacked = coarse.index_select(2, tile_idx).permute(0, 2, 1, 3)
    del fine, coarse
    merged = f_unpacked + (gate * c_unpacked).to(gate.dtype)
    return merged.reshape(b, l, h * d)


class MoBackSelfAttention(WanSelfAttention):
    def __init__(
        self,
        dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6,
        vsa_sparsity=0.9,
        operation_settings={},
    ):
        super().__init__(
            dim,
            num_heads,
            window_size=window_size,
            qk_norm=qk_norm,
            eps=eps,
            operation_settings=operation_settings,
        )
        self.vsa_sparsity = float(vsa_sparsity) if vsa_sparsity is not None else None
        self.gate_compress = operation_settings.get("operations").Linear(
            dim,
            dim,
            device=operation_settings.get("device"),
            dtype=operation_settings.get("dtype"),
        )

    def forward(self, x, freqs, vsa_layout=None, transformer_options={}):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        patches = transformer_options.get("patches", {})

        def qkv_fn_q(inp):
            q = self.norm_q(self.q(inp)).view(b, s, n, d)
            return apply_rope1(q, freqs)

        def qkv_fn_k(inp):
            k = self.norm_k(self.k(inp)).view(b, s, n, d)
            return apply_rope1(k, freqs)

        q = qkv_fn_q(x)
        k = qkv_fn_k(x)
        if patches.get("attn1_patch"):
            q_patch, k_patch = q, k

        if self.vsa_sparsity is not None and vsa_layout is not None:
            v = self.v(x).view(b, s, n, d)
            gate = self.gate_compress(x).view(b, s, n, d)
            out = _segmented_vsa(
                q,
                k,
                v,
                gate,
                vsa_layout,
                self.vsa_sparsity,
                preferred_attention=self.comfy_attention,
                transformer_options=transformer_options,
            )
        else:
            q = AttentionTensorContainer(q.view(b, s, n * d))
            k = AttentionTensorContainer(k.view(b, s, n * d))
            v = AttentionTensorContainer(self.v(x).view(b, s, n * d))
            out = optimized_attention(
                q,
                k,
                v,
                heads=self.num_heads,
                preferred_attention=self.comfy_attention,
                transformer_options=transformer_options,
            )

        if "attn1_patch" in patches:
            for p in patches["attn1_patch"]:
                out = p({"x": out, "q": q_patch, "k": k_patch, "transformer_options": transformer_options})

        return self.o(out)


class MoBackAttentionBlock(WanAttentionBlock):
    def __init__(
        self,
        cross_attn_type,
        dim,
        ffn_dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
        vsa_sparsity=0.9,
        operation_settings={},
    ):
        super().__init__(
            cross_attn_type,
            dim,
            ffn_dim,
            num_heads,
            window_size=window_size,
            qk_norm=qk_norm,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
            operation_settings=operation_settings,
        )
        self.self_attn = MoBackSelfAttention(
            dim,
            num_heads,
            window_size=window_size,
            qk_norm=qk_norm,
            eps=eps,
            vsa_sparsity=vsa_sparsity,
            operation_settings=operation_settings,
        )

    def forward(
        self,
        x,
        e,
        freqs,
        context,
        context_img_len=None,
        vsa_layout=None,
        prune_slice=None,
        transformer_options={},
    ):
        patches = transformer_options.get("patches", {})

        if e.ndim < 4:
            e = (comfy.model_management.cast_to(self.modulation, dtype=x.dtype, device=x.device) + e).chunk(6, dim=1)
        else:
            e = (comfy.model_management.cast_to(self.modulation, dtype=x.dtype, device=x.device).unsqueeze(0) + e).unbind(2)

        x = x.contiguous()
        y = self.self_attn(
            modulate(x, self.norm1, e[0], e[1]),
            freqs,
            vsa_layout=vsa_layout,
            transformer_options=transformer_options,
        )

        # Last-block pruning: discard reference/source tokens before cross-attention & FFN.
        if prune_slice is not None:
            first, end = prune_slice
            x = x[:, first:end].contiguous()
            y = y[:, first:end].contiguous()

        x = torch.addcmul(x, y, repeat_e(e[2], x))
        del y

        x = x + self.cross_attn(
            self.norm3(x),
            context,
            context_img_len=context_img_len,
            transformer_options=transformer_options,
        )

        if "attn2_patch" in patches:
            for p in patches["attn2_patch"]:
                x = p({"x": x, "transformer_options": transformer_options})

        y = self.ffn(modulate(x, self.norm2, e[3], e[4]))
        x = torch.addcmul(x, y, repeat_e(e[5], x))
        return x


def build_incontext_position_ids(
    anchor_latent_indices: torch.Tensor,
    reference_frames: int,
    target_frames: int,
    source_frames: int,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """Build frame-aligned 3D (t, h, w) coordinates for [reference, target, source] tokens."""
    spatial_h, spatial_w = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    spatial_h = spatial_h.reshape(-1)
    spatial_w = spatial_w.reshape(-1)

    total_frames = reference_frames + target_frames + source_frames
    all_positions = []
    for sample_anchors in anchor_latent_indices:
        parts = []
        if reference_frames > 0:
            parts.append(sample_anchors.to(device=device, dtype=torch.long))
        parts.append(torch.arange(target_frames, device=device, dtype=torch.long))
        if source_frames > 0:
            parts.append(torch.arange(source_frames, device=device, dtype=torch.long))
        temporal_ids = torch.cat(parts)
        token_t = temporal_ids.repeat_interleave(height * width)
        token_h = spatial_h.repeat(total_frames)
        token_w = spatial_w.repeat(total_frames)
        all_positions.append(torch.stack([token_t, token_h, token_w], dim=-1))
    return torch.stack(all_positions, dim=0)


class MoBackModel(WanModel):
    def __init__(
        self,
        model_type="moback",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=5120,
        ffn_dim=13824,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=40,
        num_layers=40,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        vsa_sparsity=0.9,
        image_model=None,
        device=None,
        dtype=None,
        operations=None,
        **kwargs,
    ):
        def _block_factory(
            cross_attn_type,
            b_dim,
            b_ffn_dim,
            b_num_heads,
            b_window_size,
            b_qk_norm,
            b_cross_attn_norm,
            b_eps,
            operation_settings={},
        ):
            return MoBackAttentionBlock(
                cross_attn_type,
                b_dim,
                b_ffn_dim,
                b_num_heads,
                b_window_size,
                b_qk_norm,
                b_cross_attn_norm,
                b_eps,
                vsa_sparsity=vsa_sparsity,
                operation_settings=operation_settings,
            )

        super().__init__(
            model_type="t2v",
            patch_size=patch_size,
            text_len=text_len,
            in_dim=in_dim,
            dim=dim,
            ffn_dim=ffn_dim,
            freq_dim=freq_dim,
            text_dim=text_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            window_size=window_size,
            qk_norm=qk_norm,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
            image_model=image_model,
            device=device,
            dtype=dtype,
            operations=operations,
            wan_attn_block_class=_block_factory,
        )
        self.vsa_sparsity = vsa_sparsity
        self.segment_role_embedding = operations.Embedding(3, dim, device=device, dtype=dtype)
        self.reference_kind_embedding = operations.Embedding(2, dim, device=device, dtype=dtype)
        self.anchor_subframe_embedding = operations.Embedding(5, dim, device=device, dtype=dtype)

    def _embed_role(self, role_id: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.tensor([role_id], device=device, dtype=torch.long)
        return self.segment_role_embedding(idx).to(dtype=dtype).view(1, 1, self.dim)

    def _forward(
        self,
        x,
        timestep,
        context,
        clip_fea=None,
        time_dim_concat=None,
        transformer_options={},
        source_latents=None,
        moback_reference_latents=None,
        reference_kind_ids=None,
        anchor_latent_indices=None,
        anchor_subframe_ids=None,
        **kwargs,
    ):
        bs, _, orig_t, orig_h, orig_w = x.shape
        x = comfy.ldm.common_dit.pad_to_patch_size(x, self.patch_size)
        device, dtype = x.device, x.dtype

        # Patch-embed target latents
        target_feat = self.patch_embedding(x.float()).to(dtype)
        _, _, target_frames, patch_h, patch_w = target_feat.shape
        grid_sizes = (target_frames, patch_h, patch_w)
        transformer_options["grid_sizes"] = grid_sizes
        target_tokens = target_feat.flatten(2).transpose(1, 2) + self._embed_role(1, device, dtype)
        del target_feat

        # Patch-embed optional source video latents
        source_frames = 0
        source_tokens = None
        if source_latents is not None:
            src = comfy.ldm.common_dit.pad_to_patch_size(source_latents.to(device=device), self.patch_size)
            src_feat = self.patch_embedding(src.float()).to(dtype)
            if src_feat.shape[-2:] != (patch_h, patch_w):
                raise ValueError(
                    f"MoBack source_latents patch grid {tuple(src_feat.shape[-2:])} does not match "
                    f"target patch grid {(patch_h, patch_w)}."
                )
            source_frames = src_feat.shape[2]
            source_tokens = src_feat.flatten(2).transpose(1, 2) + self._embed_role(2, device, dtype)
            del src_feat

        # Patch-embed optional reference image/keyframe latents
        ref_frames = 0
        ref_tokens = None
        if moback_reference_latents is not None and moback_reference_latents.shape[2] > 0:
            ref = comfy.ldm.common_dit.pad_to_patch_size(moback_reference_latents.to(device=device), self.patch_size)
            ref_feat = self.patch_embedding(ref.float()).to(dtype)
            if ref_feat.shape[-2:] != (patch_h, patch_w):
                raise ValueError(
                    f"MoBack reference_latents patch grid {tuple(ref_feat.shape[-2:])} does not match "
                    f"target patch grid {(patch_h, patch_w)}."
                )
            ref_frames = ref_feat.shape[2]
            tokens_per_frame = patch_h * patch_w
            ref_tokens = ref_feat.flatten(2).transpose(1, 2) + self._embed_role(0, device, dtype)
            del ref_feat

            if reference_kind_ids is None:
                kind_ids = torch.zeros((bs, ref_frames), device=device, dtype=torch.long)
            else:
                kind_ids = torch.as_tensor(reference_kind_ids, device=device, dtype=torch.long)
                if kind_ids.ndim == 1:
                    kind_ids = kind_ids.unsqueeze(0).expand(bs, -1)

            if anchor_subframe_ids is None:
                subframe_ids = torch.zeros((bs, ref_frames), device=device, dtype=torch.long)
            else:
                subframe_ids = torch.as_tensor(anchor_subframe_ids, device=device, dtype=torch.long)
                if subframe_ids.ndim == 1:
                    subframe_ids = subframe_ids.unsqueeze(0).expand(bs, -1)

            kind_emb = self.reference_kind_embedding(kind_ids).to(dtype).repeat_interleave(tokens_per_frame, dim=1)
            sub_emb = self.anchor_subframe_embedding(subframe_ids).to(dtype).repeat_interleave(tokens_per_frame, dim=1)
            ref_tokens = ref_tokens + kind_emb + sub_emb

        if anchor_latent_indices is None:
            anchor_idx = torch.zeros((bs, ref_frames), device=device, dtype=torch.long)
        else:
            anchor_idx = torch.as_tensor(anchor_latent_indices, device=device, dtype=torch.long)
            if anchor_idx.ndim == 1:
                anchor_idx = anchor_idx.unsqueeze(0).expand(bs, -1)
        if ref_frames > 0 and (torch.any(anchor_idx < 0) or torch.any(anchor_idx >= target_frames)):
            raise ValueError(
                f"MoBack anchor_latent_indices {anchor_idx.tolist()} out of range for target_frames={target_frames}."
            )

        token_parts = [p for p in (ref_tokens, target_tokens, source_tokens) if p is not None]
        hidden = torch.cat(token_parts, dim=1)

        # Frame-aligned 3D RoPE via WanModel's native EmbedND
        pos_ids = build_incontext_position_ids(
            anchor_idx,
            reference_frames=ref_frames,
            target_frames=target_frames,
            source_frames=source_frames,
            height=patch_h,
            width=patch_w,
            device=device,
        )
        freqs = self.rope_embedder(pos_ids.to(dtype=dtype)).movedim(1, 2)

        # Segment-aware 4x4x4 VSA layout (built per-forward so no device buffers persist across executions)
        segment_shapes = tuple([(1, patch_h, patch_w)] * ref_frames + [(target_frames, patch_h, patch_w)] + ([(source_frames, patch_h, patch_w)] if source_frames > 0 else []))
        vsa_layout = build_vsa_layout(segment_shapes, device) if self.vsa_sparsity is not None else None

        # Time & context embeddings
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep.flatten()).to(dtype=dtype))
        e = e.reshape(timestep.shape[0], -1, e.shape[-1])
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))

        if context.shape[1] < self.text_len:
            context = F.pad(context, (0, 0, 0, self.text_len - context.shape[1]))
        elif context.shape[1] > self.text_len:
            context = context[:, : self.text_len]
        context = self.text_embedding(context)

        first = ref_frames * patch_h * patch_w
        end = first + target_frames * patch_h * patch_w
        target_token_count = end - first
        last_index = len(self.blocks) - 1

        patches_replace = transformer_options.get("patches_replace", {})
        patches = transformer_options.get("patches", {})
        blocks_replace = patches_replace.get("dit", {})
        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "double"

        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
        with comfy.model_prefetch.malloc_graph_scope(device):
            try:
                for i, block in enumerate(self.blocks):
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, dtype, malloc_scope="block")
                    transformer_options["block_index"] = i
                    prune_slice = (first, end) if i == last_index else None
                    if ("double_block", i) in blocks_replace:
                        def block_wrap(args):
                            return {
                                "img": block(
                                    args["img"],
                                    context=args["txt"],
                                    e=args["vec"],
                                    freqs=args["pe"],
                                    vsa_layout=vsa_layout,
                                    prune_slice=prune_slice,
                                    transformer_options=args["transformer_options"],
                                )
                            }
                        out = blocks_replace[("double_block", i)](
                            {"img": hidden, "txt": context, "vec": e0, "pe": freqs, "transformer_options": transformer_options},
                            {"original_block": block_wrap},
                        )
                        hidden = out["img"]
                    else:
                        hidden = block(
                            hidden,
                            e=e0,
                            freqs=freqs,
                            context=context,
                            vsa_layout=vsa_layout,
                            prune_slice=prune_slice,
                            transformer_options=transformer_options,
                        )

                    # Ensure target-only selection even if a block replacement (e.g. SkipLayerGuidanceDiT) skipped block_wrap.
                    if i == last_index and hidden.shape[1] != target_token_count:
                        hidden = hidden[:, first:end].contiguous()

                    if "double_block" in patches:
                        img_offset = 0 if i == last_index else first
                        for p in patches["double_block"]:
                            out = p({"img": hidden, "x": x, "vec": e, "block_index": i, "img_offset": img_offset, "transformer_options": transformer_options})
                            hidden = out["img"]
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
            except BaseException:
                try:
                    comfy.model_prefetch.cleanup_prefetch_queue(prefetch_queue, device)
                except Exception:
                    logging.exception("Failed to release MoBack prefetch queue while handling an exception")
                raise

        hidden = self.head(hidden, e)
        out_latent = self.unpatchify(hidden, grid_sizes)
        return out_latent[:, :, :orig_t, :orig_h, :orig_w]
