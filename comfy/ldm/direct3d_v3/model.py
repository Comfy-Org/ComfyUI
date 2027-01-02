from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.hunyuan3dv2_1.hunyuandit import MLP, TimestepEmbedder
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention

DECODER_CHUNK = 4096  # tokens per chunk of the decoder's per-voxel modulation
MLP_CHUNK = 16384  # tokens per chunk of the MLP hidden state


def fold_norm(norm, x, scale, shift):
    """The norm's affine folded into the modulation, (1 + scale) * (w * n + b) + shift, as the scale and shift of n."""
    weight, bias, offload_stream = comfy.ops.cast_bias_weight(norm, x, offloadable=True)
    folded = weight * (1 + scale) - 1, torch.addcmul(shift, bias, 1 + scale)
    comfy.ops.uncast_bias_weight(norm, weight, bias, offload_stream)
    return folded


def window_partition(coords, window, shift):
    """Token order grouped by cubic window of the shifted patch coords, and the window lengths."""
    cells = torch.div(coords + shift, window, rounding_mode="floor")
    _, ny, nz = (cells.max(0).values + 1).tolist()
    keys = (cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]
    order = torch.argsort(keys)
    lengths = torch.bincount(keys)
    return order, lengths[lengths > 0].tolist()


def rope_freqs_cis(coords, head_dim):
    """Interleaved RoPE over the (x, y, z) patch coords, [1, N, 1, head_dim // 2, 2, 2] for [B, N, heads, head_dim]."""
    freq_dim = head_dim // 6
    freqs = 1.0 / 10000.0 ** (torch.arange(freq_dim, dtype=torch.float32, device=coords.device) / freq_dim)
    phases = (coords.float().unsqueeze(-1) * freqs).flatten(1)
    cos, sin = phases.cos(), phases.sin()
    return torch.stack([torch.stack([cos, sin], -1), torch.stack([-sin, cos], -1)], -1)[None, :, None]


def window_attention(q, k, v, partition, out, **kwargs):
    """Attention within each window, [B, N, heads, head_dim]; the result is scattered back into out."""
    order, lengths = partition
    q, k, v = q[:, order], k[:, order], v[:, order]
    heads = q.shape[2]
    start = 0
    for length in lengths:
        w = slice(start, start + length)
        qw, kw, vw = (AttentionTensorContainer(t[:, w].transpose(1, 2)) for t in (q, k, v))
        out[:, order[w]] = optimized_attention(qw, kw, vw, heads, skip_reshape=True, skip_output_reshape=True, **kwargs).transpose(1, 2)
        start += length
    return out


class SplitWindowAttention(nn.Module):
    """Self-attention with half of the heads in the regular windows and half in the shifted ones."""

    def __init__(self, dim, num_heads, device=None, dtype=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.to_q = operations.Linear(dim, dim, bias=False, device=device, dtype=dtype)
        self.to_k = operations.Linear(dim, dim, bias=False, device=device, dtype=dtype)
        self.to_v = operations.Linear(dim, dim, bias=False, device=device, dtype=dtype)
        self.q_norm = operations.RMSNorm(head_dim, eps=1e-6, device=device, dtype=dtype)
        self.k_norm = operations.RMSNorm(head_dim, eps=1e-6, device=device, dtype=dtype)
        self.out_proj = operations.Linear(dim, dim, device=device, dtype=dtype)

    def forward(self, x, freqs_cis, partitions, transformer_options={}):
        q, k, v = (proj(x).unflatten(-1, (self.num_heads, -1)) for proj in (self.to_q, self.to_k, self.to_v))
        # RoPE goes before the QK norm
        q, k = apply_rope(q, k, freqs_cis)
        q, k = self.q_norm(q), self.k_norm(k)
        out = torch.empty_like(v)
        half = self.num_heads // 2
        for heads, partition in zip((slice(0, half), slice(half, None)), partitions):
            window_attention(q[:, :, heads], k[:, :, heads], v[:, :, heads], partition, out[:, :, heads],
                             transformer_options=transformer_options, preferred_attention=self.comfy_attention)
        return self.out_proj(out.flatten(2))


class CrossAttention(nn.Module):
    def __init__(self, dim, context_dim, num_heads, device=None, dtype=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.to_q = operations.Linear(dim, dim, bias=False, device=device, dtype=dtype)
        self.to_k = operations.Linear(context_dim, dim, bias=False, device=device, dtype=dtype)
        self.to_v = operations.Linear(context_dim, dim, bias=False, device=device, dtype=dtype)
        self.q_norm = operations.RMSNorm(head_dim, eps=1e-6, device=device, dtype=dtype)
        self.k_norm = operations.RMSNorm(head_dim, eps=1e-6, device=device, dtype=dtype)
        self.out_proj = operations.Linear(dim, dim, device=device, dtype=dtype)

    def forward(self, x, context, transformer_options={}):
        q = self.q_norm(self.to_q(x).unflatten(-1, (self.num_heads, -1))).flatten(2)
        k = self.k_norm(self.to_k(context).unflatten(-1, (self.num_heads, -1))).flatten(2)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(self.to_v(context))
        out = optimized_attention(q, k, v, self.num_heads, transformer_options=transformer_options, preferred_attention=self.comfy_attention)
        return self.out_proj(out)


class Direct3DV3Block(nn.Module):
    def __init__(self, dim, context_dim, num_heads, skip, device=None, dtype=None, operations=None):
        super().__init__()
        self.norm1 = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
        self.attn1 = SplitWindowAttention(dim, num_heads, device=device, dtype=dtype, operations=operations)
        self.norm2 = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
        self.attn2 = CrossAttention(dim, context_dim, num_heads, device=device, dtype=dtype, operations=operations)
        self.norm3 = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
        if skip:
            self.skip_norm = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
            self.skip_linear = operations.Linear(2 * dim, dim, device=device, dtype=dtype)
        self.mlp = MLP(width=dim, operations=operations, device=device, dtype=dtype)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), operations.Linear(dim, 6 * dim, device=device, dtype=dtype))

    def forward(self, x, t_emb, context, freqs_cis, partitions, skip=None, transformer_options={}):
        # x is updated in place: under the memory compiler no allocation may outlive the block
        if skip is not None:
            x.copy_(self.skip_norm(self.skip_linear(torch.cat([skip, x], dim=-1))))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t_emb).chunk(6, dim=-1)
        scale_msa, shift_msa = fold_norm(self.norm1, x, scale_msa, shift_msa)
        scale_mlp, shift_mlp = fold_norm(self.norm3, x, scale_mlp, shift_mlp)
        x.addcmul_(self.attn1(comfy.quant_ops.ck.adaln(x, scale_msa, shift_msa, self.norm1.eps), freqs_cis, partitions, transformer_options), gate_msa)
        if context is None:
            x.add_(self.attn2.out_proj(x.new_zeros(x.shape[-1])))
        else:
            x.add_(self.attn2(self.norm2(x), context, transformer_options))
        for start in range(0, x.shape[1], MLP_CHUNK):
            h = x[:, start:start + MLP_CHUNK]
            h.addcmul_(self.mlp(comfy.quant_ops.ck.adaln(h, scale_mlp, shift_mlp, self.norm3.eps)), gate_mlp)
        return x


class PixelAttentionBlock(nn.Module):
    """Per-voxel features modulated by their token, mixed across tokens through a compact window attention."""

    def __init__(self, channels, dim, patch_voxels, num_heads, device=None, dtype=None, operations=None):
        super().__init__()
        self.channels = channels
        self.patch_voxels = patch_voxels
        self.norm1 = operations.LayerNorm(channels, eps=1e-6, device=device, dtype=dtype)
        self.compact_proj = operations.Linear(patch_voxels * channels, dim, device=device, dtype=dtype)
        self.compact_unproj = operations.Linear(dim, patch_voxels * channels, device=device, dtype=dtype)
        self.attn1 = SplitWindowAttention(dim, num_heads, device=device, dtype=dtype, operations=operations)
        self.norm2 = operations.LayerNorm(channels, eps=1e-6, device=device, dtype=dtype)
        self.mlp = MLP(width=channels, operations=operations, device=device, dtype=dtype)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), operations.Linear(dim, patch_voxels * 6 * channels, device=device, dtype=dtype))

    def modulation(self, y, weight, bias):
        terms = F.linear(F.silu(y), weight, bias)
        return terms.unflatten(-1, (self.patch_voxels, -1, self.channels)).unbind(-2)

    def forward(self, x, y, freqs_cis, partitions, transformer_options={}):
        # x [B, N, patch_voxels, channels], y [B, N, dim]; the modulation is too wide to keep for every token, so it is computed per chunk
        linear = self.adaLN_modulation[1]
        weight, bias, offload_stream = comfy.ops.cast_bias_weight(linear, y, offloadable=True)
        terms = weight.view(self.patch_voxels, 6, self.channels, -1), bias.view(self.patch_voxels, 6, self.channels)
        before = terms[0][:, :2].reshape(-1, weight.shape[1]), terms[1][:, :2].reshape(-1)
        after = terms[0][:, 2:].reshape(-1, weight.shape[1]), terms[1][:, 2:].reshape(-1)
        comfy.ops.uncast_bias_weight(linear, weight, bias, offload_stream)
        del weight, bias, terms

        chunks = [slice(i, i + DECODER_CHUNK) for i in range(0, x.shape[1], DECODER_CHUNK)]
        compact = y.new_empty(y.shape)
        for part in chunks:
            shift, scale = self.modulation(y[:, part], *before)
            compact[:, part] = self.compact_proj(torch.addcmul(shift, self.norm1(x[:, part]), 1 + scale).flatten(2))
        attended = self.attn1(compact, freqs_cis, partitions, transformer_options)
        del compact
        for part in chunks:
            gate, shift, scale, mlp_gate = self.modulation(y[:, part], *after)
            h = x[:, part]
            h.addcmul_(self.compact_unproj(attended[:, part]).unflatten(-1, (self.patch_voxels, self.channels)), gate)
            h.addcmul_(self.mlp(torch.addcmul(shift, self.norm2(h), 1 + scale)), mlp_gate)
        return x


class PixelAttentionDecoder(nn.Module):
    def __init__(self, in_channels, channels, dim, num_blocks, patch_voxels, num_heads, device=None, dtype=None, operations=None):
        super().__init__()
        self.input_proj = operations.Linear(in_channels, channels, device=device, dtype=dtype)
        self.res_blocks = nn.ModuleList([
            PixelAttentionBlock(channels, dim, patch_voxels, num_heads, device=device, dtype=dtype, operations=operations)
            for _ in range(num_blocks)
        ])
        self.final_layer = nn.Sequential(OrderedDict(
            norm_final=operations.LayerNorm(channels, elementwise_affine=False, eps=1e-6, device=device, dtype=dtype),
            linear=operations.Linear(channels, in_channels, device=device, dtype=dtype),
        ))


class Direct3DV3(nn.Module):
    """Latent-free sparse SDF transformer of Direct3D-V3: each token is an 8^3 voxel patch of the SDF on the surface band."""

    def __init__(self, in_channels=1, hidden_size=1536, context_dim=5120, depth=17, num_heads=16, patch_size=8,
                 decoder_channels=8, num_decoder_blocks=2, image_model=None, device=None, dtype=None, operations=None):
        super().__init__()
        self.dtype = dtype
        self.patch_size = patch_size
        self.head_dim = hidden_size // num_heads
        patch_voxels = patch_size ** 3
        self.x_embedder = operations.Linear(in_channels * patch_voxels, hidden_size, device=device, dtype=dtype)
        self.t_embedder = TimestepEmbedder(hidden_size, hidden_size * 4, operations=operations, device=device, dtype=dtype)
        self.blocks = nn.ModuleList([
            Direct3DV3Block(hidden_size, context_dim, num_heads, skip=i > depth // 2, device=device, dtype=dtype, operations=operations)
            for i in range(depth)
        ])
        self.decoder = PixelAttentionDecoder(in_channels, decoder_channels, hidden_size, num_decoder_blocks, patch_voxels, num_heads,
                                             device=device, dtype=dtype, operations=operations)

    def forward_orig(self, x, timestep, context, coords, resolution, transformer_options={}):
        """x0 prediction for rows sharing one sparse structure: x [B, N, patch_voxels], coords [N, 3] patch coords."""
        # the windows are half the patch grid, shifted by half a window for the second half of the heads
        window = resolution // self.patch_size // 2
        partitions = (window_partition(coords, window, 0), window_partition(coords, window, window // 2))
        freqs_cis = rope_freqs_cis(coords, self.head_dim)
        # trained with t = 1 - sigma (data at 1), scaled by 1000
        t_emb = self.t_embedder.mlp(self.t_embedder.time_embed(1000.0 - timestep).to(x.dtype)).unsqueeze(1)

        h = self.x_embedder(x)
        # the blocks after the middle one take the outputs of the ones before it in reverse (with an even depth block 0's is unused)
        mid = len(self.blocks) // 2
        skips = h.new_empty((len(self.blocks) - 1 - mid, *h.shape))  # outside the compiler graph, they span blocks
        decoder = self.decoder
        chunks = [slice(i, i + DECODER_CHUNK) for i in range(0, x.shape[1], DECODER_CHUNK)]
        comfy.model_prefetch.malloc_graph_begin(x.device)
        # one compiler scope per differently allocating part, so the head reuses the blocks' compiler memory
        for first, modules, scope in ((0, list(self.blocks[:mid + 1]), "block"), (mid + 1, list(self.blocks[mid + 1:]), "skip_block"),
                                      (0, [decoder.input_proj], "head_in"), (0, list(decoder.res_blocks), "head_block"), (0, [decoder.final_layer], "head_out")):
            if scope == "head_in":
                # the head's state spans its scopes: allocated outside the graph, in the skips' place
                with comfy.model_prefetch.pause_malloc_graph():
                    del skips
                    voxels = h.new_empty((*x.shape[:2], x.shape[2] // decoder.input_proj.in_features, decoder.input_proj.out_features))
                    out = torch.empty_like(x)
            prefetch_queue = comfy.model_prefetch.make_prefetch_queue(modules, x.device, transformer_options)
            for i, module in enumerate(modules, start=first):
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, module, x.dtype, malloc_scope=scope)
                if scope == "head_in":
                    for part in chunks:
                        voxels[:, part] = module(x[:, part].unflatten(-1, (-1, module.in_features)))
                elif scope == "head_block":
                    module(voxels, h, freqs_cis, partitions, transformer_options)
                elif scope == "head_out":
                    for part in chunks:
                        out[:, part] = module(voxels[:, part]).flatten(2)
                else:
                    h = module(h, t_emb, context, freqs_cis, partitions, skip=skips[i - mid - 1] if i > mid else None,
                               transformer_options=transformer_options)
                    if mid - len(skips) <= i < mid:
                        skips[mid - 1 - i].copy_(h)
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope=scope)
        comfy.model_prefetch.malloc_graph_end()
        del voxels
        return out.clamp_(-1.0, 1.0)

    def turn(self, x, coords, axes, flips, grid):
        """Patches x [..., N, patch^3 * channels] and coords [N, 3] rotated on the sample grid: new axis i is old axis axes[i],
        mirrored where flips[i]."""
        coords = torch.stack([grid - 1 - coords[:, a] if f else coords[:, a] for a, f in zip(axes, flips)], 1)
        x = x.unflatten(-1, (self.patch_size,) * 3 + (-1,))
        x = x.permute(*range(x.ndim - 4), *(x.ndim - 4 + a for a in axes), x.ndim - 1).flip([i - 4 for i, f in enumerate(flips) if f])
        return x.flatten(-4), coords

    def fill_patches(self, x, voxels, tokens):
        """Patches [B, tokens, patch^3 * channels] with x [B, M, channels] in the given voxels and zeros in the others."""
        out = x.new_zeros(x.shape[0], tokens * self.patch_size ** 3, x.shape[2])
        out[:, voxels] = x
        return out.unflatten(1, (tokens, -1)).flatten(2)

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, transformer_options, direct3d_coords, direct3d_coord_counts, direct3d_resolution,
                 direct3d_view_weights=None, direct3d_view_context=None, direct3d_view_turns=None,
                 direct3d_voxels=None, direct3d_voxel_counts=None, **kwargs):
        # x [B, patch_voxels, tokens, 1], or [B, channels, voxels, 1] for the albedo model, is zero padded to the longest mesh,
        # and rows cycle through the meshes of direct3d_coords. Uncond rows have an all-zero context, whose cross-attention is
        # out_proj(0), so they skip it.
        items = direct3d_coords.split(direct3d_coord_counts)
        # the albedo model only has colours in the voxels of its patches that the surface touches, and sees zeros in the others
        albedo = direct3d_voxels is not None
        counts = direct3d_voxel_counts if albedo else direct3d_coord_counts
        voxels = direct3d_voxels.split(counts) if albedo else None
        # each extra view also predicts x0 with the mesh turned to face it, blended in per patch or voxel by the view weights
        view_weights = direct3d_view_weights.split(counts, 1) if direct3d_view_weights is not None else None
        grid = direct3d_resolution // self.patch_size
        has_context = context.flatten(1).any(1).tolist()
        if x.shape[0] % len(items):
            raise ValueError(f"Direct3D-V3: the latent batch of {x.shape[0]} does not cycle through the {len(items)} meshes of its conditioning.")
        sigma = (timestep / 1000.0).view(-1, 1, 1)
        parts = []
        for i, coords in enumerate(items):
            n = counts[i]
            if n == 0:  # a mesh with nothing left to refine keeps zero velocity
                continue
            for conditioned in (True, False):
                rows = [r for r in range(i, x.shape[0], len(items)) if has_context[r] == conditioned]
                if not rows:
                    continue
                if len(rows) == x.shape[0]:
                    rows = slice(None)  # a view rather than a copy of the input
                xi = x[rows, :, :n, 0].transpose(1, 2)
                state = self.fill_patches(xi, voxels[i], coords.shape[0]) if albedo else xi
                x0 = self.forward_orig(state, timestep[rows], context[rows] if conditioned else None, coords, direct3d_resolution, transformer_options)
                if albedo:
                    x0 = x0.view(x0.shape[0], -1, x.shape[1])[:, voxels[i]]
                # the albedo model's uncond pass barely depends on the orientation, one serves every view
                if view_weights is not None and (conditioned or not albedo):
                    weights = view_weights[i].unsqueeze(-1)
                    x0 = x0 * (1 - weights.sum(0))
                    for v, (axes, flips) in enumerate(direct3d_view_turns):
                        xv, cv = self.turn(state, coords, axes, flips, grid)
                        pred = self.forward_orig(xv, timestep[rows], direct3d_view_context[rows, v] if conditioned else None, cv, direct3d_resolution, transformer_options)
                        back = sorted(range(3), key=axes.__getitem__)
                        pred = self.turn(pred, cv, back, [flips[a] for a in back], grid)[0]
                        if albedo:
                            pred = pred.view(pred.shape[0], -1, x.shape[1])[:, voxels[i]]
                        x0.addcmul_(pred, weights[v])
                # the model predicts x0; the sampler takes the flow velocity, subtracted in fp32
                parts.append((rows, n, ((xi.float() - x0.float()) / sigma[rows]).transpose(1, 2)))
        if len(parts) == 1 and parts[0][0] == slice(None) and parts[0][1] == x.shape[2]:  # one mesh, every row in one pass
            return parts[0][2].unsqueeze(-1)
        out = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
        for rows, n, velocity in parts:
            out[rows, :, :n, 0] = velocity
        return out
