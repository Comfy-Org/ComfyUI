import torch
from torch import nn
import math

import comfy.ldm.common_dit
import comfy.model_management
import comfy.ops
import comfy.quant_ops
import comfy.model_prefetch
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention, optimized_attention_masked
from comfy.ldm.flux.math import apply_rope1
from comfy.ldm.flux.layers import EmbedND

def attention(q, k, v, heads, transformer_options={}, preferred_attention=None):
    if isinstance(q, AttentionTensorContainer):
        q, k, v = q.take(), k.take(), v.take()
    q = AttentionTensorContainer(q.transpose(1, 2))
    k = AttentionTensorContainer(k.transpose(1, 2))
    v = AttentionTensorContainer(v.transpose(1, 2))
    return optimized_attention(
        q, k, v,
        heads=heads,
        preferred_attention=preferred_attention,
        skip_reshape=True,
        transformer_options=transformer_options
    )

def apply_scale_shift_norm(norm, x, scale, shift):
    if comfy.model_management.in_training:
        return torch.addcmul(shift, norm(x), scale + 1.0)
    return comfy.quant_ops.ck.adaln(x, scale, shift, norm.eps)

def apply_gate_sum(x, out, gate):
    return torch.addcmul(x, gate, out)

def get_shift_scale_gate(params):
    shift, scale, gate = torch.chunk(params, 3, dim=-1)
    return tuple(x.unsqueeze(1) for x in (shift, scale, gate))

def get_freqs(dim, max_period=10000.0):
    return torch.exp(-math.log(max_period) * torch.arange(start=0, end=dim, dtype=torch.float32) / dim)


class TimeEmbeddings(nn.Module):
    def __init__(self, model_dim, time_dim, max_period=10000.0, operation_settings=None):
        super().__init__()
        assert model_dim % 2 == 0
        self.model_dim = model_dim
        self.max_period = max_period
        self.register_buffer("freqs", get_freqs(model_dim // 2, max_period), persistent=False)
        operations = operation_settings.get("operations")
        self.in_layer = operations.Linear(model_dim, time_dim, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.activation = nn.SiLU()
        self.out_layer = operations.Linear(time_dim, time_dim, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def forward(self, timestep, dtype):
        args = torch.outer(timestep, self.freqs.to(device=timestep.device))
        time_embed = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype)
        time_embed = self.out_layer(self.activation(self.in_layer(time_embed)))
        return time_embed


class TextEmbeddings(nn.Module):
    def __init__(self, text_dim, model_dim, operation_settings=None):
        super().__init__()
        operations = operation_settings.get("operations")
        self.in_layer = operations.Linear(text_dim, model_dim, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.norm = operations.LayerNorm(model_dim, elementwise_affine=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def forward(self, text_embed):
        text_embed = self.in_layer(text_embed)
        return self.norm(text_embed).type_as(text_embed)


class VisualEmbeddings(nn.Module):
    def __init__(self, visual_dim, model_dim, patch_size, operation_settings=None):
        super().__init__()
        self.patch_size = patch_size
        operations = operation_settings.get("operations")
        self.in_layer = operations.Linear(visual_dim, model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def forward(self, x):
        x = x.movedim(1, -1)  # B C T H W -> B T H W C
        B, T, H, W, dim = x.shape
        pt, ph, pw = self.patch_size

        x = x.view(
            B,
            T // pt, pt,
            H // ph, ph,
            W // pw, pw,
            dim,
        ).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)

        return self.in_layer(x)


class Modulation(nn.Module):
    def __init__(self, time_dim, model_dim, num_params, operation_settings=None):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = operation_settings.get("operations").Linear(time_dim, num_params * model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def forward(self, x):
        return self.out_layer(self.activation(x))


class SelfAttention(nn.Module):
    def __init__(self, num_channels, head_dim, operation_settings=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        assert num_channels % head_dim == 0
        self.num_heads = num_channels // head_dim
        self.head_dim = head_dim

        operations = operation_settings.get("operations")
        self.to_query = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.to_key = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.to_value = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.query_norm = operations.RMSNorm(head_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.key_norm = operations.RMSNorm(head_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

        self.out_layer = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def _compute_qk(self, x, freqs, proj_fn, norm):
        result = proj_fn(x).view(*x.shape[:-1], self.num_heads, -1)
        if comfy.model_management.in_training:
            return apply_rope1(norm(result), freqs)
        scale, _, offload_stream = comfy.ops.cast_bias_weight(norm, result, offloadable=True)
        # the norms keep eps=None, for which F.rms_norm uses the float32 eps in half precision too
        result = comfy.quant_ops.ck.rms_rope1(result, freqs, scale, torch.finfo(torch.float32).eps)
        comfy.ops.uncast_bias_weight(norm, scale, None, offload_stream)
        return result

    def forward(self, x, freqs, transformer_options={}):
        q = self._compute_qk(x, freqs, self.to_query, self.query_norm)
        k = self._compute_qk(x, freqs, self.to_key, self.key_norm)
        v = self.to_value(x).view(*x.shape[:-1], self.num_heads, -1)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        out = attention(q, k, v, self.num_heads, preferred_attention=self.comfy_attention, transformer_options=transformer_options)
        return self.out_layer(out)


class CrossAttention(SelfAttention):
    def get_qkv(self, x, context):
        q = self.to_query(x).view(*x.shape[:-1], self.num_heads, -1)
        k = self.to_key(context).view(*context.shape[:-1], self.num_heads, -1)
        v = self.to_value(context).view(*context.shape[:-1], self.num_heads, -1)
        return q, k, v

    def forward(self, x, context, transformer_options={}):
        q, k, v = self.get_qkv(x, context)
        q, k, v = AttentionTensorContainer(self.query_norm(q)), AttentionTensorContainer(self.key_norm(k)), AttentionTensorContainer(v)
        out = attention(q, k, v, self.num_heads, preferred_attention=self.comfy_attention, transformer_options=transformer_options)
        return self.out_layer(out)


class FeedForward(nn.Module):
    def __init__(self, dim, ff_dim, operation_settings=None):
        super().__init__()
        operations = operation_settings.get("operations")
        self.in_layer = operations.Linear(dim, ff_dim, bias=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.activation = nn.GELU()
        self.out_layer = operations.Linear(ff_dim, dim, bias=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.num_chunks = 4

    def _forward(self, x):
        return self.out_layer(self.activation(self.in_layer(x)))

    def _forward_chunked(self, x):
        chunks = torch.chunk(x, self.num_chunks, dim=1)
        output_chunks = []
        for chunk in chunks:
            output_chunks.append(self._forward(chunk))
        return torch.cat(output_chunks, dim=1)

    def forward(self, x):
        if x.shape[1] > 8192:
            return self._forward_chunked(x)
        else:
            return self._forward(x)


class OutLayer(nn.Module):
    def __init__(self, model_dim, time_dim, visual_dim, patch_size, operation_settings=None):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = Modulation(time_dim, model_dim, 2, operation_settings=operation_settings)
        operations = operation_settings.get("operations")
        self.norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.out_layer = operations.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def forward(self, visual_embed, time_embed):
        B, T, H, W, _ = visual_embed.shape
        shift, scale = torch.chunk(self.modulation(time_embed), 2, dim=-1)
        scale = scale[:, None, None, None, :]
        shift = shift[:, None, None, None, :]
        visual_embed = apply_scale_shift_norm(self.norm, visual_embed, scale, shift)
        x = self.out_layer(visual_embed)

        out_dim = x.shape[-1] // (self.patch_size[0] * self.patch_size[1] * self.patch_size[2])
        x = x.view(
            B, T, H, W,
            out_dim,
            self.patch_size[0], self.patch_size[1], self.patch_size[2]
        )
        return x.permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(2, 3).flatten(3, 4).flatten(4, 5)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, operation_settings=None):
        super().__init__()
        self.text_modulation = Modulation(time_dim, model_dim, 6, operation_settings=operation_settings)
        operations = operation_settings.get("operations")

        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)

        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)

    def forward(self, x, time_embed, freqs, transformer_options={}):
        self_attn_params, ff_params = torch.chunk(self.text_modulation(time_embed), 2, dim=-1)
        shift, scale, gate = get_shift_scale_gate(self_attn_params)
        out = apply_scale_shift_norm(self.self_attention_norm, x, scale, shift)
        out = self.self_attention(out, freqs, transformer_options=transformer_options)
        x = apply_gate_sum(x, out, gate)

        shift, scale, gate = get_shift_scale_gate(ff_params)
        out = apply_scale_shift_norm(self.feed_forward_norm, x, scale, shift)
        out = self.feed_forward(out)
        x = apply_gate_sum(x, out, gate)
        return x


class TransformerDecoderBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, num_baked=0, operation_settings=None):
        super().__init__()
        self.baked = num_baked > 0
        if self.baked:
            # zero-text checkpoints ship the modulation and the constant cross attention output per baked timestep
            self.visual_modulation_table = nn.Parameter(torch.empty(num_baked, 6 * model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype")))
            self.xattn_bias_table = nn.Parameter(torch.empty(num_baked, model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype")))
        else:
            self.visual_modulation = Modulation(time_dim, model_dim, 9, operation_settings=operation_settings)

        operations = operation_settings.get("operations")
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)

        if not self.baked:
            self.cross_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
            self.cross_attention = CrossAttention(model_dim, head_dim, operation_settings=operation_settings)

        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)

    def forward(self, visual_embed, text_embed, time_embed, freqs, transformer_options={}):
        if self.baked:
            # time_embed holds the interpolation weights over the baked timesteps
            params = (time_embed @ comfy.ops.cast_to_input(self.visual_modulation_table, time_embed)).to(visual_embed.dtype).chunk(2, dim=-1)
        else:
            params = torch.chunk(self.visual_modulation(time_embed), 3, dim=-1)
        # self attention
        shift, scale, gate = get_shift_scale_gate(params[0])
        visual_out = apply_scale_shift_norm(self.self_attention_norm, visual_embed, scale, shift)
        visual_out = self.self_attention(visual_out, freqs, transformer_options=transformer_options)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate)
        # cross attention
        if self.baked:
            visual_embed.add_((time_embed @ comfy.ops.cast_to_input(self.xattn_bias_table, time_embed)).unsqueeze(1))
        else:
            shift, scale, gate = get_shift_scale_gate(params[1])
            visual_out = apply_scale_shift_norm(self.cross_attention_norm, visual_embed, scale, shift)
            visual_out = self.cross_attention(visual_out, text_embed, transformer_options=transformer_options)
            visual_embed = apply_gate_sum(visual_embed, visual_out, gate)
        # feed forward
        shift, scale, gate = get_shift_scale_gate(params[-1])
        visual_out = apply_scale_shift_norm(self.feed_forward_norm, visual_embed, scale, shift)
        visual_out = self.feed_forward(visual_out)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate)
        return visual_embed


class Kandinsky5(nn.Module):
    def __init__(
        self,
        in_visual_dim=16, out_visual_dim=16, in_text_dim=3584, in_text_dim2=768, time_dim=512,
        model_dim=1792, ff_dim=7168, visual_embed_dim=132, patch_size=(1, 2, 2), num_text_blocks=2, num_visual_blocks=32,
        axes_dims=(16, 24, 24), rope_scale_factor=(1.0, 2.0, 2.0), baked_timesteps=None,
        dtype=None, device=None, operations=None, **kwargs
    ):
        super().__init__()
        head_dim = sum(axes_dims)
        self.rope_scale_factor = rope_scale_factor
        self.in_visual_dim = in_visual_dim
        self.model_dim = model_dim
        self.patch_size = patch_size
        self.visual_embed_dim = visual_embed_dim
        self.dtype = dtype
        self.device = device
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}

        self.baked_timesteps = baked_timesteps
        num_baked = 0
        if baked_timesteps is None:
            self.time_embeddings = TimeEmbeddings(model_dim, time_dim, operation_settings=operation_settings)
            self.text_embeddings = TextEmbeddings(in_text_dim, model_dim, operation_settings=operation_settings)
            self.pooled_text_embeddings = TextEmbeddings(in_text_dim2, time_dim, operation_settings=operation_settings)
        else:
            num_baked = len(baked_timesteps)
            self.time_embed_table = nn.Parameter(torch.empty(num_baked, time_dim, device=device, dtype=dtype))
        self.visual_embeddings = VisualEmbeddings(visual_embed_dim, model_dim, patch_size, operation_settings=operation_settings)

        if baked_timesteps is None:
            self.text_transformer_blocks = nn.ModuleList(
                [TransformerEncoderBlock(model_dim, time_dim, ff_dim, head_dim, operation_settings=operation_settings) for _ in range(num_text_blocks)]
            )

        self.visual_transformer_blocks = nn.ModuleList(
            [TransformerDecoderBlock(model_dim, time_dim, ff_dim, head_dim, num_baked=num_baked, operation_settings=operation_settings) for _ in range(num_visual_blocks)]
        )

        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, patch_size, operation_settings=operation_settings)

        self.rope_embedder_3d = EmbedND(dim=head_dim, theta=10000.0, axes_dim=axes_dims)
        self.rope_embedder_1d = EmbedND(dim=head_dim, theta=10000.0, axes_dim=[head_dim])

    def rope_encode_1d(self, seq_len, seq_start=0, steps=None, device=None, dtype=None, transformer_options={}):
        steps = seq_len if steps is None else steps
        seq_ids = torch.linspace(seq_start, seq_start + (seq_len - 1), steps=steps, device=device, dtype=dtype)
        seq_ids = seq_ids.reshape(-1, 1).unsqueeze(0)  # Shape: (1, steps, 1)
        freqs = self.rope_embedder_1d(seq_ids).movedim(1, 2)
        return freqs

    def rope_encode_3d(self, t, h, w, t_start=0, steps_t=None, steps_h=None, steps_w=None, device=None, dtype=None, transformer_options={}):

        patch_size = self.patch_size
        t_len = ((t + (patch_size[0] // 2)) // patch_size[0])
        h_len = ((h + (patch_size[1] // 2)) // patch_size[1])
        w_len = ((w + (patch_size[2] // 2)) // patch_size[2])

        if steps_t is None:
            steps_t = t_len
        if steps_h is None:
            steps_h = h_len
        if steps_w is None:
            steps_w = w_len

        h_start = 0
        w_start = 0
        rope_options = transformer_options.get("rope_options", None)
        if rope_options is not None:
            t_len = (t_len - 1.0) * rope_options.get("scale_t", 1.0) + 1.0
            h_len = (h_len - 1.0) * rope_options.get("scale_y", 1.0) + 1.0
            w_len = (w_len - 1.0) * rope_options.get("scale_x", 1.0) + 1.0

            t_start += rope_options.get("shift_t", 0.0)
            h_start += rope_options.get("shift_y", 0.0)
            w_start += rope_options.get("shift_x", 0.0)
        else:
            rope_scale_factor = self.rope_scale_factor
            if self.model_dim == 4096: # pro video model uses different rope scaling at higher resolutions
                if h * w >= 14080:
                    rope_scale_factor = (1.0, 3.16, 3.16)

            t_len = (t_len - 1.0) / rope_scale_factor[0] + 1.0
            h_len = (h_len - 1.0) / rope_scale_factor[1] + 1.0
            w_len = (w_len - 1.0) / rope_scale_factor[2] + 1.0

        img_ids = torch.zeros((steps_t, steps_h, steps_w, 3), device=device, dtype=dtype)
        img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + torch.linspace(t_start, t_start + (t_len - 1), steps=steps_t, device=device, dtype=dtype).reshape(-1, 1, 1)
        img_ids[:, :, :, 1] = img_ids[:, :, :, 1] + torch.linspace(h_start, h_start + (h_len - 1), steps=steps_h, device=device, dtype=dtype).reshape(1, -1, 1)
        img_ids[:, :, :, 2] = img_ids[:, :, :, 2] + torch.linspace(w_start, w_start + (w_len - 1), steps=steps_w, device=device, dtype=dtype).reshape(1, 1, -1)
        img_ids = img_ids.reshape(1, -1, img_ids.shape[-1])

        freqs = self.rope_embedder_3d(img_ids).movedim(1, 2)
        return freqs

    def baked_timestep_weights(self, timestep):
        # linear interpolation between the two baked timesteps around each requested one, clamped to the baked range
        grid = torch.tensor(self.baked_timesteps, device=timestep.device)
        t = (timestep.float() / 1000).clamp(self.baked_timesteps[0], self.baked_timesteps[-1])
        hi = torch.searchsorted(grid, t).clamp(1, grid.shape[0] - 1)
        lo = hi - 1
        w = ((t - grid[lo]) / (grid[hi] - grid[lo])).unsqueeze(1)
        weights = torch.zeros(t.shape[0], grid.shape[0], device=t.device)
        return weights.scatter_(1, lo.unsqueeze(1), 1 - w).scatter_(1, hi.unsqueeze(1), w)

    def forward_orig(self, x, timestep, context, y, freqs, freqs_text, transformer_options={}, **kwargs):
        patches_replace = transformer_options.get("patches_replace", {})
        if self.baked_timesteps is not None:
            block_time = self.baked_timestep_weights(timestep)
            time_embed = (block_time @ comfy.ops.cast_to_input(self.time_embed_table, block_time)).to(x.dtype)
        else:
            context = self.text_embeddings(context)
            time_embed = self.time_embeddings(timestep, x.dtype) + self.pooled_text_embeddings(y)
            block_time = time_embed
            for block in self.text_transformer_blocks:
                context = block(context, time_embed, freqs_text, transformer_options=transformer_options)

        visual_embed = self.visual_embeddings(x)
        visual_shape = visual_embed.shape[:-1]
        visual_embed = visual_embed.flatten(1, -2)

        blocks_replace = patches_replace.get("dit", {})
        transformer_options["total_blocks"] = len(self.visual_transformer_blocks)
        transformer_options["block_type"] = "double"
        for i, block in enumerate(self.visual_transformer_blocks):
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return block(x=args["x"], context=args["context"], time_embed=args["time_embed"], freqs=args["freqs"], transformer_options=args.get("transformer_options"))
                visual_embed = blocks_replace[("double_block", i)]({"x": visual_embed, "context": context, "time_embed": block_time, "freqs": freqs, "transformer_options": transformer_options}, {"original_block": block_wrap})["x"]
            else:
                visual_embed = block(visual_embed, context, block_time, freqs=freqs, transformer_options=transformer_options)

        visual_embed = visual_embed.reshape(*visual_shape, -1)
        return self.out_layer(visual_embed, time_embed)

    def _forward(self, x, timestep, context=None, y=None, time_dim_replace=None, transformer_options={}, **kwargs):
        original_dims = x.ndim
        if original_dims == 4:
            x = x.unsqueeze(2)
        bs, c, t_len, h, w = x.shape
        x = comfy.ldm.common_dit.pad_to_patch_size(x, self.patch_size)

        if time_dim_replace is not None:
            time_dim_replace = comfy.ldm.common_dit.pad_to_patch_size(time_dim_replace, self.patch_size)
            x[:, :time_dim_replace.shape[1], :time_dim_replace.shape[2]] = time_dim_replace

        freqs = self.rope_encode_3d(t_len, h, w, device=x.device, dtype=x.dtype, transformer_options=transformer_options)
        freqs_text = None
        if self.baked_timesteps is None:
            freqs_text = self.rope_encode_1d(context.shape[1], device=x.device, dtype=x.dtype, transformer_options=transformer_options)

        out = self.forward_orig(x, timestep, context, y, freqs, freqs_text, transformer_options=transformer_options, **kwargs)
        out = out[:, :, :t_len, :h, :w]
        if original_dims == 4:
            out = out.squeeze(2)
        return out

    def forward(self, x, timestep, context=None, y=None, time_dim_replace=None, transformer_options={}, **kwargs):
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, y, time_dim_replace=time_dim_replace, transformer_options=transformer_options, **kwargs)


def frame_aligned_lengths(num_tokens, frames):
    # the first latent frame decodes to one pixel frame and takes one audio token; the rest split the remainder evenly
    if frames == 1:
        return [num_tokens]
    rest = num_tokens - 1
    return [1] + [rest * (i + 1) // (frames - 1) - rest * i // (frames - 1) for i in range(frames - 1)]


class FrameAlignedCrossAttention(CrossAttention):
    def forward(self, x, context, frames, context_lengths, transformer_options={}):
        q, k, v = self.get_qkv(x, context)
        q, k = self.query_norm(q), self.key_norm(k)
        B, N, H, D = q.shape
        # latent frame i attends only to its own audio tokens
        max_len = max(context_lengths)
        k, v = (torch.stack([torch.nn.functional.pad(g, (0, 0, 0, 0, 0, max_len - g.shape[1])) for g in t.split(context_lengths, dim=1)], dim=1).flatten(0, 1) for t in (k, v))
        valid = torch.arange(max_len, device=x.device) < torch.tensor(context_lengths, device=x.device)[:, None]
        mask = torch.zeros(valid.shape, dtype=q.dtype, device=x.device).masked_fill_(~valid, -torch.finfo(q.dtype).max).repeat(B, 1).unsqueeze(1)
        q = AttentionTensorContainer(q.reshape(B * frames, N // frames, H, D).transpose(1, 2))
        k, v = AttentionTensorContainer(k.transpose(1, 2)), AttentionTensorContainer(v.transpose(1, 2))
        out = optimized_attention_masked(q, k, v, heads=self.num_heads, mask=mask, preferred_attention=self.comfy_attention, skip_reshape=True, transformer_options=transformer_options)
        return self.out_layer(out.reshape(B, N, -1))


class TransformerAudioEncoderBlock(nn.Module):
    def __init__(self, model_dim, ff_dim, head_dim, operation_settings=None):
        super().__init__()
        operations = operation_settings.get("operations")
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)
        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)

    def forward(self, x, freqs, transformer_options={}):
        x = x + self.self_attention(self.self_attention_norm(x), freqs, transformer_options=transformer_options)
        return x + self.feed_forward(self.feed_forward_norm(x))


def apply_scale_shift_norm_split(norm, x, params, n):
    # params rows: 0 for the clean memory and reference tokens (t = 0), 1 for the noisy tokens
    shift, scale = params[0], params[1]
    return torch.cat((apply_scale_shift_norm(norm, x[:, :n], scale[:, :1], shift[:, :1]), apply_scale_shift_norm(norm, x[:, n:], scale[:, 1:], shift[:, 1:])), dim=1)


def apply_gate_sum_split(x, out, gate, n):
    return torch.cat((apply_gate_sum(x[:, :n], out[:, :n], gate[:, :1]), apply_gate_sum(x[:, n:], out[:, n:], gate[:, 1:])), dim=1)


class TransformerDecoderBlockS2V(TransformerDecoderBlock):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, audio=False, operation_settings=None):
        super().__init__(model_dim, time_dim, ff_dim, head_dim, operation_settings=operation_settings)
        self.audio = audio
        if audio:
            operations = operation_settings.get("operations")
            self.cross_attention_norm_v2a = operations.LayerNorm(model_dim, elementwise_affine=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
            self.cross_attention_v2a = FrameAlignedCrossAttention(model_dim, head_dim, operation_settings=operation_settings)

    def forward(self, x, context, audio, time_embed, freqs, n_clean, frames, audio_lengths, transformer_options={}):
        self_attn_params, cross_attn_params, ff_params = (torch.chunk(p, 3, dim=-1) for p in torch.chunk(self.visual_modulation(time_embed), 3, dim=-1))

        out = apply_scale_shift_norm_split(self.self_attention_norm, x, self_attn_params, n_clean)
        out = self.self_attention(out, freqs, transformer_options=transformer_options)
        x = apply_gate_sum_split(x, out, self_attn_params[2], n_clean)

        out = apply_scale_shift_norm_split(self.cross_attention_norm, x, cross_attn_params, n_clean)
        out = self.cross_attention(out, context, transformer_options=transformer_options)
        x = apply_gate_sum_split(x, out, cross_attn_params[2], n_clean)

        if self.audio and audio is not None:
            # speech conditions only the noisy tokens, through an ungated residual
            visual = x[:, n_clean:]
            out = self.cross_attention_v2a(self.cross_attention_norm_v2a(visual), audio, frames, audio_lengths, transformer_options=transformer_options)
            x = torch.cat((x[:, :n_clean], visual + out), dim=1)

        out = apply_scale_shift_norm_split(self.feed_forward_norm, x, ff_params, n_clean)
        out = self.feed_forward(out)
        return apply_gate_sum_split(x, out, ff_params[2], n_clean)


class KandinskyS2V(nn.Module):
    """Kandinsky S2V: one sequence [memory | reference | target], the memory being the tail of the previous chunk at 4x, 2x and 1x temporal compression."""

    memory_frames = (24, 4, 2)
    memory_scales = (4, 2, 1)

    def __init__(
        self,
        in_visual_dim=16, n_grid=1, in_text_dim=3584, in_text_dim2=768, in_audio_dim=3584, time_dim=512,
        model_dim=1792, ff_dim=7168, patch_size=(1, 2, 2), num_text_blocks=2, num_audio_blocks=2, num_visual_blocks=32,
        audio_inject_layers=(), axes_dims=(16, 24, 24), rope_scale_factor=(1.0, 2.0, 2.0), ref_rope_t=40, piflow_shift=10.0,
        dtype=None, device=None, operations=None, **kwargs
    ):
        super().__init__()
        head_dim = sum(axes_dims)
        self.dtype = dtype
        self.in_visual_dim = in_visual_dim
        self.n_grid = n_grid
        self.patch_size = patch_size
        self.rope_scale_factor = rope_scale_factor
        self.ref_rope_t = ref_rope_t
        self.piflow_shift = piflow_shift
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}

        self.time_embeddings = TimeEmbeddings(model_dim, time_dim, operation_settings=operation_settings)
        self.text_embeddings = TextEmbeddings(in_text_dim, model_dim, operation_settings=operation_settings)
        self.pooled_text_embeddings = TextEmbeddings(in_text_dim2, time_dim, operation_settings=operation_settings)
        self.audio_embeddings = TextEmbeddings(in_audio_dim, model_dim, operation_settings=operation_settings)
        self.visual_embeddings = VisualEmbeddings(in_visual_dim * math.prod(patch_size), model_dim, patch_size, operation_settings=operation_settings)
        for s in self.memory_scales:
            p = tuple(x * s for x in patch_size)
            setattr(self, "visual_embeddings_proj{}x".format(s), VisualEmbeddings(in_visual_dim * math.prod(p), model_dim, p, operation_settings=operation_settings))
        self.mask_embeddings = operations.Embedding(3, model_dim, device=device, dtype=dtype)

        self.text_transformer_blocks = nn.ModuleList([TransformerEncoderBlock(model_dim, time_dim, ff_dim, head_dim, operation_settings=operation_settings) for _ in range(num_text_blocks)])
        self.audio_transformer_blocks = nn.ModuleList([TransformerAudioEncoderBlock(model_dim, ff_dim, head_dim, operation_settings=operation_settings) for _ in range(num_audio_blocks)])
        self.visual_transformer_blocks = nn.ModuleList(
            [TransformerDecoderBlockS2V(model_dim, time_dim, ff_dim, head_dim, audio=i in audio_inject_layers, operation_settings=operation_settings) for i in range(num_visual_blocks)]
        )
        self.out_layer = OutLayer(model_dim, time_dim, in_visual_dim * n_grid, patch_size, operation_settings=operation_settings)

        self.rope_embedder_3d = EmbedND(dim=head_dim, theta=10000.0, axes_dim=axes_dims)
        self.rope_embedder_1d = EmbedND(dim=head_dim, theta=10000.0, axes_dim=[head_dim])

    def rope_1d(self, pos):
        return self.rope_embedder_1d(pos.reshape(1, -1, 1)).movedim(1, 2)

    def embed(self, embedder, latent, t_start, scale):
        # RoPE positions count patches of the 1x embedder: a coarser embedder's token spans `scale` of them
        x = embedder(latent)
        axes = [torch.arange(n, device=x.device, dtype=torch.float32) * scale for n in x.shape[1:4]]
        axes[0] += t_start
        ids = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        return x.flatten(1, 3), ids

    def forward(self, x, timestep, context, y, audio_embed=None, reference_latent=None, reference_motion=None, transformer_options={}, **kwargs):
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, y, audio_embed=audio_embed, reference_latent=reference_latent, reference_motion=reference_motion, transformer_options=transformer_options, **kwargs)

    def _forward(self, x, timestep, context, y, audio_embed=None, reference_latent=None, reference_motion=None, transformer_options={}, **kwargs):
        B, C, T, H, W = x.shape
        x = comfy.ldm.common_dit.pad_to_patch_size(x, self.patch_size)
        device, dtype = x.device, x.dtype
        mask_embeds = self.mask_embeddings(torch.arange(3, device=device), out_dtype=dtype)

        context = self.text_embeddings(context)
        pooled = self.pooled_text_embeddings(y)
        time_embed = self.time_embeddings(timestep, dtype) + pooled
        time_embed_clean = self.time_embeddings(torch.zeros_like(timestep), dtype) + pooled
        time_embed_split = torch.stack((time_embed_clean, time_embed), dim=1)

        freqs_text = self.rope_1d(torch.arange(context.shape[1], device=device, dtype=torch.float32))
        queue = comfy.model_prefetch.make_prefetch_queue(list(self.text_transformer_blocks), device, transformer_options)
        for block in self.text_transformer_blocks:
            comfy.model_prefetch.prefetch_queue_pop(queue, device, block, malloc_scope="block")
            context = block(context, time_embed, freqs_text, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")

        visual, visual_ids = self.embed(self.visual_embeddings, x, 0, 1)
        frames, h, w = x.shape[2] // self.patch_size[0], x.shape[3] // self.patch_size[1], x.shape[4] // self.patch_size[2]

        audio_lengths = None
        if audio_embed is not None:
            audio_embed = self.audio_embeddings(audio_embed)
            audio_lengths = frame_aligned_lengths(audio_embed.shape[1], frames)
            freqs_audio = self.rope_1d(torch.tensor([i for i, n in enumerate(audio_lengths) for _ in range(n)], device=device, dtype=torch.float32))
            queue = comfy.model_prefetch.make_prefetch_queue(list(self.audio_transformer_blocks), device, transformer_options)
            for block in self.audio_transformer_blocks:
                comfy.model_prefetch.prefetch_queue_pop(queue, device, block, malloc_scope="block")
                audio_embed = block(audio_embed, freqs_audio, transformer_options=transformer_options)
            comfy.model_prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")

        # the first chunk has no previous one: its memory is zeros
        if reference_motion is None:
            reference_motion = x.new_zeros(B, C, sum(self.memory_frames), x.shape[3], x.shape[4])
        tokens, ids = [], []
        start = 0
        for frames_m, s in zip(self.memory_frames, self.memory_scales):
            # cropped to whole patches, as the model was trained; padding would wrap the opposite edge in
            ph, pw = self.patch_size[1] * s, self.patch_size[2] * s
            m = reference_motion[:, :, start:start + frames_m, :reference_motion.shape[3] // ph * ph, :reference_motion.shape[4] // pw * pw]
            m, m_ids = self.embed(getattr(self, "visual_embeddings_proj{}x".format(s)), m, start - sum(self.memory_frames), s)
            tokens.append(m + mask_embeds[2])
            ids.append(m_ids)
            start += frames_m
        if reference_latent is not None:
            ref, ref_ids = self.embed(self.visual_embeddings, comfy.ldm.common_dit.pad_to_patch_size(reference_latent[:, :, :1], self.patch_size), self.ref_rope_t, 1)
            tokens.append(ref + mask_embeds[1])
            ids.append(ref_ids)
        n_clean = sum(t.shape[1] for t in tokens)
        tokens.append(visual + mask_embeds[0])
        ids.append(visual_ids)

        visual = torch.cat(tokens, dim=1)
        del tokens
        ids = torch.cat(ids) / torch.tensor(self.rope_scale_factor, device=device)
        freqs = self.rope_embedder_3d(ids.unsqueeze(0)).movedim(1, 2)

        transformer_options = transformer_options.copy()
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        transformer_options["total_blocks"] = len(self.visual_transformer_blocks)
        transformer_options["block_type"] = "double"
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.visual_transformer_blocks), device, transformer_options)
        for i, block in enumerate(self.visual_transformer_blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return block(args["x"], args["context"], audio_embed, args["time_embed"], args["freqs"], n_clean, frames, audio_lengths, transformer_options=args["transformer_options"])
                visual = blocks_replace[("double_block", i)]({"x": visual, "context": context, "time_embed": time_embed_split, "freqs": freqs, "transformer_options": transformer_options}, {"original_block": block_wrap})["x"]
            else:
                visual = block(visual, context, audio_embed, time_embed_split, freqs, n_clean, frames, audio_lengths, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

        out = self.out_layer(visual[:, n_clean:].reshape(B, frames, h, w, -1), time_embed)[:, :, :T, :H, :W]
        if self.n_grid == 1:
            return out
        return self.piflow_velocity(out.reshape(B, self.n_grid, C, T, H, W), timestep, transformer_options)

    def piflow_velocity(self, grid, timestep, transformer_options):
        # pi-Flow: the heads predict velocities on a grid across a step; integrate their interpolation from this sigma
        # to the next one of the schedule and return the constant velocity that an Euler step turns into the same result
        sigma = float(timestep[0]) / 1000
        sigmas = transformer_options["sample_sigmas"].tolist()
        # Tolerance applies to the current timestep, not the distance to the next step.
        index = min(range(len(sigmas)), key=lambda i: abs(sigmas[i] - sigma), default=None)
        if index is not None and abs(sigmas[index] - sigma) <= 1e-5:
            # Repeated sigmas give Euler zero-length steps before the next distinct target.
            while index + 1 < len(sigmas) and sigmas[index + 1] == sigmas[index]:
                index += 1
            if index + 1 == len(sigmas):
                return grid[:, -1]
            sigma_next = sigmas[index + 1]
        else:
            sigma_next = max((s for s in sigmas if s < sigma), default=None)
            if sigma_next is None:
                return grid[:, -1]
        shift, eps, n = self.piflow_shift, 1e-6, self.n_grid
        raw_src, raw_dst = (s / (shift + (1 - shift) * s) for s in (sigma, sigma_next))
        segment = max(raw_src - raw_dst, eps)
        substeps = max(round((raw_src - raw_dst) * 128), 1)
        grid = grid.float()
        # integrate x - x_src: x drops out of the policy, so the bf16 rounding of the model input does not enter
        delta = torch.zeros_like(grid[:, 0])
        raw_t, sigma_t = raw_src, sigma
        for _ in range(substeps):
            t = min(max((raw_t - raw_dst) / segment, 0.0), 1.0) * (n - 1)
            k = min(int(t), n - 2)
            v = grid[:, k] * (k + 1 - t) + grid[:, k + 1] * (t - k)
            u = (delta + sigma * v) / max(sigma_t, eps)
            raw_t = max(raw_t - (raw_src - raw_dst) / substeps, 0.0)
            sigma_next_t = shift * raw_t / (1 + (shift - 1) * raw_t)
            delta = delta + u * (sigma_next_t - sigma_t)
            sigma_t = sigma_next_t
        return delta / (sigma_next - sigma)
