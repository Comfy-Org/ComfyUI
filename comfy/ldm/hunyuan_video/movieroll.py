import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
from comfy.ldm.flux.layers import add_modulated, modulated_norm, timestep_embedding
from comfy.ldm.flux.math import apply_rope, attention
from comfy.ldm.hunyuan_video.model import HunyuanVideo


FULL_HISTORY_BLOCKS = 6
REBUILD_AT = 18
WINDOW = 5


def _project(x, layer, heads):
    q, k, v = layer.qkv(x).view(x.shape[0], x.shape[1], 3, heads, -1).permute(2, 0, 3, 1, 4)
    q, k = layer.norm(q, k, v)
    return q, k, v


def _residual(x, attn, proj, mlp, norm, mod1, mod2, dims):
    x = add_modulated(x, proj(attn), mod1.gate, dims)
    y = modulated_norm(x, norm, mod2.scale, mod2.shift, dims)
    return add_modulated(x, mlp(y), mod2.gate, dims)


def _block(block, img, txt, vec, dims, pe, past, options):
    img1, img2 = block.img_mod(vec)
    x = modulated_norm(img, block.img_norm1, img1.scale, img1.shift, dims)
    q, k, v = _project(x, block.img_attn, block.num_heads)
    del x
    q, k = apply_rope(q, k, pe)
    attn_opts = dict(pe=None, transformer_options=options, preferred_attention=block.comfy_attention)

    if txt is not None:
        txt1, txt2 = block.txt_mod(vec[:, :1])
        x = modulated_norm(txt, block.txt_norm1, txt1.scale, txt1.shift)
        tq, tk, tv = _project(x, block.txt_attn, block.num_heads)
        del x
        k = torch.cat((k, tk), dim=2)
        v = torch.cat((v, tv), dim=2)
        # Only image queries can see completed chunks.
        text_out = attention(tq, k, v, **attn_opts)
        txt = _residual(txt, text_out, block.txt_attn.proj, block.txt_mlp, block.txt_norm2, txt1, txt2, None)
        del tq, tk, tv, text_out

    # Keep fixed-size chunks in the cache. Retaining progressively larger concatenations
    # fragments VRAM long before the first history rebuild.
    kv = None
    if txt is None:
        kv = (k.contiguous(), v.clone(memory_format=torch.contiguous_format))
    if past:
        k = torch.cat([key for key, _ in past] + [k], dim=2)
        v = torch.cat([value for _, value in past] + [v], dim=2)
    out = attention(q, k, v, **attn_opts)
    del q, k, v
    img = _residual(img, out, block.img_attn.proj, block.img_mlp, block.img_norm2, img1, img2, dims)
    return img, txt, kv


class MovieRoll(HunyuanVideo):
    def _forward(self, x, timestep, context, y, txt_byt5, clip_fea, guidance, attention_mask,
                 guiding_frame_index, ref_latent, disable_time_r, control, transformer_options,
                 history=None, chunk_lengths=None, **kwargs):
        if history is None:
            raise ValueError("Use the MovieRoll Distilled T2V node for MovieRoll checkpoints.")

        b, _, frames, h, w = x.shape
        img = self.img_in(torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 0, 0, 33)))
        vec = self.time_in(timestep_embedding(timestep, 256, time_factor=1.0).to(img.dtype)).unsqueeze(0)
        txt = None
        dims = None
        if context is not None:
            cond_type = comfy.ops.cast_to_input(self.cond_type_embedding.weight, img, copy=False)
            txt = self.txt_in(context, timestep[:1], None, transformer_options=transformer_options) + cond_type[0]
            if txt_byt5 is not None:
                txt = torch.cat((self.byt5_in(txt_byt5) + cond_type[1], txt), dim=1)
            dims = []
            start = 0
            for i, length in enumerate(chunk_lengths):
                end = start + length * h * w
                dims.append((start, end, i))
                start = end

        ids = self.img_ids(x)
        options = transformer_options.copy()
        options.update(block_type="double", total_blocks=len(self.double_blocks))
        queue = comfy.model_prefetch.make_prefetch_queue(list(self.double_blocks), x.device, options)
        for i, block in enumerate(self.double_blocks):
            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, block, img.dtype)
            options["block_index"] = i
            past = history[i]
            if txt is None and i >= FULL_HISTORY_BLOCKS:
                # A clean write replaces the recent chunk. It attends to the sink and itself.
                del past[1:]
            if i in (0, FULL_HISTORY_BLOCKS):
                # Cached keys never move within a tier. Rebuilds rotate them again from zero.
                offset = sum(k.shape[2] for k, _ in past) // (h * w)
                positions = ids.clone()
                positions[:, :, 0] += offset
                pe = self.pe_embedder(positions)
            img, txt, kv = _block(block, img, txt, vec, dims, pe, past, options)
            if kv is not None:
                past.append(kv)
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None)

        if txt is not None:
            img = self.final_layer(img, vec, modulation_dims=dims)
            return img.view(b, frames, h, w, self.out_channels).movedim(-1, 1)


@torch.no_grad()
def rollout(dit, context, byt5, shape, sigmas, seed, options, progress):
    batch, channels, frames, h, w = shape
    device, dtype = context.device, context.dtype
    generator = torch.Generator(device="cpu").manual_seed(seed)
    chunks = (frames - 1) // 4
    history = [[] for _ in dit.double_blocks]
    cached = 0
    finished = []
    lengths = []
    window = None
    zero = sigmas.new_zeros(1)
    for r in range(chunks + WINDOW - 1):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if len(lengths) == WINDOW:
            n = lengths.pop(0)
            clean, window = window.split([n, window.shape[2] - n], dim=2)
            finished.append(clean.to(device="cpu", copy=True))
            if cached >= REBUILD_AT:
                # Replaying the selected chunks in order implements block-causal recomputation.
                selected = [finished[0], finished[(len(finished) - 1) // 2], *finished[-3:]]
                history = [[] for _ in dit.double_blocks]
                cached = 0
            else:
                selected = finished[-1:]
            clean = torch.cat(selected, dim=2) if len(selected) > 1 else selected[0]
            noise = torch.randn(clean.shape, dtype=clean.dtype, generator=generator)
            noised = (0.85 * clean + 0.15 * noise).to(device=device, dtype=dtype)
            for chunk in noised.split([c.shape[2] for c in selected], dim=2):
                comfy.model_management.throw_exception_if_processing_interrupted()
                dit(chunk, zero, None, history=history, transformer_options=options)
                cached += 1

        # Four extra noisy chunks keep the last requested chunks on the same trajectory.
        length = 5 if r == 0 or chunks == 1 else 4
        lengths.append(length)
        noise = torch.randn((batch, channels, length, h, w), generator=generator, dtype=dtype).to(device)
        window = noise if window is None else torch.cat((window, noise), dim=2)
        levels = sigmas[:len(lengths) + 1].flip(0)
        velocity = dit(window.to(dtype), levels[1:] * 1000, context, txt_byt5=byt5,
                       history=history, chunk_lengths=lengths, transformer_options=options)
        window = window.float()
        start = 0
        for i, n in enumerate(lengths):
            window[:, :, start:start + n].addcmul_(velocity[:, :, start:start + n].float(), levels[i] - levels[i + 1])
            start += n
        del velocity
        progress.update(1)
    finished.append(window[:, :, :lengths[0]].cpu())
    return torch.cat(finished, dim=2)
