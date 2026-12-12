import torch
from torch import nn

import comfy.model_prefetch as prefetch
import comfy.ops
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention
from comfy.ldm.modules.diffusionmodules.util import timestep_embedding
from comfy.text_encoders.llama import RMSNorm, precompute_freqs_cis, rope_matrix
from comfy.text_encoders.qwen35 import Qwen35Config, Qwen35TransformerBlock


def rotary_positions(length, device):
    return rope_matrix(precompute_freqs_cis(64, torch.arange(length, device=device)[None], 10000000, device=device))


class RefinerBlock(Qwen35TransformerBlock):
    def __init__(self, config, index, device, dtype, ops):
        super().__init__(config, index, device, dtype, ops)
        self.refiner_key = nn.Parameter(torch.empty(16, config.hidden_size, device=device, dtype=dtype))
        self.refiner_value = nn.Parameter(torch.empty_like(self.refiner_key))
        self.refiner_scale = nn.Parameter(torch.empty((), device=device, dtype=torch.float32))
        self.comfy_attention = ComfyAttention()

    def forward(self, x, freqs, audio_start, reverse):
        h = self.input_layernorm(x)
        if self.layer_type == "linear_attention":
            mixer = self.linear_attn
            scan = h.flip([1]) if reverse else h
            h, _ = mixer(scan)
            proj = mixer.combined_qkvz.forward(scan)
            proj = mixer.in_proj_qkv(scan) if proj is NotImplemented else proj[..., :2 * mixer.key_dim + mixer.value_dim]
            proj = proj.transpose(1, 2)
            q = torch.nn.functional.silu(mixer.conv1d(proj)[:, :mixer.key_dim, :scan.shape[1]])
            q = q.transpose(1, 2).reshape(*scan.shape[:2], mixer.num_key_heads, mixer.key_head_dim)
            if reverse:
                h, q = h.flip([1]), q.flip([1])
        else:
            def attend(query, key, value, *args, **kwargs):
                nonlocal q
                q = query.peek().transpose(1, 2)
                return optimized_attention(query, key, value, *args, **kwargs)
            h, _ = self.self_attn(h, freqs_cis=freqs, optimized_attention=attend)
        q = q[:, audio_start:].transpose(1, 2).contiguous()
        batch, heads, _, width = q.shape

        def bank(weight):
            return comfy.ops.cast_to_input(weight, q, copy=False).view(16, heads, width).transpose(0, 1).expand(batch, -1, -1, -1)

        key, value = bank(self.refiner_key), bank(self.refiner_value)
        q, key, value = map(AttentionTensorContainer, (q, key, value))
        update = optimized_attention(q, key, value, heads, skip_reshape=True, preferred_attention=self.comfy_attention)
        h[:, audio_start:] += update * comfy.ops.cast_to_input(self.refiner_scale, update, copy=False)
        x = x + h
        return x + self.mlp(x, norm=self.post_attention_layernorm)


class AceMusicFlashDiT(nn.Module):
    def __init__(self, device=None, dtype=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        opt = dict(device=device, dtype=dtype)
        self.target_proj = operations.Linear(128, 2048, **opt)
        self.src_proj = operations.Linear(128, 2048, **opt)
        self.proj_in = operations.Linear(8192, 2048, **opt)
        self.proj_out = operations.Linear(2048, 2048, **opt)
        self.prompt_proj = operations.Linear(1024, 2048, **opt)
        self.lyric_proj = operations.Linear(1024, 2048, **opt)
        self.flow_head = operations.Linear(2048, 128, **opt)
        self.t_embed = nn.Module()
        self.t_embed.mlp = nn.Sequential(operations.Linear(256, 2048, **opt), nn.SiLU(), operations.Linear(2048, 2048, **opt))
        self.embeddings = nn.Module()
        self.embeddings.time_embed = operations.Embedding(4096, 2048, **opt)
        self.embeddings.mask_embed = operations.Embedding(2, 2048, **opt)
        self.embeddings.hk_music_token_embed = operations.Embedding(32768, 512, **opt)
        self.embeddings.hk_music_token_pair_proj = operations.Linear(512, 2048, bias=False, **opt)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, 2048, **opt))
        self.register_buffer("silence_latents", torch.empty(1, 10000, 128, device=device, dtype=torch.float32))
        config = Qwen35Config()
        self.layers = nn.ModuleList((RefinerBlock if i >= 18 else Qwen35TransformerBlock)(config, i, device, dtype, operations)
                                    for i in range(config.num_hidden_layers))
        self.final_norm = RMSNorm(2048, config.rms_norm_eps, add=True, **opt)

    def prepare(self, prompt, lyrics, codes, frames):
        # Full-context recipe pads an odd song with its next silence latent and last code.
        pos = torch.arange(frames + frames % 2, device=codes.device)
        source = self.silence_latents.to(device=prompt.device)[:, pos % self.silence_latents.shape[1]].to(prompt.dtype)
        emb = self.embeddings
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(4095), 0)
        fixed = torch.cat((self.src_proj(source), emb.mask_embed((pos < frames).long(), out_dtype=prompt.dtype)[None],
                           emb.time_embed(marks, out_dtype=prompt.dtype)[None]), dim=-1)
        music = emb.hk_music_token_pair_proj(emb.hk_music_token_embed(codes[:, pos.clamp_max(codes.shape[1] - 1)], out_dtype=prompt.dtype))
        text = torch.cat((self.prompt_proj(prompt), self.lyric_proj(lyrics),
                          comfy.ops.cast_to_input(self.vocal_ref_encoder.null_token, prompt, copy=False).expand(prompt.shape[0], -1, -1)), dim=1)
        return text, fixed, music

    def forward(self, x, timestep, context, fixed, music, transformer_options={}, **kwargs):
        audio = x.transpose(1, 2)
        if audio.shape[1] % 2:
            tail = self.silence_latents[:, audio.shape[1] % self.silence_latents.shape[1]:][:, :1]
            audio = torch.cat((audio, comfy.ops.cast_to_input(tail, audio, copy=False).expand(x.shape[0], -1, -1)), dim=1)
        audio = self.proj_in(torch.cat((self.target_proj(audio), fixed), dim=-1)) + music
        time = self.t_embed.mlp(timestep_embedding(timestep, 256).to(x.dtype))
        h = torch.cat((context, time[:, None], audio), dim=1)
        audio_start = context.shape[1] + 1
        freqs = rotary_positions(h.shape[1], x.device)
        queue = prefetch.make_prefetch_queue(list(self.layers), x.device, transformer_options)
        with prefetch.malloc_graph_scope(x.device):
            for i, layer in enumerate(self.layers):
                reverse = i % 4 == 1
                prefetch.prefetch_queue_pop(queue, x.device, layer, h.dtype, malloc_scope="block")
                if i >= 18:
                    h.copy_(layer(h, freqs, audio_start, reverse))
                elif reverse:
                    h.copy_(layer(h.flip([1]), freqs_cis=freqs, optimized_attention=optimized_attention)[0].flip([1]))
                else:
                    layer(h, freqs_cis=freqs, optimized_attention=optimized_attention)
            prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope="block")
        return self.flow_head(self.proj_out(self.final_norm(h[:, audio_start:audio_start + x.shape[-1]]))).transpose(1, 2)
