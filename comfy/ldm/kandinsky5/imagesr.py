import torch
from torch import nn

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
from comfy.ldm.common_dit import pad_to_patch_size
from comfy.ldm.flux.layers import EmbedND
from comfy.ldm.flux.math import apply_rope1
from .model import (
    FeedForward,
    OutLayer,
    SelfAttention,
    VisualEmbeddings,
    apply_gate_sum,
    apply_scale_shift_norm,
    get_shift_scale_gate,
)


CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
# The published tables also contain two timesteps from the first x1 preset.
BAKED_TIMESTEPS = tuple(sorted({0.01, 0.02}.union(*CREATIVITY_TIMESTEPS.values())))
PATCH_SIZE = (1, 2, 2)


def _table_rows(table, index, device):
    rows = table[index:index + 1] if isinstance(index, int) else table.index_select(0, index.to(table.device))
    return comfy.model_management.cast_to(rows, device=device)


class ImageSRSelfAttention(SelfAttention):
    def _compute_qk(self, x, freqs, proj_fn, norm_fn):
        qk = proj_fn(x).view(*x.shape[:-1], self.num_heads, self.head_dim)
        return apply_rope1(norm_fn(qk.float()).to(qk.dtype), freqs)


class ImageSRBlock(nn.Module):
    def __init__(self, model_dim, ff_dim, head_dim, operation_settings):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = ImageSRSelfAttention(model_dim, head_dim, operation_settings)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings)
        device = operation_settings["device"]
        self.register_buffer("visual_modulation_table", torch.empty(len(BAKED_TIMESTEPS), 6 * model_dim, dtype=torch.bfloat16, device=device))
        self.register_buffer("xattn_bias_table", torch.empty(len(BAKED_TIMESTEPS), model_dim, dtype=torch.float32, device=device))

    def forward(self, x, freqs, timestep_index, transformer_options):
        modulation = _table_rows(self.visual_modulation_table, timestep_index, x.device).float()
        attention_params, ff_params = modulation.chunk(2, dim=-1)

        shift, scale, gate = get_shift_scale_gate(attention_params)
        residual = apply_scale_shift_norm(self.self_attention_norm, x.float(), scale, shift).to(x.dtype)
        residual = self.self_attention(residual, freqs, transformer_options=transformer_options)
        x = apply_gate_sum(x.float(), residual.float(), gate).to(x.dtype)
        bias = _table_rows(self.xattn_bias_table, timestep_index, x.device)
        x = (x.float() + bias.unsqueeze(1)).to(x.dtype)

        shift, scale, gate = get_shift_scale_gate(ff_params)
        residual = apply_scale_shift_norm(self.feed_forward_norm, x.float(), scale, shift).to(x.dtype)
        residual = self.feed_forward(residual)
        return apply_gate_sum(x.float(), residual.float(), gate).to(x.dtype)


class ImageSROutLayer(OutLayer):
    def forward(self, x, time_embed):
        shift, scale = self.modulation.out_layer(self.modulation.activation(time_embed).to(x.dtype)).float().chunk(2, dim=-1)
        batch, height, width, _ = x.shape
        x = apply_scale_shift_norm(self.norm, x.float(), scale[:, None, None], shift[:, None, None]).to(x.dtype)
        x = self.out_layer(x).reshape(batch, height, width, -1, 2, 2)
        return x.permute(0, 3, 1, 4, 2, 5).reshape(batch, -1, height * 2, width * 2)


class KandinskyImageSR(nn.Module):
    def __init__(self, model_dim, ff_dim, time_dim, num_visual_blocks, dtype=None, device=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        operation_settings = {"operations": operations, "dtype": dtype, "device": device}
        self.visual_embeddings = VisualEmbeddings(64, model_dim, PATCH_SIZE, operation_settings)
        self.rope = EmbedND(128, 10000, (32, 48, 48))
        self.visual_transformer_blocks = nn.ModuleList(
            ImageSRBlock(model_dim, ff_dim, 128, operation_settings) for _ in range(num_visual_blocks)
        )
        self.out_layer = ImageSROutLayer(model_dim, time_dim, 16, PATCH_SIZE, operation_settings)
        self.register_buffer("time_embed_table", torch.empty(len(BAKED_TIMESTEPS), time_dim, dtype=torch.float32, device=device))
        self.register_load_state_dict_post_hook(self._check_missing_weights)

    @staticmethod
    def _check_missing_weights(module, incompatible_keys):
        missing = list(incompatible_keys.missing_keys)
        # Mixed-precision layers leave weight unset on a missing checkpoint entry.
        missing.extend(
            name + ".weight" for name, layer in module.named_modules()
            if isinstance(layer, comfy.ops.MixedPrecisionOp) and layer.weight is None
        )
        if missing:
            raise RuntimeError("Incomplete Kandinsky ImageSR checkpoint. Missing: " + ", ".join(missing))

    def forward(self, x, timestep, timestep_index=None, transformer_options={}, **kwargs):
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward, self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options),
        ).execute(x, timestep, timestep_index, transformer_options)

    def _forward(self, x, timestep, timestep_index, transformer_options):
        height, width = x.shape[-2:]
        if timestep_index is None:
            available = torch.tensor(BAKED_TIMESTEPS, device=x.device, dtype=torch.float32)
            distance, timestep_index = (timestep[:, None] / 1000.0 - available).abs().min(dim=1)
            if not (distance <= 1e-4).all():
                raise ValueError("Kandinsky ImageSR only supports its baked timesteps. Use the Kandinsky ImageSR node.")
        time_embed = _table_rows(self.time_embed_table, timestep_index, x.device)
        x = pad_to_patch_size(x.unsqueeze(2), PATCH_SIZE)
        x = self.visual_embeddings(x).squeeze(1)
        batch, token_height, token_width, channels = x.shape
        x = x.flatten(1, 2)
        positions = torch.arange(token_height * token_width, device=x.device)
        ids = torch.stack((torch.zeros_like(positions), positions // token_width, positions % token_width), dim=-1)
        freqs = self.rope(ids.unsqueeze(0)).movedim(1, 2)

        blocks = self.visual_transformer_blocks
        transformer_options["total_blocks"] = len(blocks)
        transformer_options["block_type"] = "double"
        prefetch = comfy.model_prefetch.make_prefetch_queue(list(blocks), x.device, transformer_options)
        with comfy.model_prefetch.malloc_graph_scope(x.device):
            for i, block in enumerate(blocks):
                comfy.model_prefetch.prefetch_queue_pop(prefetch, x.device, block, x.dtype, malloc_scope="block")
                transformer_options["block_index"] = i
                # Keep the token storage outside the per-block allocation graph.
                x.copy_(block(x, freqs, timestep_index, transformer_options))
            comfy.model_prefetch.prefetch_queue_pop(prefetch, x.device, None, malloc_scope="block")

        x = self.out_layer(x.reshape(batch, token_height, token_width, channels), time_embed)
        return x[:, :, :height, :width]
