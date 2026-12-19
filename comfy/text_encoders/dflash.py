# DFlash2 model math adapted from DFlash, Copyright (c) 2026 Z Lab.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json

import torch
from torch import nn
from torch.nn import functional as F

import comfy.model_prefetch
import comfy.ops
import comfy_kitchen
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from .llama import MLP, RMSNorm, apply_rope, get_graph_owner, precompute_freqs_cis, rope_matrix


class DynamicConv(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.group_size = config.dflash_config["conv_group_size"]
        self.kernel_size = config.dflash_config["conv_kernel_size"]
        self.base_kernel = nn.Parameter(torch.empty(2, self.kernel_size, config.hidden_size, device=device, dtype=dtype))
        self.kernel_projection = ops.Linear(config.hidden_size, 2 * self.kernel_size * config.hidden_size // self.group_size, bias=False, device=device, dtype=dtype)

    def convolve(self, x, dynamic, side):
        blocks = x.unflatten(-1, (-1, self.group_size))
        base = comfy.ops.cast_to_input(self.base_kernel, x)[side].unflatten(-1, (-1, self.group_size))
        out = torch.zeros_like(blocks)
        for offset in range(self.kernel_size):
            values = blocks if offset == 0 else F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            out = out + base[offset] * values
            out = torch.addcmul(out, dynamic[:, :, offset, :, None], values)
        return out.flatten(-2)

    def prepare(self, x):
        kernels = self.kernel_projection(x).unflatten(-1, (2, self.kernel_size, x.shape[-1] // self.group_size))
        return self.convolve(x, kernels[:, :, 0], 0), kernels[:, :, 1]


class DraftAttention(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        for name, heads in (("q_proj", self.heads), ("k_proj", self.kv_heads), ("v_proj", self.kv_heads)):
            setattr(self, name, ops.Linear(config.hidden_size, heads * self.head_dim, bias=False, device=device, dtype=dtype))
        self.o_proj = ops.Linear(self.heads * self.head_dim, config.hidden_size, bias=False, device=device, dtype=dtype)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.comfy_attention = ComfyAttention()

    def forward(self, x, context, context_rope, block_rope, slots, cache, mask, attention):
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.heads, self.head_dim))).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).unflatten(-1, (self.kv_heads, self.head_dim))).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        q, k = apply_rope(q, k, block_rope)
        kc = self.k_norm(self.k_proj(context).unflatten(-1, (self.kv_heads, self.head_dim))).transpose(1, 2)
        vc = self.v_proj(context).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        kc = comfy_kitchen.apply_rope_split_half1(kc, context_rope)
        cache[0].index_copy_(2, slots, kc)
        cache[1].index_copy_(2, slots, vc)
        k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
        q, k, v = map(AttentionTensorContainer, (q, k, v))
        out = attention(q, k, v, self.heads, mask=mask, skip_reshape=True,
                        enable_gqa=self.heads != self.kv_heads, preferred_attention=self.comfy_attention)
        return self.o_proj(out)


class DraftBlock(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.self_attn = DraftAttention(config, device, dtype, ops)
        self.mlp = MLP(config, device=device, dtype=dtype, ops=ops)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.attention_conv = DynamicConv(config, device, dtype, ops)
        self.mlp_conv = DynamicConv(config, device, dtype, ops)

    def forward(self, x, context, context_rope, block_rope, slots, cache, mask, attention):
        h, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        h = self.self_attn(h, context, context_rope, block_rope, slots, cache, mask, attention)
        x.add_(self.attention_conv.convolve(h, kernel, 1))
        h, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        x.add_(self.mlp_conv.convolve(self.mlp(h), kernel, 1))


class CandidateSelector(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        rank = config.dflash_config["selector_rank"]
        self.top_k = config.dflash_config["selector_top_k"]
        self.hidden_projection = ops.Linear(config.hidden_size, rank, bias=False, device=device, dtype=dtype)
        self.predecessor_codebook = ops.Embedding(config.vocab_size, rank, device=device, dtype=dtype)
        self.successor_codebook = ops.Embedding(config.vocab_size, rank, device=device, dtype=dtype)

    def forward(self, hidden, logits, anchor):
        unary, candidates = logits.topk(self.top_k, dim=-1, sorted=False)
        hidden = self.hidden_projection(hidden)
        successor = self.successor_codebook(candidates)
        path = []
        predecessor = anchor[:, 0]
        for i in range(hidden.shape[1]):
            query = self.predecessor_codebook(predecessor) * hidden[:, i]
            scores = unary[:, i] + torch.bmm(successor[:, i], query.unsqueeze(-1)).squeeze(-1)
            predecessor = candidates[:, i].gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
            path.append(predecessor)
        return torch.stack(path, dim=1)


class DFlash(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.config = config
        self.target_layers = [i + 1 for i in config.dflash_config["target_layer_ids"]]
        self.mask_token_id = config.dflash_config["mask_token_id"]
        self.window = config.sliding_window
        self.fc = ops.Linear(config.hidden_size * len(self.target_layers), config.hidden_size, bias=False, device=device, dtype=dtype)
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.layers = nn.ModuleList([DraftBlock(config, device, dtype, ops) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.candidate_selector = CandidateSelector(config, device, dtype, ops)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.pop(prefix + "config", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "config"] = torch.tensor(list(json.dumps(vars(self.config)).encode()), dtype=torch.uint8)

    def init_cache(self, batch, device, dtype, block_size=8):
        # Extra slots let padded context writes leave the visible prefix intact.
        shape = (2, batch, self.config.num_key_value_heads, self.window + block_size, self.config.head_dim)
        return [torch.zeros(shape, device=device, dtype=dtype) for _ in self.layers]

    def forward(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
        device = x.device
        block_size = x.shape[1]
        capacity = self.window + block_size
        positions = torch.tensor([pos - context_length, pos], device=device)
        context_rope = torch.empty((1, 1, context.shape[1], self.config.head_dim // 2, 2, 2), device=device, dtype=torch.float32)
        block_rope = torch.empty((1, 1, block_size, self.config.head_dim // 2, 2, 2), device=device, dtype=torch.float32)
        slots = torch.empty(context.shape[1], device=device, dtype=torch.long)
        mask = torch.empty((block_size, capacity + block_size), device=device, dtype=x.dtype)
        tokens = torch.empty((x.shape[0], block_size - 1), device=device, dtype=torch.long)
        attention = optimized_attention_for_device(device, mask=True, small_input=True)
        queue = comfy.model_prefetch.make_prefetch_queue(
            [[self.fc, self.hidden_norm], *self.layers, [head, self.norm, self.candidate_selector]], device,
            {"prefetch_dynamic_vbars": True})
        projected = torch.empty((*context.shape[:-1], self.config.hidden_size), device=device, dtype=x.dtype)

        def project():
            context_pos = torch.arange(context.shape[1], device=device).unsqueeze(0) + positions[0]
            block_pos = torch.arange(block_size, device=device).unsqueeze(0) + positions[1]
            context_rope.copy_(rope_matrix(precompute_freqs_cis(self.config.head_dim, context_pos, self.config.rope_parameters["rope_theta"], device=device)))
            block_rope.copy_(rope_matrix(precompute_freqs_cis(self.config.head_dim, block_pos, self.config.rope_parameters["rope_theta"], device=device)))
            slots.copy_(context_pos[0].remainder(capacity))
            prefix_pos = positions[1] - 1 - (positions[1] - 1 - torch.arange(capacity, device=device)).remainder(capacity)
            keys = torch.cat((prefix_pos, block_pos[0]))
            visible = (keys >= 0) & ((block_pos[0, :, None] - keys).abs() < self.window)
            mask.zero_().masked_fill_(~visible, float("-inf"))
            projected.copy_(self.hidden_norm(self.fc(context)))

        comfy.model_prefetch.prefetch_queue_pop(queue, device, get_graph_owner(self.fc, graph_owners), x.dtype, core=project, enable_graph=enable_graph, malloc_scope="draft")
        for layer, kv in zip(self.layers, cache):
            def core():
                layer(x, projected, context_rope, block_rope, slots, kv, mask, attention)
            comfy.model_prefetch.prefetch_queue_pop(queue, device, get_graph_owner(layer, graph_owners), x.dtype, core=core, enable_graph=enable_graph, malloc_scope="draft")
        def select():
            hidden = self.norm(x)[:, 1:]
            with comfy.ops.CastBiasWeightContext(head, hidden, offloadable=True) as (weight, _bias):
                logits = F.linear(hidden, weight)
            tokens.copy_(self.candidate_selector(hidden, logits, anchor))

        comfy.model_prefetch.prefetch_queue_pop(queue, device, get_graph_owner(head, graph_owners), x.dtype, core=select, enable_graph=enable_graph, malloc_scope="draft")
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="draft")
        return tokens
