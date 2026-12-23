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

import contextlib
import json

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.utils
import comfy_kitchen
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from .llama import MLP, RMSNorm, SPEC_ROWS, VerifyTree, apply_penalty, apply_rope, generate_dtype, get_graph_owner, penalty_active, precompute_freqs_cis, rope_matrix
from .token_stream import report_generated_tokens


DFLASH_MODES = ("dflash8", "dflash16", "dflash auto")


def resolve_generation_mode(mode, has_mtp, has_dflash):
    return "dflash auto" if mode is True and not has_mtp and has_dflash else mode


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


def folded_attention_ok(q, k, comfy_attention):
    """Whether small-query GQA attention should fold the query groups into rows (CUDA half precision)."""
    heads, kv_heads = q.shape[1], k.shape[1]
    return (
        q.device.type == "cuda"
        and q.dtype in (torch.bfloat16, torch.float16)
        and comfy_attention.method is None
        and heads > kv_heads
        and heads % kv_heads == 0
        and q.shape[2] * heads * k.shape[2] <= (1 << 22)
    )


def gqa_folded_attention(q, k, v, mask):
    """Attention for q [B, H, S, D] over k/v [B, Hk, T, D] with an additive mask broadcastable to [S, T].

    The H/Hk query groups of each KV head become rows of one matmul, so K and V are read once per
    KV head instead of once per query head and the mask is broadcast rather than expanded.
    Shapes are static, so it is CUDA-graph safe. Returns [B, S, H*D].
    """
    batch, heads, length, head_dim = q.shape
    kv_heads, cap = k.shape[1], k.shape[2]
    groups = heads // kv_heads
    scores = torch.matmul((q * head_dim ** -0.5).reshape(batch, kv_heads, groups * length, head_dim), k.transpose(-1, -2))
    scores = scores.view(batch, kv_heads, groups, length, cap)
    if mask is not None:
        scores = scores + mask.view(1, 1, 1, length, cap)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
    out = torch.matmul(probs.view(batch, kv_heads, groups * length, cap), v)
    return out.view(batch, kv_heads, groups, length, head_dim).permute(0, 3, 1, 2, 4).reshape(batch, length, heads * head_dim)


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
        if folded_attention_ok(q, k, self.comfy_attention):
            return self.o_proj(gqa_folded_attention(q, k, v, mask))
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

    @staticmethod
    def _embed_codebook(codebook, indices, dtype):
        out = codebook(indices, out_dtype=dtype)
        return out.to(dtype) if out.dtype != dtype else out

    def forward(self, hidden, logits, anchor):
        unary, candidates = logits.topk(self.top_k, dim=-1, sorted=False)
        hidden = self.hidden_projection(hidden)
        dtype = hidden.dtype
        unary = unary.to(dtype)
        successor = self._embed_codebook(self.successor_codebook, candidates, dtype)
        path = []
        predecessor = anchor[:, 0]
        for i in range(hidden.shape[1]):
            query = self._embed_codebook(self.predecessor_codebook, predecessor, dtype) * hidden[:, i]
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

    def init_scratch_buffers(self, batch, device, dtype, block_size=8):
        """Allocate persistent per-width scratch buffers outside malloc_graph so width switches cannot alias."""
        capacity = self.window + block_size
        half_dim = self.config.head_dim // 2
        return (
            torch.zeros(2, device=device, dtype=torch.long),
            torch.empty((1, 1, block_size, half_dim, 2, 2), device=device, dtype=torch.float32),
            torch.empty((1, 1, block_size, half_dim, 2, 2), device=device, dtype=torch.float32),
            torch.empty(block_size, device=device, dtype=torch.long),
            torch.empty((block_size, capacity + block_size), device=device, dtype=dtype),
            torch.empty((batch, block_size - 1), device=device, dtype=torch.long),
            torch.empty((batch, block_size, self.config.hidden_size), device=device, dtype=dtype),
            torch.arange(block_size, device=device, dtype=torch.long).unsqueeze(0),
            torch.arange(capacity, device=device, dtype=torch.long),
        )

    def forward(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None, buffers=None):
        device = x.device
        block_size = x.shape[1]
        capacity = self.window + block_size
        if buffers is not None and context.shape[1] == block_size:
            positions, context_rope, block_rope, slots, mask, tokens, projected, row_offsets, slot_arange = buffers
            positions[0] = pos - context_length
            positions[1] = pos
        else:
            positions = torch.tensor([pos - context_length, pos], device=device)
            context_rope = torch.empty((1, 1, context.shape[1], self.config.head_dim // 2, 2, 2), device=device, dtype=torch.float32)
            block_rope = torch.empty((1, 1, block_size, self.config.head_dim // 2, 2, 2), device=device, dtype=torch.float32)
            slots = torch.empty(context.shape[1], device=device, dtype=torch.long)
            mask = torch.empty((block_size, capacity + block_size), device=device, dtype=x.dtype)
            tokens = torch.empty((x.shape[0], block_size - 1), device=device, dtype=torch.long)
            projected = torch.empty((*context.shape[:-1], self.config.hidden_size), device=device, dtype=x.dtype)
            row_offsets = None
            slot_arange = None
        attention = optimized_attention_for_device(device, mask=True, small_input=True)
        queue = comfy.model_prefetch.make_prefetch_queue(
            [[self.fc, self.hidden_norm], *self.layers, [head, self.norm, self.candidate_selector]], device,
            {"prefetch_dynamic_vbars": True})

        def project():
            ctx_arange = row_offsets if row_offsets is not None else torch.arange(context.shape[1], device=device).unsqueeze(0)
            blk_arange = row_offsets if row_offsets is not None else torch.arange(block_size, device=device).unsqueeze(0)
            cap_arange = slot_arange if slot_arange is not None else torch.arange(capacity, device=device)
            context_pos = ctx_arange + positions[0]
            block_pos = blk_arange + positions[1]
            context_rope.copy_(rope_matrix(precompute_freqs_cis(self.config.head_dim, context_pos, self.config.rope_parameters["rope_theta"], device=device)))
            block_rope.copy_(rope_matrix(precompute_freqs_cis(self.config.head_dim, block_pos, self.config.rope_parameters["rope_theta"], device=device)))
            slots.copy_(context_pos[0].remainder(capacity))
            prefix_pos = positions[1] - 1 - (positions[1] - 1 - cap_arange).remainder(capacity)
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


def _next_dflash_width(capacity, depth_hits, remaining, visited_m16, enable_graph, context_length):
    """Decide whether DFlash auto should switch verify width (8 <-> 16) and reset the hit window."""
    if remaining <= 0:
        return capacity, False
    can_promote = visited_m16 or not enable_graph or remaining >= 256
    if capacity == 8 and len(depth_hits) >= 4 and sum(n >= 8 for n in depth_hits[-4:]) >= 3 and can_promote:
        return 16, True
    if len(depth_hits) == 16:
        full = sum(n >= 8 for n in depth_hits)
        if capacity == 8 and full >= 3 and can_promote:
            return 16, True
        if capacity == 16 and context_length <= 8 and (full <= 1 or sum(depth_hits) / 16 < 4.5):
            return 8, True
        return capacity, True
    return capacity, False


def _embed_tokens(embed, tokens, dtype):
    if (hasattr(embed, "_v") and embed.weight_lowvram_function is None
            and len(embed.weight_function) == 0 and comfy.ops.vbar_above_watermark(embed)):
        return embed.host_rows(tokens, out_dtype=dtype)
    return embed(tokens).to(dtype)


def generate_dflash(model, drafter, embeds, max_length, stop_tokens, mode, *, sampling=None,
                    position_ids=None, initial_tokens=(), execution_dtype=None, repetition_penalty=1.0,
                    presence_penalty=0.0, model_state=None, enable_graph=False):
    if max_length <= 0:
        return []
    device = embeds.device
    cfg = model.model.config
    if stop_tokens is None:
        stop_tokens = cfg.stop_tokens
    dtype = execution_dtype if execution_dtype is not None else generate_dtype(device)
    embeds = embeds.to(dtype)
    if embeds.ndim == 2:
        embeds = embeds.unsqueeze(0)
    capacity = 16 if mode == "dflash16" else 8
    depth_adaptive = mode == "dflash auto" and SPEC_ROWS >= 16
    verify_widths = (8, 16) if depth_adaptive else (capacity,)
    max_rows = max(verify_widths)
    state = model_state.metadata
    past_length = state.get("length", 0)
    cap = model.cache_capacity(past_length + embeds.shape[1] + max_length + max_rows - 1, state)
    generator = torch.Generator(device=device).manual_seed(sampling["seed"]) if sampling is not None else None
    cache = model.init_kv_cache(embeds.shape[0], cap, device, dtype).load(model_state, device)
    model.restore_generation_state(state, cache, generator)
    pkv = cache.caches
    head = model.model.lm_head if hasattr(model.model, "lm_head") else model.model.embed_tokens
    embed = model.model.embed_tokens
    penalized = penalty_active(repetition_penalty, presence_penalty)
    rope_offset = 0 if position_ids is None else int(position_ids[:, -1].max()) + 1 - past_length - embeds.shape[1]
    ftab = rope_matrix(model.model.compute_freqs_cis(
        torch.arange(rope_offset, cap + rope_offset, device=device, dtype=torch.float).unsqueeze(0), device))

    def freqs_at(position, rows=1):
        return ftab[:, :, position:position + rows]

    nt_buf = torch.empty((embeds.shape[0], 1), device=device, dtype=torch.long)
    feature_args = {"intermediate_output": drafter.target_layers, "final_layer_norm_intermediate": False}
    try:
        x, features, _ = model.prefill(
            embeds, pkv, position_ids, intermediate_tail=drafter.window - 1, **feature_args)
    except BaseException:
        comfy.model_prefetch.cleanup_prefetch_queues()
        cache.set_verification_tree(None)
        raise
    context_length = min(features.shape[2], drafter.window - 1)
    context = torch.empty((embeds.shape[0], max(max_rows, context_length), cfg.hidden_size * len(drafter.target_layers)),
                          device=device, dtype=dtype)
    context[:, :context_length].copy_(features[:, :, -context_length:].transpose(1, 2).flatten(2))
    del features
    draft_states = {
        rows: (drafter.init_cache(embeds.shape[0], device, dtype, rows),
               torch.full((embeds.shape[0], rows), drafter.mask_token_id, device=device, dtype=torch.long),
               torch.empty((embeds.shape[0], rows, cfg.hidden_size), device=device, dtype=dtype),
               drafter.init_scratch_buffers(embeds.shape[0], device, dtype, rows)
               if hasattr(drafter, "init_scratch_buffers") else None)
        for rows in verify_widths
    }
    draft_cache, block_tokens, block_embeds, draft_buffers = draft_states[capacity]
    logits = model.logits(x)[:, -1]
    pen_mask = torch.zeros((logits.shape[-1],), device=device, dtype=torch.bool) if penalized else None
    if penalized:
        seed_tokens = sorted(set(state.get("penalty_tokens", ())) | set(initial_tokens))
        if seed_tokens:
            pen_mask.index_fill_(0, torch.tensor(seed_tokens, device=device, dtype=torch.long), True)
    if sampling is None:
        if penalized:
            logits = torch.where(pen_mask, apply_penalty(logits, repetition_penalty, presence_penalty), logits)
        nt_buf.copy_(logits.argmax(dim=-1, keepdim=True))
    else:
        nt_buf.copy_(model.sample_token(
            logits, sampling["temperature"], sampling["top_k"], sampling["top_p"], sampling["min_p"],
            repetition_penalty, [], generator, presence_penalty=presence_penalty, penalty_mask=pen_mask))
    del x, logits
    if hasattr(embed, "_v"):
        vbar = embed._v[0]
        comfy.model_management.reset_cast_buffers()
        vbar.set_watermark(vbar.max_size)
    ids = [nt_buf[0].item()]
    if penalized:
        pen_mask.index_fill_(0, nt_buf.reshape(-1), True)
    pos = pkv[0].index
    prefill_end = past_length + embeds.shape[1]
    progress = comfy.utils.ProgressBar(max_length)
    console = tqdm(total=max_length, desc="Generating tokens", initial=1)
    verify_states = {}
    for rows in verify_widths:
        spec = []
        for _ in range(rows - 1):
            spec = [spec]
        verify_states[rows] = (
            VerifyTree(spec, rows, device),
            torch.zeros((embeds.shape[0], rows), device=device, dtype=torch.long),
            (torch.empty((embeds.shape[0], rows, cfg.hidden_size), device=device, dtype=dtype), freqs_at(pos, rows).clone()),
            {} if depth_adaptive else None)
    tree, verify_tokens, verify_buffers, graph_owners = verify_states[capacity]
    cache.set_verification_tree(tree)
    if hasattr(embed, "_v") and comfy.ops.vbar_above_watermark(embed):
        enable_graph = False
    compile_allocations = enable_graph and comfy.model_prefetch.malloc_graph_enabled(device)
    depth_hits = []
    visited_m16 = False

    def verify_sample(logits, rows):
        values = logits[0] if sampling is None else logits[0].float()
        if penalized:
            mask = pen_mask.unsqueeze(0).repeat(rows, 1)
            for r in range(1, rows):
                mask[r].copy_(mask[r - 1])
                mask[r].index_fill_(0, verify_tokens[:, r], True)
            values = torch.where(mask, apply_penalty(values, repetition_penalty, presence_penalty), values)
        if sampling is None:
            return values.argmax(dim=-1).unsqueeze(0)
        return model.sample_token(
            values, sampling["temperature"], sampling["top_k"], sampling["top_p"], sampling["min_p"],
            1.0, [], generator).transpose(0, 1)

    def step():
        nonlocal pos, context_length
        rows = capacity
        verify_tokens[:, :1].copy_(nt_buf)
        block_tokens[:, :1].copy_(nt_buf)
        block_embeds.copy_(_embed_tokens(embed, block_tokens, dtype))
        prefill = pos == prefill_end
        feature_rows = context_length if prefill else rows
        extra_args = {"buffers": draft_buffers} if (draft_buffers is not None and not prefill) else {}
        verify_tokens[:, 1:].copy_(drafter(
            block_embeds, context[:, :feature_rows], pos, context_length, draft_cache,
            head, nt_buf, enable_graph=enable_graph and not prefill, graph_owners=graph_owners, **extra_args))
        ev = _embed_tokens(embed, verify_tokens, dtype)
        x, features, _ = model.model.forward(
            None, embeds=ev, attention_mask=None, past_key_values=pkv,
            freqs_cis=freqs_at(pos, rows), decode_buffers=verify_buffers, graph_owners=graph_owners, **feature_args)
        logits = model._logits(x)
        tokens = logits.argmax(dim=-1) if sampling is None and not penalized else verify_sample(logits, rows)
        values = torch.cat((tokens[0], verify_tokens[0, 1:])).tolist()
        target, drafts = values[:rows], values[rows:]
        accepted = 0
        while accepted < rows - 1 and drafts[accepted] == target[accepted]:
            accepted += 1
        keep = accepted + 1
        commit = tuple(drafts[:accepted]) + (target[accepted],)
        if keep < rows:
            for kv in pkv:
                kv.rollback(rows - keep)
        context_length = keep
        context[:, :max_rows].zero_()
        context[:, :keep].copy_(features[:, :, :keep].transpose(1, 2).flatten(2))
        nt_buf.copy_(tokens[:, accepted:accepted + 1])
        if penalized:
            for r in range(1, keep):
                pen_mask.index_fill_(0, verify_tokens[:, r], True)
            pen_mask.index_fill_(0, nt_buf.reshape(-1), True)
        pos += keep
        return commit

    try:
        report_generated_tokens(ids)
        while len(ids) < max_length and ids[-1] not in stop_tokens:
            with (comfy.model_prefetch.malloc_graph_scope(device) if compile_allocations else contextlib.nullcontext()):
                commit = step()
            if depth_adaptive:
                depth_hits.append(len(commit))
                next_rows, reset_hits = _next_dflash_width(
                    capacity, depth_hits, max_length - len(ids) - len(commit),
                    visited_m16, enable_graph, context_length,
                )
                if reset_hits:
                    depth_hits.clear()
                    if next_rows != capacity:
                        cached_end = pos - context_length
                        positions = torch.arange(max(0, cached_end - drafter.window + 1), cached_end, device=device)
                        old_slots = positions.remainder(drafter.window + capacity)
                        new_slots = positions.remainder(drafter.window + next_rows)
                        next_cache, block_tokens, block_embeds, draft_buffers = draft_states[next_rows]
                        for previous, following in zip(draft_cache, next_cache):
                            following.index_copy_(3, new_slots, previous.index_select(3, old_slots))
                        draft_cache = next_cache
                        capacity = next_rows
                        visited_m16 |= capacity == 16
                        tree, verify_tokens, verify_buffers, graph_owners = verify_states[capacity]
                        cache.set_verification_tree(tree)
            accepted = len(commit)
            commit = list(commit[:max_length - len(ids)])
            stop = next((i for i, token in enumerate(commit) if token in stop_tokens), None)
            if stop is not None:
                del commit[stop + 1:]
            if accepted > len(commit):
                for kv in pkv:
                    kv.rollback(accepted - len(commit))
            ids.extend(commit)
            report_generated_tokens(ids)
            progress.update(len(commit))
            console.update(len(commit))
    finally:
        console.close()
        comfy.model_prefetch.cleanup_prefetch_queues()
        cache.set_verification_tree(None)
    model.save_generation_state(state, cache, ids, generator, cap, pkv[0].index + rope_offset)
    return ids
