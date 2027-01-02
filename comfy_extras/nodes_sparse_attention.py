"""Block-sparse attention on comfy_kitchen's sparse attention kernels (Sol-Attn adaptive
threshold, SLA-style top-k, Spark-Attn's top-k over key-grouped blocks, or FastVideo's VSA). Generic
models go through the attention override, blocks that build their qkv projection in chunks through the
chunked one; MiniMax-H3 gets the chunked qkv producer through block patches, PAN2
its VSA2 through block patches."""
from __future__ import annotations

import logging
import math
import re
import weakref

import comfy_kitchen as ck
import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.patcher_extension
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.ldm.pan2.model import PAN2
from comfy_api.latest import ComfyExtension, io

HEAD_DIM = 128
BLOCK_SIZE = 64
PRODUCER_CHUNK = 4096
VSA_CUBE = (4, 4, 4)
PLAN_CACHE = 4
EXACT_KINDS = ("text", "audio", "cond_audio", "ref_audio")   # the H3 rows sink_conditioning=text_and_audio keeps exact
VSA2_TILE = (4, 4, 8)

KEYLESS_H3_CONTRACT_KEY = "minimax_h3_keyless_contract_v1"
KEYLESS_H3_ARCHITECTURE = "h3_keyless_core50_v1"


def _keyless_h3_contract(diffusion_model):
    """Validate the public Keyless-H3 marker without importing a custom node.

    The native H3 sparse producer owns qkv_proj/k_norm and therefore must never
    be installed on a core50 Keyless model.  A recognized Keyless model can
    still use the generic optimized-attention override after it materializes its
    logical route(V) tensor; retrieval V remains unchanged.
    """
    if diffusion_model is None or not hasattr(diffusion_model, KEYLESS_H3_CONTRACT_KEY):
        return None

    contract = getattr(diffusion_model, KEYLESS_H3_CONTRACT_KEY)
    expected = {
        "api": 1,
        "architecture": KEYLESS_H3_ARCHITECTURE,
        "core_blocks": 50,
        "token_refiner": "native_qkv",
        "token_refiner_blocks": 2,
        "routing_source": "value",
        "retrieval_source": "raw_projected_value",
        "projection_attr": "qv_proj",
        "qv_order": "q_effective;v",
    }
    mismatches = []
    for name, wanted in expected.items():
        if not hasattr(contract, name):
            mismatches.append(f"missing {name}")
            continue
        actual = getattr(contract, name)
        if actual != wanted:
            mismatches.append(f"{name}={actual!r} (expected {wanted!r})")

    blocks = getattr(diffusion_model, "blocks", None)
    if blocks is None or len(blocks) != 50:
        mismatches.append("core block topology is not exactly 50 blocks")
    else:
        for i, block in enumerate(blocks):
            attn = getattr(block, "attn", None)
            if attn is None or not hasattr(attn, "qv_proj") or not hasattr(attn, "route_norm"):
                mismatches.append(f"block {i} is missing qv_proj/route_norm")
                break
            if hasattr(attn, "qkv_proj") or hasattr(attn, "k_norm"):
                mismatches.append(f"block {i} exposes forbidden native QKV/K compatibility state")
                break

    if mismatches:
        raise ValueError(
            f"malformed {KEYLESS_H3_CONTRACT_KEY}: " + ", ".join(mismatches)
        )
    return contract


def parse_block_list(text):
    """'0, 1, 47-49' -> {0, 1, 47, 48, 49}."""
    blocks = set()
    for part in re.findall(r"\d+\s*-\s*\d+|\d+", text or ""):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            blocks.update(range(min(a, b), max(a, b) + 1))
        else:
            blocks.add(int(part))
    return blocks


class SparseAttnPatch:
    """Options plus runtime state for one patched model; an ON_CLEANUP callback
    resets the state when the sampling run ends."""

    def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens,
                 dense_blocks, sink_conditioning, extra_tokens, verbose):
        self.tau = tau
        self.topk_ratio = topk_ratio
        self.extra_tokens = extra_tokens
        self.vsa = vsa
        self.spark_attn = spark_attn
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.min_tokens = min_tokens
        self.dense_blocks = dense_blocks
        self.sink_conditioning = sink_conditioning
        self.verbose = verbose
        self.installed = set()    # the override closures this patch has put on the hook
        self.reset()

    def reset(self):
        self.pooled = {}          # (block, rows) -> (kmean, vscale) from the previous step
        self.plans = {}           # small LRU of row-order plans (VSA tiles, text_and_audio)
        self.plan_rope = None
        self._logged = set()

    def log_once(self, key, message):
        if self.verbose and key not in self._logged:
            self._logged.add(key)
            logging.info(f"BlockSparseAttention: {message}")

    def sol_attn_chunked(self, key, chunks, n, heads, freqs, qk_norm_weights, **kwargs):
        """ck.sol_attn_chunked with this key's K means and V scales of the previous step; the first call measures them."""
        pooled = self.pooled.get(key)
        first = pooled is None
        if first:
            with comfy.model_prefetch.pause_malloc_graph():   # kept across steps
                pooled = (
                    torch.empty((heads, HEAD_DIM), dtype=torch.float32, device=freqs.device),
                    torch.empty((heads, HEAD_DIM), dtype=torch.float32, device=freqs.device),
                )
        out, kmean, vscale = ck.sol_attn_chunked(
            chunks, n, heads, freqs, qk_norm_weights,
            kmean=None if first else pooled[0],
            vscale=None if first else pooled[1],
            tau=self.tau, topk_ratio=self.topk_ratio, token_aug=self.extra_tokens, **kwargs)
        pooled[0].copy_(kmean)
        pooled[1].copy_(vscale)
        self.pooled[key] = pooled
        return out

    def dense_reason(self, transformer_options, tokens, block_index):
        """Why this call stays dense regardless of its tensors, or None."""
        if transformer_options.get("seamless_tiling"):
            return "seamless tiling is on"
        sigmas = transformer_options.get("sigmas")
        if sigmas is not None:
            sigma = float(sigmas[0])
            if sigma > self.sigma_start or sigma < self.sigma_end:
                return f"sigma {sigma:.3g} outside the start/end window"
        if tokens < self.min_tokens:
            return f"{tokens} tokens < min_tokens {self.min_tokens}"
        if self.dense_blocks:
            if block_index is None:
                self.log_once("no_block_index", "this model does not report block indices; dense_blocks ignored")
            elif block_index in self.dense_blocks:
                return f"block {block_index} in dense_blocks"
        return None

    def sinks(self, transformer_options, tokens):
        """MiniMax-H3 conditioning rows as (exact-KV blocks, dense-query blocks):
        the packed prefix stays exact for every query, and optionally the
        target-audio query rows (spark-attn: every conditioning row) run dense.
        In the original row order text_and_audio keeps all of them exact."""
        layout = transformer_options.get("minimax_h3_layout")
        if self.sink_conditioning == "off" or layout is None or layout.seq_len != tokens:
            return (0, 0), (0, 0)
        video = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
        if video is None or video[0] <= 0:
            return (0, 0), (0, 0)
        audio = next((a for a, b, kind in layout.segments if kind == "audio"), None)
        return self._sink_ranges(video[0], audio)

    def _sink_ranges(self, prefix, audio_start):
        blocks = (0, (prefix + BLOCK_SIZE - 1) // BLOCK_SIZE)
        if self.sink_conditioning == "exact_kv":
            return blocks, (0, 0)
        if audio_start is None or self.spark_attn:
            return blocks, blocks
        return blocks, (audio_start // BLOCK_SIZE, blocks[1])

    def sink_plan(self, layout, device):
        """text_and_audio row order: text and audio rows first (the exact prefix),
        then the visual conditioning and the target video, which keeps its rows.
        None when no visual conditioning precedes the video."""
        exact = [(a, b, kind) for a, b, kind in layout.segments if kind in EXACT_KINDS]
        visual = [(a, b) for a, b, kind in layout.segments if kind not in EXACT_KINDS]
        if len(visual) < 2:
            return None
        key = ("text_and_audio", tuple(layout.signature), tuple(layout.segments), str(device))
        plan = self.plans.get(key)
        if plan is not None:
            return plan
        src = torch.cat([torch.arange(a, b) for a, b, _ in exact] + [torch.arange(a, b) for a, b in visual])
        inv = torch.empty_like(src)
        inv[src] = torch.arange(src.numel())
        n_exact, audio_start = 0, None
        for a, b, kind in exact:
            if kind == "audio":
                audio_start = n_exact
            n_exact += b - a
        # producer chunks as slices of x where their rows are contiguous (no copy), gathers elsewhere
        rows = [slice(int(c[0]), int(c[-1]) + 1) if bool((c.diff() == 1).all()) else c.to(device)
                for c in src.split(PRODUCER_CHUNK)]
        video = visual[-1][0]   # the target video keeps its rows: only the rows before it move
        plan = {"n": layout.seq_len, "inv": inv.to(device), "head": inv[:video].to(device), "rows": rows,
                "sinks": self._sink_ranges(n_exact, audio_start)}
        while len(self.plans) >= PLAN_CACHE:
            del self.plans[next(iter(self.plans))]
        self.plans[key] = plan
        return plan

    def vsa_plan(self, layout, device):
        """Padded tile order: prefix segments in their own zero-padded 64-row
        tiles, video in 4x4x4 cubes. `src` maps padded row -> source row (-1 =
        pad), `inv` the reverse."""
        key = (tuple(layout.signature), tuple(layout.segments), str(device))
        plan = self.plans.get(key)
        if plan is not None:
            return plan
        _text_len, latent_t, latent_h, latent_w, _audio_t = layout.signature
        grid = (int(latent_t), int(latent_h) // 2, int(latent_w) // 2)
        tiles, n_prefix = [], 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind != "video":
                m = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
                seg = torch.full((m * BLOCK_SIZE,), -1, dtype=torch.int64, device=device)
                seg[:n] = torch.arange(a, b, device=device)
                tiles.append(seg.view(m, BLOCK_SIZE))
                n_prefix += m
                continue
            if grid[0] * grid[1] * grid[2] != n:
                raise RuntimeError(f"VSA: video segment of {n} rows does not match the latent grid {grid}")
            ct, ch, cw = VSA_CUBE
            pt, ph, pw = ((g + c - 1) // c * c for g, c in zip(grid, VSA_CUBE))
            padded = torch.full((pt, ph, pw), -1, dtype=torch.int64, device=device)
            padded[:grid[0], :grid[1], :grid[2]] = torch.arange(a, b, device=device).view(*grid)
            cubes = (padded.view(pt // ct, ct, ph // ch, ch, pw // cw, cw)
                     .permute(0, 2, 4, 1, 3, 5).reshape(-1, BLOCK_SIZE))
            order = torch.argsort((cubes < 0).to(torch.int8), dim=1, stable=True)
            tiles.append(torch.gather(cubes, 1, order))
        tiles = torch.cat(tiles)
        src = tiles.reshape(-1)
        live = src >= 0
        inv = torch.empty(layout.seq_len, dtype=torch.int64, device=device)
        inv[src[live]] = torch.nonzero(live).flatten()
        plan = {"n": int(src.numel()), "n_prefix": n_prefix, "src": src, "inv": inv,
                "block_len": (tiles >= 0).sum(1).to(torch.int32)}
        while len(self.plans) >= PLAN_CACHE:
            del self.plans[next(iter(self.plans))]
        self.plans[key] = plan
        return plan

    def plan_rope_freqs(self, rope_freqs, plan):
        hit = self.plan_rope
        if hit is not None and hit[0]() is rope_freqs and hit[1] is plan:
            return hit[2]
        padded = rope_freqs.new_zeros((1, plan["n"]) + tuple(rope_freqs.shape[2:]))
        padded[0, plan["inv"]] = rope_freqs[0]
        self.plan_rope = (weakref.ref(rope_freqs), plan, padded)
        return padded


def _ineligible(q, k, v, dim_head):
    """Why these tensors can't go through the kernel, or None. q/k/v are BTHD."""
    if q.device.type != "cuda":
        return "not on CUDA"
    if not ck.sol_attn_is_available(q.device, dim_head):
        return f"no compiled sol_attn kernel for head_dim {dim_head} on this GPU"
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"unsupported dtype {q.dtype}"
    if q.shape != k.shape or q.shape != v.shape:
        return "cross-attention or GQA (kept dense)"
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return f"mixed dtypes {q.dtype}/{k.dtype}/{v.dtype}"
    return None


def make_attention_override(patch: SparseAttnPatch, previous):
    """Attention override; declined calls run ``previous`` (the override that was
    on the hook before this one) or ``func``. Dense-only in VSA mode (a
    VSA-trained model must never see plain block-sparse attention)."""
    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        transformer_options = kwargs.get("transformer_options") or {}

        def dense():
            args = (q, k, v, heads)
            kw = dict(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kwargs)
            return func(*args, **kw) if previous is None else previous(func, *args, **kw)

        if mask is not None or patch.vsa:
            return dense()
        tokens = q.shape[2] if skip_reshape else q.shape[1]
        reason = patch.dense_reason(transformer_options, tokens, transformer_options.get("block_index"))
        if reason is not None:
            patch.log_once(("dense", tokens, reason), f"dense ({tokens} tokens): {reason}")
            return dense()
        if skip_reshape:
            b, _, _, dim_head = q.shape                      # BHND
            qs, ks, vs = (t.transpose(1, 2) for t in (q, k, v))
        else:
            b, _, dim_head = q.shape                         # B, N, heads*dim_head
            dim_head //= heads
            qs, ks, vs = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
        reason = _ineligible(qs, ks, vs, dim_head)
        if reason is not None:
            patch.log_once(("ineligible", tuple(qs.shape), reason), f"dense {tuple(qs.shape)}: {reason}")
            return dense()
        sink, sink_q = patch.sinks(transformer_options, tokens)
        if patch.sink_conditioning == "text_and_audio" and sink[1]:
            patch.log_once("text_and_audio_generic", "text_and_audio needs the H3 producer path; all conditioning stays exact here")
        extra = {"key_order_from": sink[1] * BLOCK_SIZE} if patch.spark_attn else {}   # as on the H3 path
        if q.dtype == torch.float32 and (torch.version.hip or torch.cuda.get_device_capability(q.device) >= (8, 0)):
            qs, ks, vs = (t.to(torch.bfloat16) for t in (qs, ks, vs))
        out = ck.sol_attn(qs, ks, vs, tau=patch.tau, scale=kwargs.get("scale"),
                          sink_blocks=list(sink), sink_q=list(sink_q), topk_ratio=patch.topk_ratio,
                          token_aug=patch.extra_tokens, **extra).to(q.dtype)
        mode = f", key-grouped from row {extra['key_order_from']}" if extra else ""
        patch.log_once(("sparse", tuple(qs.shape)), f"sparse {tuple(qs.shape)}, sinks {sink}/{sink_q}{mode}")
        if skip_output_reshape:
            return out.transpose(1, 2)
        return out.reshape(b, -1, heads * dim_head)

    return override


def install_override(patch: SparseAttnPatch, transformer_options):
    """Put this patch's override on top of whatever attention override is on the
    hook. Runs at patch time and again from ON_PREPARE_STATE each step, so a node
    applied later cannot silently replace it; idempotent once it is on top."""
    current = transformer_options.get("optimized_attention_override")
    if current in patch.installed:
        return
    override = make_attention_override(patch, current)
    patch.installed.add(override)
    transformer_options["optimized_attention_override"] = override


def h3_eligible(attn, x, rope_freqs, transformer_options, patch: SparseAttnPatch, block_index):
    """Whether this H3 block call takes the sparse producer (decided before any work)."""
    n_tokens = x.shape[0]
    if rope_freqs is None or x.dtype not in (torch.bfloat16, torch.float16) or x.device.type != "cuda" or attn.head_dim != HEAD_DIM:
        return False
    reason = patch.dense_reason(transformer_options, n_tokens, block_index)
    if reason is None and not ck.sol_attn_is_available(x.device):
        reason = "no compiled sol_attn kernel for this GPU"
    if reason is not None:
        patch.log_once(("dense", n_tokens, reason), f"dense ({n_tokens} tokens): {reason}")
        return False
    if patch.vsa:
        layout = transformer_options.get("minimax_h3_layout")
        if layout is None or layout.seq_len != n_tokens:
            patch.log_once("no_layout", "no H3 layout for this call; running dense")
            return False
    return True


def h3_sparse_attention(attn, x, rope_freqs, transformer_options, patch: SparseAttnPatch, block_index):
    """H3 attention through the chunked producer: qkv projected in 4K-token
    slices straight into the kernel's int8 carriers, full Q/K/V never built."""
    n_tokens = x.shape[0]
    heads, head_dim = attn.heads, attn.head_dim
    qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
    kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
    extra, plan, gate = {}, None, None
    n, freqs = n_tokens, rope_freqs
    layout = transformer_options.get("minimax_h3_layout")
    if patch.vsa:
        with comfy.model_prefetch.pause_malloc_graph():
            plan = patch.vsa_plan(layout, x.device)
            n = plan["n"]
            freqs = patch.plan_rope_freqs(rope_freqs, plan)
    elif patch.sink_conditioning == "text_and_audio" and layout is not None and layout.seq_len == n_tokens:
        with comfy.model_prefetch.pause_malloc_graph():
            plan = patch.sink_plan(layout, x.device)
            if plan is not None:
                freqs = patch.plan_rope_freqs(rope_freqs, plan)
    key = (block_index, n, tuple(transformer_options.get("uuids", ())))   # statistics per conditioning branch

    if patch.vsa:
        sink = sink_q = (0, plan["n_prefix"])
        extra = {"tail": False, "block_len": plan["block_len"]}
        gate = attn.to_gate_compress
        if gate is not None:
            extra["coarse_gate"] = x.new_empty(n, heads * head_dim).view(1, n, heads, head_dim)
    else:
        sink, sink_q = plan["sinks"] if plan is not None else patch.sinks(transformer_options, n_tokens)
        if patch.spark_attn:   # rows from the end of the exact prefix on are regrouped by key similarity
            extra = {"key_order_from": sink[1] * BLOCK_SIZE}

    def chunks():
        for i in range(0, n, PRODUCER_CHUNK):
            if plan is None:
                yield attn.qkv_proj(x[i:i + PRODUCER_CHUNK])
                continue
            if not patch.vsa:
                yield attn.qkv_proj(x[plan["rows"][i // PRODUCER_CHUNK]])
                continue
            idx = plan["src"][i:i + PRODUCER_CHUNK]
            xc = x[idx.clamp_min(0)] * (idx >= 0).unsqueeze(1).to(x.dtype)   # pad rows zero
            if gate is not None:
                extra["coarse_gate"].view(n, heads * head_dim)[i:i + xc.shape[0]] = gate(xc)
            yield attn.qkv_proj(xc)

    out = patch.sol_attn_chunked(key, chunks, n, heads, freqs, (qw, kw), sink_blocks=list(sink), sink_q=list(sink_q),
                                 rope_eps=attn.q_norm.eps, **extra)
    mode = f"VSA tiles ({n} padded rows, {sink[1]} prefix tiles)" if patch.vsa else f"sinks {sink}/{sink_q}"
    if plan is not None and not patch.vsa:
        mode += ", visual conditioning sparse"
    if patch.spark_attn:
        mode += f", key-grouped from row {extra['key_order_from']}"
    patch.log_once(("producer", n), f"sparse producer path: {n_tokens} tokens, {mode}")
    out = out.view(n, heads * head_dim)
    if patch.vsa:
        out = out[plan["inv"]]
    elif plan is not None:   # out is the kernel's fresh buffer; the gather is materialized before the write
        out[:plan["head"].numel()] = out.index_select(0, plan["head"])
    return attn.out_proj(out)


def make_h3_block_patch(block, block_index, patch: SparseAttnPatch):
    """Runs the block with its attention swapped for the sparse producer."""
    def attention(h, rope_freqs=None, transformer_options={}):
        return h3_sparse_attention(block.attn, h, rope_freqs, transformer_options, patch, block_index)

    def block_patch(args, extra):
        if h3_eligible(block.attn, args["img"], args["rope_freqs"], args["transformer_options"], patch, block_index):
            args = {**args, "attention": attention}
        return extra["original_block"](args)

    return block_patch


def make_pan2_block_patch(block, block_index, patch: SparseAttnPatch):
    """Runs the block with its joint attention swapped for VSA2."""
    attn = block.attn

    def attention(img, txt, pe, transformer_options):
        B, n, _ = img.shape
        text_len = txt.shape[1]
        t, h, w = transformer_options["grid_sizes"]
        q, k, v = attn.qkv(img, txt, pe)
        gate = None if attn.to_gate_compress is None else attn.to_gate_compress(img).view(B, n, attn.heads, HEAD_DIM)
        del img, txt
        # ck.vsa2_attn's tokens are the caption, then the video; FastVideo tiles the frames last to first
        video = torch.arange(n, dtype=torch.int32, device=q.device).view(t, h, w).flip(0).flatten() + text_len
        order = torch.cat([video, torch.arange(text_len, dtype=torch.int32, device=q.device)])
        tiles = math.prod(-(-g // c) for g, c in zip((t, h, w), VSA2_TILE))
        topk = max(1, min(math.ceil(patch.topk_ratio * tiles), tiles))
        out = ck.vsa2_attn(q, k, v.view(B, -1, attn.heads, HEAD_DIM), gate, [t, h, w], text_len, topk, token_order=order)
        patch.log_once(("vsa2", n), f"VSA2: {n} video tokens in {tiles} tiles, each query tile keeps {topk}")
        return out.flatten(2)

    def block_patch(args, extra):
        img = args["img"]
        n_tokens = img.shape[1] + args["txt"].shape[1]
        reason = patch.dense_reason(args["transformer_options"], n_tokens, block_index)
        if reason is None and img.dtype not in (torch.bfloat16, torch.float16):
            reason = f"dtype {img.dtype} (kernel takes bf16/fp16)"
        if reason is None and not ck.vsa2_attn_is_available(img.device):
            reason = "no compiled vsa2_attn kernel for this GPU"
        if reason is None:
            args = {**args, "attention": attention}
        else:
            patch.log_once(("dense", n_tokens, reason), f"dense ({n_tokens} tokens): {reason}")
        return extra["original_block"](args)

    return block_patch


def make_chunked_override(patch: SparseAttnPatch):
    """Chunked attention override, for a block that offers its q|k|v projection chunk
    rows at a time: the chunks go straight into the kernel's int8 carriers, full Q/K/V
    never built. q and k are normalized with the block's scales and rotated by pe as
    apply_rope would. None declines the call, before any chunk is made."""
    def override(qkv_chunks, heads, pe, q_scale, k_scale, eps, transformer_options):
        n = pe.shape[2]
        if (patch.dense_reason(transformer_options, n, transformer_options.get("block_index")) is not None
                or q_scale.shape[-1] != HEAD_DIM or q_scale.dtype not in (torch.bfloat16, torch.float16)
                or not ck.sol_attn_is_available(pe.device)):
            return None
        key = (transformer_options.get("block_type"), transformer_options.get("block_index"), n, tuple(transformer_options.get("uuids", ())))
        extra = {"key_order_from": 0} if patch.spark_attn else {}   # no conditioning prefix to keep in place
        out = patch.sol_attn_chunked(key, lambda: qkv_chunks(PRODUCER_CHUNK), n, heads, pe, (q_scale, k_scale), rope_eps=eps,
                                     rope_split_half=False, **extra)
        patch.log_once(("producer", n), f"sparse producer path: {n} tokens" + (", key-grouped" if extra else ""))
        return out.view(1, n, heads * HEAD_DIM)

    return override


def apply_block_sparse_attention(model, *, tau, topk_ratio, vsa, spark_attn, start_percent, end_percent, min_tokens,
                                 dense_blocks, sink_conditioning, extra_tokens, verbose):
    diffusion_model = model.get_model_object("diffusion_model")
    keyless_contract = _keyless_h3_contract(diffusion_model)
    if keyless_contract is not None and vsa:
        raise ValueError(
            "VSA selection is not compatible with h3_keyless_core50_v1: "
            "the VSA MiniMax-H3 producer requires native qkv_proj/k_norm"
        )

    model_sampling = model.get_model_object("model_sampling")
    if vsa and extra_tokens:
        # VSA weights were trained against their sparse pattern, don't pull the attention toward dense
        logging.info("VSA: extra_tokens ignored (the trained sparse pattern is the target)")
        extra_tokens = 0
    if spark_attn:   # the per-row summary of the unselected blocks takes their place
        extra_tokens = 0
    patch = SparseAttnPatch(tau=tau, topk_ratio=topk_ratio, vsa=vsa, spark_attn=spark_attn,
                            sigma_start=float(model_sampling.percent_to_sigma(start_percent)),
                            sigma_end=float(model_sampling.percent_to_sigma(end_percent)),
                            min_tokens=min_tokens, dense_blocks=dense_blocks,
                            sink_conditioning=sink_conditioning, extra_tokens=extra_tokens, verbose=verbose)
    m = model.clone()
    install_override(patch, m.model_options["transformer_options"])
    m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_PREPARE_STATE, "block_sparse_attention",
                            lambda model_patcher, timestep, model_options: install_override(patch, model_options["transformer_options"]))
    m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP,
                            "block_sparse_attention", lambda model_patcher: patch.reset())

    if keyless_contract is not None:
        logging.info(
            "BlockSparseAttention: Keyless H3 detected; using the generic materialized "
            "Q/route(V)/V attention override and leaving the QKV-only H3 chunked producer disabled"
        )
    elif isinstance(diffusion_model, MiniMaxH3Model):
        for i, block in enumerate(diffusion_model.blocks):
            m.set_model_patch_replace(make_h3_block_patch(block, i, patch), "dit", "double_block", i)
        if vsa and diffusion_model.blocks[0].attn.to_gate_compress is None:
            logging.warning("VSA: the model has no to_gate_compress layers; running the fine stage without the coarse branch")
    elif vsa and isinstance(diffusion_model, PAN2):
        for i, block in enumerate(diffusion_model.transformer_blocks):
            m.set_model_patch_replace(make_pan2_block_patch(block, i, patch), "dit", "double_block", i)
        if diffusion_model.transformer_blocks[0].attn.to_gate_compress is None:
            logging.warning("VSA: the model has no to_gate_compress layers; running the fine stage without the coarse branch")
    elif vsa:
        raise ValueError("VSA selection needs a MiniMax-H3 or PAN2 model")
    else:
        m.model_options["transformer_options"]["chunked_attention_override"] = make_chunked_override(patch)
    return m


class BlockSparseAttention(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BlockSparseAttention",
            display_name="Model Sparse Attention",
            category="model/patch",
            is_experimental=True,
            search_aliases=["Block Sparse Attention"],
            description="Applies block-sparse attention to eligible model attention layers, reducing compute for long sequences. "
                        "The speed gain grows with sequence length since short sequences are usually faster dense. "
                        "Outside the start/end_percent, dense_blocks, under min_tokens and with Seamless Tiling, the model uses the dense model attention backend. "
                        "Use the node Model Attention Backend to select that fallback.",
            inputs=[
                io.Model.Input("model", tooltip="The model to patch."),
                io.DynamicCombo.Input("selection", display_name="method", options=[
                    io.DynamicCombo.Option("spark-attn", [
                        io.Float.Input("keep_percent", default=20.0, min=0.5, max=95.0, step=0.5,
                                       tooltip="Percent of key blocks each query block keeps exactly; every other "
                                               "block reaches each query row as one weighted summary key. "
                                               "Higher is closer to dense."),
                    ]),
                    io.DynamicCombo.Option("sol-attn", [
                        io.Float.Input("tau", default=1.3, min=0.0, max=4.0, step=0.05,
                                       tooltip="Threshold in score-distribution sigmas. Higher is sparser: "
                                               "1.0 keeps ~16% of key blocks exact, 1.5 ~7%, 2.0 ~2.7%."),
                    ]),
                    io.DynamicCombo.Option("sla", [
                        io.Float.Input("keep_percent", default=10.0, min=0.5, max=95.0, step=0.5,
                                       tooltip="Percent of key blocks each query block keeps exactly (sinks and "
                                               "the diagonal ride on top). The selection SLA-style LoRAs are "
                                               "distilled against; without such a LoRA higher is closer to dense."),
                    ]),
                    io.DynamicCombo.Option("vsa", [
                        io.Float.Input("keep_percent", default=10.0, min=0.5, max=95.0, step=0.5,
                                       tooltip="Percent of video tiles each query tile keeps; VSA-trained checkpoints "
                                               "such as FastH3-VSA use 10. Uses the model's to_gate_compress "
                                               "layers for the coarse branch when present."),
                    ]),
                ], tooltip="Method used to choose key blocks for full token-level attention. "
                           "spark-attn: Spark-Attn (arXiv:2611.24256) is training-free; it regroups each head's tokens so every block holds similar keys, keeps a fixed percentage of key blocks exactly and summarizes the rest per query row. "
                           "sol-attn: Sparsifying Online Attention uses a training-free adaptive threshold for each attention head and query block. "
                           "sla: Sparse-Linear Attention keeps a fixed percentage of the highest-scoring key blocks; use only with model weights trained for this pattern. "
                           "vsa: Video Sparse Attention (FastVideo) uses 3D video tiling and a learned coarse attention branch; requires model weights trained with VSA, such as FastH3."),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Percentage point when sparse attention begins. Before this point, attention stays dense."),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Percentage point when sparse attention ends. After this point, attention returns to dense."),
                io.String.Input("dense_blocks", default="", advanced=True,
                                tooltip="Transformer blocks that always run dense, e.g. '0, 1, 47-49'."),
                io.Int.Input("min_tokens", default=12288, min=0, max=1 << 20, step=512, advanced=True,
                             tooltip="Sequences shorter than this stay dense."),
                io.Int.Input("extra_tokens", default=256, min=0, max=256, step=64, advanced=True,
                             tooltip="Extra top-scoring tokens each query block attends beyond its selected "
                                     "blocks. Closer to dense for more attention time; 256 recommended, 0 disables. "
                                     "Used by sol-attn and sla; ignored by spark-attn and vsa."),
                io.Combo.Input("sink_conditioning", options=["exact_kv", "exact_kv_and_rows", "text_and_audio", "off"],
                               default="exact_kv_and_rows", advanced=True,
                               tooltip="MiniMax-H3 only. exact_kv: every query attends the packed text/audio/"
                                       "reference rows exactly (~3% cost). exact_kv_and_rows: additionally runs "
                                       "the target-audio query rows dense (keeps generated audio intact); with "
                                       "spark-attn, every conditioning row. text_and_audio: as exact_kv_and_rows "
                                       "for text and audio only; reference images/videos and guide frames go "
                                       "sparse with the target video (faster with large references). "
                                       "On the generic attention override, all conditioning keys and values stay exact. "
                                       "off: everything sparse."),
                io.Boolean.Input("verbose", default=False, advanced=True,
                                 tooltip="Logs whether each attention shape used sparse attention or why it stayed dense."),
            ],
            outputs=[io.Model.Output(display_name="model", tooltip="The model with block-sparse attention applied.")],
        )

    @classmethod
    def execute(cls, model, selection, start_percent, end_percent, dense_blocks="", min_tokens=12288,
                extra_tokens=0, sink_conditioning="exact_kv_and_rows", verbose=False) -> io.NodeOutput:
        mode = selection["selection"]
        patched_model = apply_block_sparse_attention(
            model,
            tau=selection.get("tau", 1.3),
            topk_ratio=0.0 if mode == "sol-attn" else selection["keep_percent"] / 100.0,
            vsa=mode == "vsa",
            spark_attn=mode == "spark-attn",
            start_percent=start_percent,
            end_percent=end_percent,
            min_tokens=min_tokens,
            dense_blocks=parse_block_list(dense_blocks),
            sink_conditioning=sink_conditioning,
            extra_tokens=extra_tokens,
            verbose=verbose,
        )
        return io.NodeOutput(patched_model)


class BlockSparseAttentionExtension(ComfyExtension):
    async def get_node_list(self):
        return [BlockSparseAttention]


async def comfy_entrypoint() -> BlockSparseAttentionExtension:
    return BlockSparseAttentionExtension()
