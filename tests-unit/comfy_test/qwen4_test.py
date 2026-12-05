import json
import numpy as np
import pytest
import safetensors.torch
import torch
import torch.nn.functional as F
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops
import comfy.sd
from comfy.model_state import ModelState
from comfy.text_encoders import qwen4
from comfy_extras.nodes_textgen import TextGenerateV2


def _make_ignore_merges_tokenizer_json(ignore_merges: bool = True) -> str:
    # Construct a tiny BPE vocab where "abcd" is in vocab, merges only cover ("a","b") and ("c","d").
    # With ignore_merges=True, "abcd" emits [token("abcd")] directly; with ignore_merges=False, it emits ["ab", "cd"].
    # Also include printable ASCII bytes + ByteLevel space/newline so full chat templates round-trip cleanly.
    vocab = {
        "a": 0, "b": 1, "c": 2, "d": 3, "ab": 4, "cd": 5, "abcd": 6,
        " ": 7, "Ġ": 8, "hello": 9, "world": 10, "Ġworld": 11,
        "<|endoftext|>": 12, "<|im_start|>": 13, "<|im_end|>": 14,
        "<|vision_start|>": 15, "<|vision_end|>": 16, "<|image_pad|>": 17, "<|video_pad|>": 18,
        "<think>": 19, "</think>": 20, "Ċ": 21,
    }
    for ch in (
        "efghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        ".,!?;:'\"-_/\\()[]{}<>@#$%^&*+=~`|"
    ):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    merges = [("a", "b"), ("c", "d")]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges, unk_token="<|endoftext|>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=r"\S+|\s+", behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    specials = [AddedToken(t, special=t.startswith("<|")) for t in vocab if t.startswith("<")]
    tok.add_tokens(specials)
    return tok.to_str()


def _tiny_qwen4_config(num_experts: int = 4, ple: bool = False, vision: bool = False, mtp: bool = False) -> dict:
    cfg = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        hc_count=4,
        hc_lowrank=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.5,  # rotary_dim=8 => 4 pairs => mrope_section [2, 1, 1]
        mrope_section=[2, 1, 1],
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_compress_ratio=4,
        indexer_budget=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        conv_kernel_size=4,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        shared_expert_intermediate_size=24,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        lm_head=True,
        stop_tokens=[12, 14],
        has_vision=vision,
        mtp=mtp,
    )
    if ple:
        cfg.update(
            ple_layer_idx=1,
            ngram_size=3,
            ple_n_heads=4,  # (3-1) * 2
            ple_head_dim=8,  # 4 * 8 == 32 == hidden_size
            ple_conv_kernel_size=3,
            ple_shard_sizes=[64],
            ple_eos_token_id=14,
            ple_image_token_id=17,
        )
    if vision:
        cfg["vision_config"] = dict(
            hidden_size=32, num_heads=4, intermediate_size=64, depth=1,
            patch_size=16, temporal_patch_size=2, in_channels=3, spatial_merge_size=2, num_position_embeddings=16,
        )
    return cfg


def _init_random_weights(model: torch.nn.Module, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, m in model.named_modules():
            if hasattr(m, "_orig_shape") and getattr(m, "weight", None) is None:
                dtype = m.factory_kwargs.get("dtype", torch.float32) if hasattr(m, "factory_kwargs") else torch.float32
                w = torch.randn(m._orig_shape, generator=gen, dtype=torch.float32).to(dtype) * 0.1
                m.weight = torch.nn.Parameter(w, requires_grad=False)
        for name, p in model.named_parameters():
            if "A_log" in name:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * 0.2 - 1.0)
            elif "norm" in name or "layernorm" in name:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * 0.05)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * 0.1)
        for name, b in model.named_buffers():
            if name.endswith("layer_multipliers"):
                b.copy_(torch.tensor([1000003, 2000003, 3000017][: b.shape[0]], dtype=torch.int64))
            elif name.endswith("ngram_heads_offsets"):
                b.copy_(torch.tensor([0, 16, 32, 48][: b.shape[0]], dtype=torch.int64))
            elif name.endswith("ngram_heads_vocab_sizes"):
                b.copy_(torch.tensor([16, 16, 16, 16][: b.shape[0]], dtype=torch.int64))


def test_hyper_connection_equations_and_1d_norm_load():
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = qwen4.Qwen4Config(hidden_size=16, hc_count=4, hc_lowrank=6)
    hc = qwen4.HyperConnection(cfg, has_inject=True, device="cpu", dtype=torch.float32, ops=ops)
    _init_random_weights(hc, seed=1)

    # Test 1D [C*d] hc_norm.weight loading
    sd = hc.state_dict()
    sd["hc_norm.weight"] = sd["hc_norm.weight"].reshape(-1)
    hc2 = qwen4.HyperConnection(cfg, has_inject=True, device="cpu", dtype=torch.float32, ops=ops)
    hc2.load_state_dict(sd, strict=True)
    assert hc2.hc_norm.weight.shape == (4, 16)

    x = torch.randn(2, 5, 4, 16)
    mixed, inject = hc.pre_mix(x)
    # Reference manual calculation
    C = 4
    xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps) * (1.0 + hc.hc_norm.weight)
    xn_flat = xn.reshape(2, 5, C * 16)
    lo = F.silu(F.linear(xn_flat, hc.input_mix_weight_down.weight) / C)
    gate = F.linear(lo, hc.input_mix_weight_up.weight).view(2, 5, C, 16)
    ref_mixed = (xn * torch.sigmoid(gate)).mean(dim=2)
    ref_inject = F.linear(xn_flat, hc.block_inject_weight.weight) / C
    torch.testing.assert_close(mixed, ref_mixed, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(inject, ref_inject, atol=1e-5, rtol=1e-5)

    # Zero block_inject_weight => 2 * sigmoid(0) == 1.0 => exact identity residual add
    with torch.no_grad():
        hc.block_inject_weight.weight.zero_()
    _, inject_zero = hc.pre_mix(x)
    block_out = torch.randn(2, 5, 16)
    combined = hc.post_combine(x, block_out, inject_zero)
    torch.testing.assert_close(combined, x + block_out.unsqueeze(2), atol=1e-6, rtol=1e-6)

    # Final mixer has_inject=False
    mixer = qwen4.HyperConnection(cfg, has_inject=False, device="cpu", dtype=torch.float32, ops=ops)
    _init_random_weights(mixer, seed=2)
    out_m, inj_m = mixer.pre_mix(x)
    assert inj_m is None and out_m.shape == (2, 5, 16)


def test_sigmoid_gdn_prefill_vs_step_decode_and_resume():
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = qwen4.Qwen4Config(**_tiny_qwen4_config())
    gdn = qwen4.Qwen4GatedDeltaNet(cfg, device="cpu", dtype=torch.float32, ops=ops)
    _init_random_weights(gdn, seed=3)

    # Confirm norm has add=False and uses sigmoid, not silu
    assert gdn.norm.add is False
    probe_x = torch.randn(4, cfg.linear_value_head_dim)
    probe_z = torch.randn(4, cfg.linear_value_head_dim)
    expected_norm = comfy.ldm.common_dit.rms_norm(probe_x, gdn.norm.weight, cfg.rms_norm_eps) * torch.sigmoid(probe_z)
    torch.testing.assert_close(gdn.norm(probe_x, probe_z), expected_norm, atol=1e-6, rtol=1e-6)

    x = torch.randn(1, 10, cfg.hidden_size)
    # Full prefill
    full_out, _ = gdn(x, past_key_value=None)

    # Step-by-step decode from scratch
    conv_dim = gdn.conv_dim
    kv = qwen4.Qwen4LinearKV(
        torch.zeros(1, conv_dim, cfg.conv_kernel_size - 1),
        torch.zeros(1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
        0, None, None,
    )
    step_outs = []
    for t in range(10):
        o, kv = gdn(x[:, t : t + 1], past_key_value=kv)
        kv.advance(1)
        step_outs.append(o)
    step_out = torch.cat(step_outs, dim=1)
    torch.testing.assert_close(step_out, full_out, atol=1e-4, rtol=1e-4)

    # Chunked resume: 6 tokens + 4 tokens
    kv2 = qwen4.Qwen4LinearKV(
        torch.zeros(1, conv_dim, cfg.conv_kernel_size - 1),
        torch.zeros(1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
        0, None, None,
    )
    o1, kv2 = gdn(x[:, :6], past_key_value=kv2)
    kv2.advance(6)
    o2, kv2 = gdn(x[:, 6:], past_key_value=kv2)
    kv2.advance(4)
    torch.testing.assert_close(torch.cat([o1, o2], dim=1), full_out, atol=1e-4, rtol=1e-4)


def test_qsa_dense_equivalence_sparse_rules_and_mrope_pooling():
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = qwen4.Qwen4Config(**_tiny_qwen4_config())  # R=4, budget=8
    attn = qwen4.Qwen4Attention(cfg, device="cpu", dtype=torch.float32, ops=ops)
    _init_random_weights(attn, seed=4)

    # 1. Exact dense equivalence when seq_len <= budget (8 tokens, 2 pools <= 8//4)
    x_short = torch.randn(1, 8, cfg.hidden_size)
    pos_short = torch.arange(8).unsqueeze(0)
    freqs_short = qwen4.precompute_freqs_cis(attn.rotary_dim, pos_short, cfg.rope_theta, rope_dims=cfg.mrope_section, interleaved_mrope=True, device="cpu")
    causal_short = torch.full((8, 8), torch.finfo(torch.float32).min / 4).triu_(1)
    opt_attn = qwen4.optimized_attention_for_device(torch.device("cpu"), mask=True, small_input=True)

    out_qsa_short, _ = attn(x_short, attention_mask=causal_short, freqs_cis=freqs_short, optimized_attention=opt_attn, position_ids=pos_short)
    orig_ratio = attn.compress_ratio
    attn.compress_ratio = 0
    out_dense_short, _ = attn(x_short, attention_mask=causal_short, freqs_cis=freqs_short, optimized_attention=opt_attn, position_ids=pos_short)
    attn.compress_ratio = orig_ratio
    torch.testing.assert_close(out_qsa_short, out_dense_short, atol=1e-5, rtol=1e-5)

    # 2. Sparse mode (14 tokens > budget=8): prefill 10 + 4 decode steps must match full 14-token prefill
    x_long = torch.randn(1, 14, cfg.hidden_size)
    pos_long = torch.arange(14).unsqueeze(0)
    freqs_long = qwen4.precompute_freqs_cis(attn.rotary_dim, pos_long, cfg.rope_theta, rope_dims=cfg.mrope_section, interleaved_mrope=True, device="cpu")
    causal_long = torch.full((14, 14), torch.finfo(torch.float32).min / 4).triu_(1)
    out_full, _ = attn(x_long, attention_mask=causal_long, freqs_cis=freqs_long, optimized_attention=opt_attn, position_ids=pos_long)

    shared = {}
    kv = attn.init_kv_cache(1, 32, torch.device("cpu"), torch.float32, shared)
    freqs_10 = qwen4.precompute_freqs_cis(attn.rotary_dim, pos_long[:, :10], cfg.rope_theta, rope_dims=cfg.mrope_section, interleaved_mrope=True, device="cpu")
    causal_10 = torch.full((10, 10), torch.finfo(torch.float32).min / 4).triu_(1)
    o_pre, kv = attn(x_long[:, :10], attention_mask=causal_10, freqs_cis=freqs_10, optimized_attention=opt_attn, past_key_value=kv, position_ids=pos_long[:, :10])
    kv.advance(10)
    outs = [o_pre]
    for t in range(10, 14):
        ft = qwen4.precompute_freqs_cis(attn.rotary_dim, pos_long[:, t : t + 1], cfg.rope_theta, rope_dims=cfg.mrope_section, interleaved_mrope=True, device="cpu")
        ot, kv = attn(x_long[:, t : t + 1], attention_mask=None, freqs_cis=ft, optimized_attention=opt_attn, past_key_value=kv, position_ids=pos_long[:, t : t + 1])
        kv.advance(1)
        outs.append(ot)
    out_inc = torch.cat(outs, dim=1)
    torch.testing.assert_close(out_inc, out_full, atol=1e-4, rtol=1e-4)

    # 3. Multimodal 3D M-RoPE pooling uses pool's FIRST member 3D position in sequence-rank order
    pos_3d = torch.tensor([
        [0, 1, 2, 2, 2, 2, 4, 5],  # T (image tokens at ranks 2..5 share T=2)
        [0, 1, 2, 2, 3, 3, 4, 5],  # H
        [0, 1, 2, 3, 2, 3, 4, 5],  # W
    ], dtype=torch.long)
    shared_3d = {}
    kv_3d = attn.init_kv_cache(1, 16, torch.device("cpu"), torch.float32, shared_3d)
    f_3d = qwen4.precompute_freqs_cis(attn.rotary_dim, pos_3d, cfg.rope_theta, rope_dims=cfg.mrope_section, interleaved_mrope=True, device="cpu")
    attn(x_short, attention_mask=causal_short, freqs_cis=f_3d, optimized_attention=opt_attn, past_key_value=kv_3d, position_ids=pos_3d)
    # Pool 1 covers ranks 4..7; its first member is rank 4 with 3D pos [2, 3, 2]
    assert kv_3d.pos_raw[:, 4].tolist() == [2, 3, 2]
    k_mean_p1 = kv_3d.k_raw[:, 4:8].mean(dim=1)
    k_norm_p1 = attn.indexer.k_layernorm(k_mean_p1).unsqueeze(1)
    f_p1 = attn._compute_pool_freqs(pos_3d[:, 4:5], torch.device("cpu"))
    k_ref_p1, _ = qwen4.apply_partial_rope(k_norm_p1, k_norm_p1, f_p1, attn.rotary_dim)
    torch.testing.assert_close(kv_3d.k_pool[:, 1], k_ref_p1.squeeze(1), atol=1e-5, rtol=1e-5)


def test_moe_3d_2d_normalization_shared_expert_and_dense():
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = qwen4.Qwen4Config(**_tiny_qwen4_config(num_experts=4))
    moe = qwen4.Qwen4SparseMoe(cfg, device="cpu", dtype=torch.float32, ops=ops)
    _init_random_weights(moe, seed=5)

    # Build a state dict with omitted `.weight` on fused 3D MoE tensors
    sd_no_suffix = {}
    for k, v in moe.state_dict().items():
        if k == "experts.gate_up_proj.weight":
            sd_no_suffix["model.layers.0.mlp.experts.gate_up_proj"] = v.clone()
        elif k == "experts.down_proj.weight":
            sd_no_suffix["model.layers.0.mlp.experts.down_proj"] = v.clone()
        else:
            sd_no_suffix[f"model.layers.0.mlp.{k}"] = v.clone()
    norm_3d = qwen4.normalize_state_dict(sd_no_suffix)
    assert "model.layers.0.mlp.experts.gate_up_proj.weight" in norm_3d
    assert "model.layers.0.mlp.experts.down_proj.weight" in norm_3d

    # Build equivalent split 2D per-expert state dict and verify identical normalization
    sd_2d = {k: v.clone() for k, v in sd_no_suffix.items() if "experts." not in k}
    gu = moe.experts.gate_up_proj.weight
    dn = moe.experts.down_proj.weight
    for e in range(cfg.num_experts):
        g_e, u_e = gu[e].chunk(2, dim=0)
        sd_2d[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = g_e.clone()
        sd_2d[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = u_e.clone()
        sd_2d[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = dn[e].clone()
    norm_2d = qwen4.normalize_state_dict(sd_2d)
    torch.testing.assert_close(norm_2d["model.layers.0.mlp.experts.gate_up_proj.weight"], norm_3d["model.layers.0.mlp.experts.gate_up_proj.weight"])
    torch.testing.assert_close(norm_2d["model.layers.0.mlp.experts.down_proj.weight"], norm_3d["model.layers.0.mlp.experts.down_proj.weight"])

    # Verify numerical forward vs manual softmax top-k renorm + sigmoid shared expert
    x = torch.randn(2, 3, cfg.hidden_size)
    out = moe(x)
    flat = x.reshape(-1, cfg.hidden_size)
    probs = F.softmax(F.linear(flat, moe.gate.weight), dim=-1)
    tw, ti = probs.topk(cfg.num_experts_per_tok, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True)
    ref_routed = torch.zeros_like(flat)
    for tok in range(flat.shape[0]):
        for s in range(cfg.num_experts_per_tok):
            e = int(ti[tok, s])
            g_e, u_e = gu[e].chunk(2, dim=0)
            h = F.silu(F.linear(flat[tok : tok + 1], g_e)) * F.linear(flat[tok : tok + 1], u_e)
            ref_routed[tok : tok + 1] += tw[tok, s] * F.linear(h, dn[e])
    ref_sh = torch.sigmoid(F.linear(x, moe.shared_expert_gate.weight)) * moe.shared_expert(x, norm=None)
    torch.testing.assert_close(out, ref_routed.view_as(x) + ref_sh, atol=1e-5, rtol=1e-5)


def test_ple_xor_hash_eos_rule_fp8_host_rows_and_dilated_conv():
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = qwen4.Qwen4Config(**_tiny_qwen4_config(ple=True))
    ple = qwen4.Qwen4PLE(cfg, device="cpu", dtype=torch.float32, ops=ops)
    _init_random_weights(ple, seed=6)

    # 1. Exact uint64 XOR hash with 45-bit multipliers + EOS cut rule:
    # Sequence: [5, 14 (eos), 7, 9] where eos=14.
    # At t=1 (token=14=eos): t_0=14 DOES NOT cut predecessor t_1=5! t_2 is missing -> cut -> 14.
    # At t=2 (token=7): t_0=7, t_1=14 (eos => cut!), t_2=14.
    mults = np.array([1 << 44 | 13, 1 << 43 | 29, 1 << 42 | 71], dtype=np.uint64)
    ple.ple_embedding.layer_multipliers.copy_(torch.from_numpy(mults.astype(np.int64)))
    ids = torch.tensor([[5, 14, 7, 9]], dtype=torch.long)
    rows, hist = ple.ple_embedding.hash_ngrams(ids, [])
    assert hist == [7, 9]

    def expected_row(window, n, h):
        mixed = np.uint64(0)
        for j in range(n):
            mixed ^= np.uint64(window[j]) * mults[j]
        return int(mixed % np.uint64(16)) + int(ple.ple_embedding.ngram_heads_offsets[h])

    # t=1 (t_0=14=eos, t_1=5 NOT cut, t_2=14 missing)
    assert int(rows[0, 1, 0]) == expected_row([14, 5, 14], 2, 0)
    assert int(rows[0, 1, 2]) == expected_row([14, 5, 14], 3, 2)
    # t=2 (t_0=7, t_1=14 cuts t_2 to 14)
    assert int(rows[0, 2, 2]) == expected_row([7, 14, 14], 3, 2)

    # 2. Dilated Conv1D (dilation=3) prefill vs incremental decode equivalence
    x = torch.randn(1, 8, cfg.hc_count, cfg.hidden_size)
    seq_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    out_full = ple(x, seq_ids, ple_state=None)

    hist_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
    ple_state = qwen4.PLEState(torch.zeros(1, cfg.hc_count * cfg.hidden_size, hist_len), None, 0, None, None)
    outs = []
    for t in range(8):
        ot = ple(x[:, t : t + 1], seq_ids[:, t : t + 1], ple_state=ple_state)
        ple_state.advance(1)
        outs.append(ot)
    torch.testing.assert_close(torch.cat(outs, dim=1), out_full, atol=1e-5, rtol=1e-5)

    # 3. Scalar-scale FP8 MixedPrecisionOps.Embedding.host_rows matches eager dequantize
    emb_ops = comfy.ops.mixed_precision_ops({"mixed_ops": True}, torch.float32, full_precision_mm=True)
    emb = emb_ops.Embedding(32, 16, device="cpu", dtype=torch.float32)
    raw = (torch.randn(32, 16) * 2.0).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.375], dtype=torch.float32)
    sd_fp8 = {
        "weight": raw,
        "weight_scale": scale,
        "comfy_quant": torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")), dtype=torch.uint8),
    }
    emb.load_state_dict(sd_fp8, strict=True)
    idx = torch.tensor([[0, 5, 31], [3, 12, 7]], dtype=torch.long)
    got = emb.host_rows(idx, out_dtype=torch.float32)
    expected = raw[idx].float() * scale
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def test_tokenizer_ignore_merges_and_chat_template():
    # 1. Prove ignore_merges=True emits single token "abcd" (6), while False emits ["ab"(4), "cd"(5)]
    tok_true = qwen4.Qwen4Tokenizer(tokenizer_data={"qwen4_tokenizer_json": _make_ignore_merges_tokenizer_json(True)})
    tok_false = qwen4.Qwen4Tokenizer(tokenizer_data={"qwen4_tokenizer_json": _make_ignore_merges_tokenizer_json(False)})
    assert [t[0] for t in tok_true.tokenize_with_weights("abcd")[0]] == [6]
    assert [t[0] for t in tok_false.tokenize_with_weights("abcd")[0]] == [4, 5]

    # 2. Compact <think>, reasoning_effort, tool role, continuation
    img_tok = qwen4.Qwen4ImageTokenizer(tokenizer_data={"qwen4_tokenizer_json": _make_ignore_merges_tokenizer_json(True)})
    assert img_tok.resolve_reasoning_effort(False, "default") == "off"
    assert img_tok.resolve_reasoning_effort(True, "default") == "high"
    assert img_tok.resolve_reasoning_effort(False, "xhigh") == "xhigh"
    assert img_tok.format_tool_turn("42") == "<|im_start|>tool\n42\n<|im_end|>\n"

    t_off = img_tok.tokenize_with_weights("hello", thinking=False)["qwen4"][0]
    dec_off = img_tok.qwen4.tokenizer.decode([t[0] for t in t_off], skip_special_tokens=False)
    assert "Reasoning effort is set to off." in dec_off
    assert dec_off.endswith("<think></think>")

    t_low = img_tok.tokenize_with_weights("hello", thinking=True, reasoning_effort="low")["qwen4"][0]
    dec_low = img_tok.qwen4.tokenizer.decode([t[0] for t in t_low], skip_special_tokens=False)
    assert "Reasoning effort is set to low." in dec_low
    assert dec_low.endswith("<think>") and not dec_low.endswith("<think>\n")

    t_cont = img_tok.tokenize_with_weights("hello", thinking=True, is_continuation=True)["qwen4"][0]
    dec_cont = img_tok.qwen4.tokenizer.decode([t[0] for t in t_cont], skip_special_tokens=False)
    assert "Reasoning effort" not in dec_cont

    # 3. decode(skip_special_tokens=True) preserves <think>/</think> even when marked special=True, while stripping <|im_end|>
    raw_tj = json.loads(_make_ignore_merges_tokenizer_json(True))
    for at in raw_tj.get("added_tokens", []):
        if at["content"] in ("<think>", "</think>"):
            at["special"] = True
    tok_sp = qwen4.Qwen4Tokenizer(tokenizer_data={"qwen4_tokenizer_json": json.dumps(raw_tj)})
    decoded = tok_sp.decode([19, 9, 20, 10, 14], skip_special_tokens=True)
    assert decoded == "<think>hello</think>world"

    # 4. TextGenerateV2 schema includes optional reasoning_effort combo
    schema = TextGenerateV2.GET_SCHEMA()
    re_input = next(i for i in schema.inputs if i.id == "reasoning_effort")
    assert re_input.optional and re_input.options == ["default", "off", "low", "high", "xhigh"]


@pytest.mark.parametrize("num_experts,ple", [(4, False), (0, False), (4, True)])
def test_end_to_end_sd_load_detect_generate_and_model_state_resume(tmp_path, num_experts, ple):
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _tiny_qwen4_config(num_experts=num_experts, ple=ple, vision=(num_experts > 0), mtp=(num_experts > 0 and not ple))
    model = qwen4.Qwen4(cfg, dtype=torch.float32, device="cpu", operations=ops)
    _init_random_weights(model, seed=10 + num_experts + int(ple))

    # Export to HF-style safetensors (VLM prefix for MoE, text-only prefix for Dense, omit `.weight` on fused 3D MoE)
    hf_sd = {}
    vlm = cfg["has_vision"]
    for k, v in model.state_dict().items():
        if k.startswith("model.lm_head."):
            hf_sd[k.replace("model.lm_head.", "lm_head.", 1)] = v.clone()
        elif k.startswith("model."):
            dst = k.replace("model.", "model.language_model.", 1) if vlm else k
            if dst.endswith(".mlp.experts.gate_up_proj.weight") or dst.endswith(".mlp.experts.down_proj.weight"):
                dst = dst[:-len(".weight")]
            elif ".ple.ple_embedding.ngram_embedding.weight_table." in dst:
                dst = dst.replace(".weight_table.", ".")
            hf_sd[dst] = v.clone()
        elif k.startswith("visual."):
            hf_sd[f"model.{k}"] = v.clone()
        else:
            hf_sd[k] = v.clone()

    # Detection must identify TEModel.QWEN4 (NOT QWEN35_*)
    assert comfy.sd.detect_te_model(hf_sd) == comfy.sd.TEModel.QWEN4

    meta = {
        "qwen4_tokenizer_json": _make_ignore_merges_tokenizer_json(True),
        "qwen4_config_json": json.dumps({
            "indexer_compress_ratio": cfg["indexer_compress_ratio"],
            "indexer_budget": cfg["indexer_budget"],
            "num_experts_per_tok": cfg["num_experts_per_tok"],
            "partial_rotary_factor": cfg["partial_rotary_factor"],
            "mrope_section": cfg["mrope_section"],
            "rope_theta": cfg["rope_theta"],
        }),
    }
    ckpt_path = tmp_path / f"qwen4_e{num_experts}_p{int(ple)}.safetensors"
    safetensors.torch.save_file(hf_sd, str(ckpt_path), metadata=meta)

    clip = comfy.sd.load_clip(
        [str(ckpt_path)],
        model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "initial_device": torch.device("cpu"), "dtype": torch.float32},
        disable_dynamic=True,
    )

    # Greedy generation over 12-token prompt (> indexer_budget=8, activating QSA!)
    prompt_tokens = {"qwen4": [[(i % 10 + 1, 1.0) for i in range(12)]]}
    full_ids = clip.generate(prompt_tokens, do_sample=False, max_length=6, seed=0)
    assert len(full_ids) == 6

    # Split generation across ModelState save/reload on disk: 3 tokens -> save -> load -> 3 more tokens
    state1 = ModelState()
    part1 = clip.generate(prompt_tokens, do_sample=False, max_length=3, seed=0, state=state1)
    state_file = tmp_path / f"state_e{num_experts}_p{int(ple)}.safetensors"
    state1.save(str(state_file))

    reloaded = ModelState.open(str(state_file), create="never")
    part2 = clip.generate({"qwen4": [[]]}, do_sample=False, max_length=3, seed=0, state=reloaded)
    assert part1 + part2 == full_ids

    # If MTP weights exist, verify Qwen4MTPHead forward pass
    if cfg["mtp"]:
        loaded_q4 = clip.cond_stage_model.qwen4.transformer
        assert loaded_q4.mtp is not None
        emb = torch.randn(1, 2, cfg["hidden_size"])
        hid_hc = torch.randn(1, 2, cfg["hc_count"], cfg["hidden_size"])
        pos = torch.arange(2).unsqueeze(0)
        freqs = loaded_q4.model.compute_freqs_cis(pos, torch.device("cpu"))
        out_mtp, hc_mtp = loaded_q4.mtp(emb, hid_hc, freqs, position_ids=pos)
        assert out_mtp.shape == (1, 2, cfg["hidden_size"])
        assert hc_mtp.shape == (1, 2, cfg["hc_count"], cfg["hidden_size"])


def test_sharded_host_embedding_multi_shard_and_fp8():
    ops = comfy.ops.mixed_precision_ops({"mixed_ops": True}, torch.float32, full_precision_mm=True)
    sharded = qwen4.ShardedHostEmbedding([12, 20], head_dim=8, fp8=True, device="cpu", dtype=torch.float32, ops=ops)
    w0 = (torch.randn(12, 8) * 1.5).to(torch.float8_e4m3fn)
    w1 = (torch.randn(20, 8) * 1.5).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.25], dtype=torch.float32)
    sharded.load_state_dict({
        "shard_0.weight": w0,
        "shard_1.weight": w1,
        "weight_scale": scale,
    }, strict=True)
    full = torch.cat([w0.float(), w1.float()], dim=0) * scale
    idx = torch.tensor([[0, 11, 12, 31], [5, 19, 25, 1]], dtype=torch.long)
    got = sharded.host_rows(idx, out_dtype=torch.float32)
    torch.testing.assert_close(got, full[idx], atol=1e-6, rtol=1e-6)


def test_fallback_tokenizer_from_qwen35_assets():
    tok = qwen4.Qwen4Tokenizer(tokenizer_data={})
    ids = [t[0] for t in tok.tokenize_with_weights("Hello world")[0]]
    assert len(ids) > 0
    decoded = tok.tokenizer.decode(ids, skip_special_tokens=False)
    assert "Hello world" in decoded


def test_qwen4_detect_dtype_and_vision_forward():
    # 1. qwen4_detect must infer dtype even though Qwen 4 has no model.norm.weight or input_layernorm.weight
    sd_bf16 = {
        "model.embed_tokens.weight": torch.zeros(32, 16, dtype=torch.bfloat16),
        "model.layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros(4, 16, dtype=torch.bfloat16),
        "model.layers.0.linear_attn.in_proj_qkv.weight": torch.zeros(48, 16, dtype=torch.bfloat16),
    }
    detected = qwen4.qwen4_detect(sd_bf16)
    assert detected["dtype_llama"] == torch.bfloat16

    # 2. Multimodal vision preprocess_embed + 3D M-RoPE + PLE image stand-in token
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _tiny_qwen4_config(num_experts=0, ple=True, vision=True)
    model = qwen4.Qwen4(cfg, dtype=torch.float32, device="cpu", operations=ops)
    _init_random_weights(model, seed=99)

    fake_img = torch.rand(1, 32, 32, 3, dtype=torch.float32)
    vis_embeds, grid = model.preprocess_embed({"type": "image", "data": fake_img}, device=torch.device("cpu"))
    assert vis_embeds is not None and grid is not None
    n_vis = vis_embeds.shape[0]
    # Assemble [text, <vision_start>, image_embeds..., <vision_end>, text]
    prefix_ids = torch.tensor([[1, 15]], dtype=torch.long)
    suffix_ids = torch.tensor([[16, 2]], dtype=torch.long)
    prefix_emb = model.model.embed_tokens(prefix_ids)
    suffix_emb = model.model.embed_tokens(suffix_ids)
    full_emb = torch.cat([prefix_emb, vis_embeds.unsqueeze(0), suffix_emb], dim=1)
    embeds_info = [{"type": "image", "index": 2, "size": n_vis, "extra": grid}]
    # PLE input_ids uses image stand-in token (17) over vision span
    full_ids = torch.cat([prefix_ids, torch.full((1, n_vis), 17, dtype=torch.long), suffix_ids], dim=1)
    out, _ = model(None, embeds=full_emb, embeds_info=embeds_info, input_ids=full_ids)
    assert out.shape == (1, 2 + n_vis + 2, cfg["hidden_size"])
    assert torch.isfinite(out).all()


def test_text_generate_v2_forwards_reasoning_effort():
    captured = {}

    class _DummyClip:
        def tokenize(self, text, **kwargs):
            captured["text"] = text
            captured["kwargs"] = kwargs
            return {"qwen4": [[(1, 1.0)]]}

        def generate(self, tokens, **kwargs):
            return [9]

        def decode(self, token_ids, **kwargs):
            return "hello"

    res = TextGenerateV2.execute(
        clip=_DummyClip(),
        prompt="hi",
        max_length=4,
        sampling_mode={"sampling_mode": "off"},
        image=None,
        thinking=True,
        reasoning_effort="low",
    )
    assert captured["kwargs"]["reasoning_effort"] == "low"
    assert captured["kwargs"]["is_continuation"] is False
    assert res.result[0] == "hello"

    # Continuation turn (model_state with existing metadata) must pass is_continuation=True so system/reasoning prompt is not duplicated
    cont_state = ModelState()
    cont_state.metadata["turn"] = 1
    TextGenerateV2.execute(
        clip=_DummyClip(),
        prompt="follow up",
        max_length=4,
        sampling_mode={"sampling_mode": "off"},
        image=None,
        thinking=True,
        reasoning_effort="low",
        model_state=cont_state,
    )
    assert captured["kwargs"]["is_continuation"] is True


def test_tied_lm_head_forward_logits_mtp_causality_0d_scale_and_small_budget():
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)

    # 1. Tied embeddings (lm_head=False): forward_logits must project through embed_tokens -> [B, S, vocab_size]
    cfg_tied = _tiny_qwen4_config(num_experts=0, ple=False, vision=False, mtp=True)
    cfg_tied["lm_head"] = False
    model = qwen4.Qwen4(cfg_tied, dtype=torch.float32, device="cpu", operations=ops)
    _init_random_weights(model, seed=101)
    assert not hasattr(model.model, "lm_head")
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    cache = model.create_cache(batch_size=1, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    logits, _ = model.forward_logits(ids, past_key_values=cache)
    assert logits.shape == (1, 4, cfg_tied["vocab_size"])
    hidden, _ = model.model(ids)
    expected_logits = F.linear(hidden, model.model.embed_tokens.weight)
    torch.testing.assert_close(logits, expected_logits, atol=1e-5, rtol=1e-5)

    # 2. Qwen4MTPHead.forward must be strictly causal for seq_len > 1
    emb1 = torch.randn(1, 3, cfg_tied["hidden_size"])
    hid1 = torch.randn(1, 3, cfg_tied["hc_count"], cfg_tied["hidden_size"])
    emb2 = emb1.clone()
    hid2 = hid1.clone()
    emb2[:, 2] += 5.0
    hid2[:, 2] -= 5.0
    pos = torch.arange(3).unsqueeze(0)
    freqs = model.model.compute_freqs_cis(pos, torch.device("cpu"))
    out1, _ = model.mtp(emb1, hid1, freqs, position_ids=pos)
    out2, _ = model.mtp(emb2, hid2, freqs, position_ids=pos)
    torch.testing.assert_close(out1[:, :2], out2[:, :2], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out1[:, 2], out2[:, 2])

    # 3. ShardedHostEmbedding accepts 0-D scalar weight_scale
    sharded = qwen4.ShardedHostEmbedding([8, 8], head_dim=4, fp8=True, device="cpu", dtype=torch.float32, ops=ops)
    sharded.load_state_dict({
        "shard_0.weight": torch.ones(8, 4, dtype=torch.float8_e4m3fn),
        "shard_1.weight": torch.full((8, 4), 2.0, dtype=torch.float8_e4m3fn),
        "weight_scale": torch.tensor(0.5, dtype=torch.float32),  # 0-D scalar
    }, strict=True)
    got = sharded.host_rows(torch.tensor([[0, 8]], dtype=torch.long), out_dtype=torch.float32)
    torch.testing.assert_close(got[0, 0], torch.full((4,), 0.5))
    torch.testing.assert_close(got[0, 1], torch.full((4,), 1.0))

    # 4. QSA with indexer_budget < compress_ratio safely falls back to dense attention (no IndexError)
    cfg_small_b = _tiny_qwen4_config(num_experts=0)
    cfg_small_b["indexer_compress_ratio"] = 4
    cfg_small_b["indexer_budget"] = 2
    attn = qwen4.Qwen4Attention(qwen4.Qwen4Config(**cfg_small_b), device="cpu", dtype=torch.float32, ops=ops)
    _init_random_weights(attn, seed=102)
    x = torch.randn(1, 6, cfg_small_b["hidden_size"])
    pos6 = torch.arange(6).unsqueeze(0)
    f6 = qwen4.precompute_freqs_cis(attn.rotary_dim, pos6, cfg_small_b["rope_theta"], rope_dims=cfg_small_b["mrope_section"], interleaved_mrope=True, device="cpu")
    opt_attn = qwen4.optimized_attention_for_device(torch.device("cpu"), mask=False, small_input=True)
    shared = {}
    kv = attn.init_kv_cache(1, 16, torch.device("cpu"), torch.float32, shared)
    o_pre, kv = attn(x[:, :5], freqs_cis=qwen4.precompute_freqs_cis(attn.rotary_dim, pos6[:, :5], cfg_small_b["rope_theta"], rope_dims=cfg_small_b["mrope_section"], interleaved_mrope=True, device="cpu"), optimized_attention=opt_attn, past_key_value=kv, position_ids=pos6[:, :5])
    kv.advance(5)
    o_dec, kv = attn(x[:, 5:6], freqs_cis=qwen4.precompute_freqs_cis(attn.rotary_dim, pos6[:, 5:6], cfg_small_b["rope_theta"], rope_dims=cfg_small_b["mrope_section"], interleaved_mrope=True, device="cpu"), optimized_attention=opt_attn, past_key_value=kv, position_ids=pos6[:, 5:6])
    assert torch.isfinite(o_pre).all() and torch.isfinite(o_dec).all()
