# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and live-GPU integration tests for W8A8-G32, IMMA prefill, INT8-sink5 KV cache,
parallel INT8 GQA prefill, and device-resident 256-expert MoE routing in ComfyUI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.llm_streaming_controls as lsc
import comfy.ops as comfy_ops
import comfy.sd as comfy_sd
import comfy.text_encoders.qwen4 as qwen4_mod


def _has_nvrtc_cuda_kernels() -> bool:
    if not torch.cuda.is_available():
        return False
    caps = lsc.detect_nvrtc_llm_kernels(torch.device("cuda"))
    return all(caps.values())


def _quantize_g32_ref(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = int(w.shape[0]), int(w.shape[1])
    sub = w.float().reshape(n, k // 32, 32)
    amax_h = sub.abs().amax(dim=-1).clamp(max=65504.0).to(torch.float16)
    amax_eff = amax_h.float()
    inv = torch.where(amax_eff > 0.0, 127.0 / amax_eff.clamp_min(1e-38), torch.zeros_like(amax_eff))
    w_i8 = torch.round(sub * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(n, k).contiguous()
    return w_i8, amax_h.contiguous()


def _quantize_per_channel_ref(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    amax = wf.abs().amax(dim=-1)
    sc = torch.where(amax > 0.0, amax / 127.0, torch.zeros_like(amax))
    inv = torch.where(amax > 0.0, 127.0 / amax.clamp_min(1e-38), torch.zeros_like(amax))
    w_i8 = torch.round(wf * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, sc.unsqueeze(1).contiguous()


def _build_synthetic_qwen4_checkpoint(path: Path) -> Path:
    """Write a compact, valid 2-layer Qwen4 safetensors checkpoint (GDN + QSA d=256,
    256 experts top-8, Group-32 INT8 lm_head, per-channel INT8 o_proj)."""
    torch.manual_seed(1234)
    vocab = 128
    hidden = 256
    hc_count = 4
    hc_lowrank = 32
    num_heads = 4
    num_kv_heads = 2
    head_dim = 256
    lin_k_heads = 4
    lin_v_heads = 8
    lin_dim = 64
    conv_k = 4
    num_experts = 256
    moe_inter = 64
    shared_inter = 64
    idx_heads = 2
    idx_dim = 64
    dtype = torch.bfloat16

    def _r(*shape, scale: float = 0.04, dt: torch.dtype = dtype) -> torch.Tensor:
        return (torch.randn(shape, dtype=torch.float32) * scale).to(dt)

    sd: dict[str, torch.Tensor] = {}
    sd["model.embed_tokens.weight"] = _r(vocab, hidden, scale=0.2)

    # Group-32 INT8 lm_head (auto-detected by MixedPrecisionOps.Linear)
    lm_w_f = _r(vocab, hidden, scale=0.1, dt=torch.float32)
    lm_q, lm_amax = _quantize_g32_ref(lm_w_f)
    sd["lm_head.weight"] = lm_q
    sd["lm_head.weight_scale"] = lm_amax
    sd["lm_head.comfy_quant"] = torch.tensor(
        list(json.dumps({"format": "w8a8_g32", "group_size": 32}).encode("utf-8")),
        dtype=torch.uint8,
    )

    def _add_hc(prefix: str, has_inject: bool) -> None:
        hc_dim = hc_count * hidden
        sd[f"{prefix}hc_norm.weight"] = torch.zeros((hc_count, hidden), dtype=dtype)
        sd[f"{prefix}input_mix_weight_down.weight"] = _r(hc_lowrank, hc_dim)
        sd[f"{prefix}input_mix_weight_up.weight"] = _r(hc_dim, hc_lowrank)
        if has_inject:
            sd[f"{prefix}block_inject_weight.weight"] = _r(hc_count, hc_dim)

    _add_hc("model.hyper_connection_mixer.", has_inject=False)

    conv_dim = lin_k_heads * lin_dim * 2 + lin_v_heads * lin_dim
    val_dim = lin_v_heads * lin_dim

    for li, ltype in enumerate(("linear_attention", "full_attention", "linear_attention")):
        lp = f"model.layers.{li}."
        _add_hc(f"{lp}attn_hyper_connection.", has_inject=True)
        _add_hc(f"{lp}mlp_hyper_connection.", has_inject=True)

        if ltype == "linear_attention":
            ap = f"{lp}linear_attn."
            sd[f"{ap}in_proj_qkv.weight"] = _r(conv_dim, hidden)
            sd[f"{ap}in_proj_z.weight"] = _r(val_dim, hidden)
            sd[f"{ap}in_proj_b.weight"] = _r(lin_v_heads, hidden)
            sd[f"{ap}in_proj_a.weight"] = _r(lin_v_heads, hidden)
            sd[f"{ap}out_proj.weight"] = _r(hidden, val_dim)
            sd[f"{ap}dt_bias"] = torch.zeros((lin_v_heads,), dtype=dtype)
            sd[f"{ap}A_log"] = torch.full((lin_v_heads,), -1.0, dtype=dtype)
            sd[f"{ap}conv1d.weight"] = _r(conv_dim, 1, conv_k)
            sd[f"{ap}norm.weight"] = torch.ones((lin_dim,), dtype=dtype)
        else:
            ap = f"{lp}self_attn."
            inner = num_heads * head_dim
            sd[f"{ap}q_proj.weight"] = _r(inner * 2, hidden)
            sd[f"{ap}k_proj.weight"] = _r(num_kv_heads * head_dim, hidden)
            sd[f"{ap}v_proj.weight"] = _r(num_kv_heads * head_dim, hidden)
            # Per-channel INT8 o_proj -> triggers w8a8_imma_dense on M >= 32 prefill
            op_f = _r(hidden, inner, scale=0.04, dt=torch.float32)
            op_q, op_sc = _quantize_per_channel_ref(op_f)
            sd[f"{ap}o_proj.weight"] = op_q
            sd[f"{ap}o_proj.weight_scale"] = op_sc
            sd[f"{ap}o_proj.comfy_quant"] = torch.tensor(
                list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")),
                dtype=torch.uint8,
            )
            sd[f"{ap}q_norm.weight"] = torch.zeros((head_dim,), dtype=dtype)
            sd[f"{ap}k_norm.weight"] = torch.zeros((head_dim,), dtype=dtype)
            sd[f"{ap}indexer.index_qk_proj.weight"] = _r((idx_heads + 1) * idx_dim, hidden)
            sd[f"{ap}indexer.q_layernorm.weight"] = torch.zeros((idx_dim,), dtype=dtype)
            sd[f"{ap}indexer.k_layernorm.weight"] = torch.zeros((idx_dim,), dtype=dtype)

        mp = f"{lp}mlp."
        sd[f"{mp}gate.weight"] = _r(num_experts, hidden, scale=0.2)
        sd[f"{mp}experts.gate_up_proj.weight"] = _r(num_experts, 2 * moe_inter, hidden, scale=0.05)
        sd[f"{mp}experts.down_proj.weight"] = _r(num_experts, hidden, moe_inter, scale=0.05)
        sd[f"{mp}shared_expert.gate_proj.weight"] = _r(shared_inter, hidden)
        sd[f"{mp}shared_expert.up_proj.weight"] = _r(shared_inter, hidden)
        sd[f"{mp}shared_expert.down_proj.weight"] = _r(hidden, shared_inter)
        sd[f"{mp}shared_expert_gate.weight"] = _r(1, hidden)

    cfg_meta = {
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "num_experts_per_tok": 8,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "stop_tokens": [0],
    }
    safetensors.torch.save_file(sd, str(path), metadata={"qwen4_config_json": json.dumps(cfg_meta)})
    return path


def test_w8a8_g32_autodetect_and_fallback_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    n, k = 64, 256
    w = torch.randn((n, k), dtype=torch.bfloat16)
    x = torch.randn((5, k), dtype=torch.bfloat16)
    bias = torch.randn((n,), dtype=torch.bfloat16)

    w_i8, w_amax = _quantize_g32_ref(w)
    adp = comfy_ops.Dp4aInt8LinearAdapter(w_i8, w_amax, bias=bias)
    assert adp.is_group32 is True
    assert adp.group_size == 32
    assert adp.scale_1d is None and adp.w_amax_f16 is not None

    # Explicit alias subclass enforces Group-32
    adp_alias = comfy_ops.W8A8G32LinearAdapter(w_i8, w_amax, bias=bias)
    assert adp_alias.is_group32 is True

    # Simulate older comfy-kitchen wheel (no NVRTC ops available)
    monkeypatch.setattr(comfy_ops, "_resolve_ck_nvrtc_op", lambda _name, _dev=None: None)
    y_fb = adp.forward(x)
    assert adp.w8a8_g32_calls == 0
    assert adp.pytorch_fallback_calls == 1

    w_deq = (w_i8.float().reshape(n, k // 32, 32) * (w_amax.float() / 127.0).unsqueeze(-1)).reshape(n, k)
    y_ref = torch.nn.functional.linear(x.float(), w_deq, bias.float())
    rel = float(((y_fb.float() - y_ref).norm() / y_ref.norm()).item())
    assert rel < 5e-3

    # Per-channel checkpoint auto-detected as non-Group-32
    w_pc_i8, w_pc_sc = _quantize_per_channel_ref(w)
    adp_pc = comfy_ops.Dp4aInt8LinearAdapter(w_pc_i8, w_pc_sc, bias=bias)
    assert adp_pc.is_group32 is False
    y_pc = adp_pc.forward(x)
    assert adp_pc.w8a8_imma_prefill_calls == 0
    assert adp_pc.pytorch_fallback_calls == 1
    y_pc_ref = torch.nn.functional.linear(x.float(), w_pc_i8.float() * w_pc_sc.float(), bias.float())
    assert float(((y_pc.float() - y_pc_ref).norm() / y_pc_ref.norm()).item()) < 5e-3


def test_kv_cache_mode_controls_and_fallback_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default is bf16; int8_sink5 is opt-in; unknown modes rejected
    ctrl_default = lsc.LlmBridgeControls()
    assert ctrl_default.kv_cache_mode == "bf16"
    ctrl_sink5 = lsc.LlmBridgeControls(kv_cache_mode="int8_sink5")
    assert ctrl_sink5.kv_cache_mode == "int8_sink5"
    with pytest.raises(ValueError, match="Unsupported kv_cache_mode"):
        lsc.LlmBridgeControls(kv_cache_mode="invalid_mode")

    # Fallback path without NVRTC ops runs cleanly on CPU and matches exact FP32 reference
    monkeypatch.setattr(lsc, "resolve_comfy_kitchen_nvrtc_op", lambda _name, device=None: None)
    torch.manual_seed(21)
    h_q, h_kv, d, s_sink, s_tail = 8, 2, 256, 5, 24
    q = torch.randn((s_sink + s_tail, h_q, d), dtype=torch.bfloat16)
    k = torch.randn((h_kv, s_sink + s_tail, d), dtype=torch.bfloat16)
    v = torch.randn((h_kv, s_sink + s_tail, d), dtype=torch.bfloat16)
    k[:, :s_sink] *= 8.0  # strong sink keys
    k_i8, k_sc = lsc.quantize_kv_int8_butterfly(k[:, s_sink:])
    v_i8, v_sc = lsc.quantize_kv_int8_butterfly(v[:, s_sink:])

    counters = qwen4_mod.Qwen4ExecutionCounters()
    out_fb = lsc.gqa_d256_int8_sink5_attention(
        q, k[:, :s_sink], v[:, :s_sink], k_i8, k_sc, v_i8, v_sc, start=0, counters=counters
    )
    assert counters.gqa_sink5_merge_calls == 0
    assert counters.gqa_i8_prefill_calls == 0
    k_deq = torch.cat([k[:, :s_sink].float(), lsc.dequantize_kv_int8_butterfly(k_i8, k_sc)], dim=1)
    v_deq = torch.cat([v[:, :s_sink].float(), lsc.dequantize_kv_int8_butterfly(v_i8, v_sc)], dim=1)
    ref = lsc._gqa_causal_fp32_reference(q, k_deq, v_deq, start=0, scale=d ** -0.5)
    assert torch.allclose(out_fb.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_qwen4_fallback_without_nvrtc_ops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify full Qwen4 load + generate runs cleanly with zero errors when optional NVRTC ops are absent."""
    monkeypatch.setattr(comfy_ops, "_resolve_ck_nvrtc_op", lambda _name, _dev=None: None)
    monkeypatch.setattr(lsc, "resolve_comfy_kitchen_nvrtc_op", lambda _name, device=None: None)

    ckpt = _build_synthetic_qwen4_checkpoint(tmp_path / "qwen4_fallback.safetensors")
    clip = comfy_sd.load_clip([str(ckpt)], embedding_directory=None)
    adapter = qwen4_mod.Qwen4ExecutionAdapter(clip)
    adapter.enable_dp4a_int8_adapters()
    res = adapter.stream_generate_tokens(
        list(range(1, 13)),
        max_new_tokens=3,
        device=torch.device("cpu"),
        kv_cache_mode="int8_sink5",
    )
    assert res["completed"] is True
    assert len(res["generated_token_ids"]) == 3
    c = res["execution_counters"]
    assert c["forward_calls"] == 3
    assert c["moe_layers_executed"] == 9
    assert c["w8a8_g32_calls"] == 0
    assert c["w8a8_imma_prefill_calls"] == 0
    assert c["gqa_sink5_merge_calls"] == 0
    assert c["gqa_i8_prefill_calls"] == 0
    assert c["device_route_compact_calls"] == 0


@pytest.mark.skipif(not _has_nvrtc_cuda_kernels(), reason="Requires live CUDA GPU with comfy-kitchen NVRTC ops")
def test_live_cuda_w8a8_g32_parity_and_batch_invariance() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)
    n, k = 128, 512
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    bias = torch.randn((n,), dtype=torch.bfloat16, device=device)
    x = torch.randn((16, k), dtype=torch.bfloat16, device=device)

    adp = comfy_ops.W8A8G32LinearAdapter.from_float_weight(w, bias=bias, group_size=32)
    assert adp.is_group32 is True
    counters = qwen4_mod.Qwen4ExecutionCounters()

    y_batch = adp.forward(x, counters=counters)
    y_m1 = adp.forward(x[:1], counters=counters)
    assert adp.w8a8_g32_calls == 2
    assert counters.w8a8_g32_calls == 2

    # Bitwise M=1 == M=B invariant
    assert torch.equal(y_m1[0], y_batch[0])

    # Numerical parity against exact FP32 reference
    y_ref = torch.nn.functional.linear(x.float(), w.float(), bias.float())
    cos = float(torch.nn.functional.cosine_similarity(y_batch.float().reshape(-1), y_ref.reshape(-1), dim=0).item())
    rel = float(((y_batch.float() - y_ref).norm() / y_ref.norm()).item())
    assert cos > 0.999
    assert rel < 0.02


@pytest.mark.skipif(not _has_nvrtc_cuda_kernels(), reason="Requires live CUDA GPU with comfy-kitchen NVRTC ops")
def test_live_cuda_w8a8_imma_prefill_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    torch.manual_seed(99)
    n, k = 128, 256
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    bias = torch.randn((n,), dtype=torch.bfloat16, device=device)
    w_i8, w_sc = _quantize_per_channel_ref(w)

    adp = comfy_ops.Dp4aInt8LinearAdapter(w_i8, w_sc, bias=bias)
    assert adp.is_group32 is False
    counters = qwen4_mod.Qwen4ExecutionCounters()

    # Large-M prefill (M >= 32, K % 32 == 0, sm >= 8.0) -> w8a8_imma_dense
    x_prefill = torch.randn((64, k), dtype=torch.bfloat16, device=device)
    y_imma = adp.forward(x_prefill, counters=counters)
    assert adp.w8a8_imma_prefill_calls == 1
    assert counters.w8a8_imma_prefill_calls == 1

    y_ref = torch.nn.functional.linear(x_prefill.float(), w_i8.float() * w_sc.float(), bias.float())
    cos = float(torch.nn.functional.cosine_similarity(y_imma.float().reshape(-1), y_ref.reshape(-1), dim=0).item())
    assert cos > 0.999

    # Small-M decode (M < 32) -> automatic DP4A fallback (imma counter unchanged)
    x_dec = torch.randn((4, k), dtype=torch.bfloat16, device=device)
    y_dec = adp.forward(x_dec, counters=counters)
    assert adp.w8a8_imma_prefill_calls == 1
    assert adp.w8a8_dp4a_fallback_calls == 1
    y_dec_ref = torch.nn.functional.linear(x_dec.float(), w_i8.float() * w_sc.float(), bias.float())
    assert float(torch.nn.functional.cosine_similarity(y_dec.float().reshape(-1), y_dec_ref.reshape(-1), dim=0).item()) > 0.999

    # Simulated sm_75 -> automatic DP4A fallback (no IMMA)
    real_props = torch.cuda.get_device_properties(device)
    fake_props = SimpleNamespace(major=7, minor=5, multi_processor_count=real_props.multi_processor_count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev=None: fake_props)
    y_sm75 = adp.forward(x_prefill, counters=counters)
    assert adp.w8a8_imma_prefill_calls == 1
    assert adp.w8a8_dp4a_fallback_calls == 2
    assert torch.allclose(y_sm75.float(), y_imma.float(), atol=5e-2, rtol=5e-2)
    monkeypatch.undo()

    # Odd K (K % 32 != 0, K % 4 == 0) -> automatic DP4A fallback (no IMMA)
    w_odd = torch.randn((64, 44), dtype=torch.bfloat16, device=device)
    w_odd_i8, w_odd_sc = _quantize_per_channel_ref(w_odd)
    adp_odd = comfy_ops.Dp4aInt8LinearAdapter(w_odd_i8, w_odd_sc)
    x_odd = torch.randn((40, 44), dtype=torch.bfloat16, device=device)
    y_odd = adp_odd.forward(x_odd)
    assert adp_odd.w8a8_imma_prefill_calls == 0
    assert adp_odd.w8a8_dp4a_fallback_calls == 1
    y_odd_ref = torch.nn.functional.linear(x_odd.float(), w_odd_i8.float() * w_odd_sc.float())
    assert float(torch.nn.functional.cosine_similarity(y_odd.float().reshape(-1), y_odd_ref.reshape(-1), dim=0).item()) > 0.999


@pytest.mark.skipif(not _has_nvrtc_cuda_kernels(), reason="Requires live CUDA GPU with comfy-kitchen NVRTC ops")
def test_live_cuda_int8_sink5_merge_and_qgrid_prefill_parity() -> None:
    device = torch.device("cuda")
    torch.manual_seed(77)
    h_q, h_kv, d = 16, 2, 256
    s_sink = 5
    s_tail = 59
    total = s_sink + s_tail

    q_all = torch.randn((total, h_q, d), dtype=torch.bfloat16, device=device)
    k_all = torch.randn((h_kv, total, d), dtype=torch.bfloat16, device=device)
    v_all = torch.randn((h_kv, total, d), dtype=torch.bfloat16, device=device)
    # Inject strong attention-sink outliers in the first 5 tokens
    k_all[:, :s_sink] *= 6.0
    v_all[:, :s_sink] *= 2.5

    k_sink, v_sink = k_all[:, :s_sink].contiguous(), v_all[:, :s_sink].contiguous()
    k_i8, k_sc = lsc.quantize_kv_int8_butterfly(k_all[:, s_sink:])
    v_i8, v_sc = lsc.quantize_kv_int8_butterfly(v_all[:, s_sink:])

    counters = qwen4_mod.Qwen4ExecutionCounters()

    # 1. Causal prefill starting at pos 0 (straddling 5-key BF16 sink + 59-key INT8 tail)
    out_prefill = lsc.gqa_d256_int8_sink5_attention(
        q_all, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, start=0, counters=counters
    )
    assert counters.gqa_i8_prefill_calls == 1
    assert counters.gqa_sink5_merge_calls == 1

    ref_prefill = lsc._gqa_causal_fp32_reference(q_all, k_all, v_all, start=0, scale=d ** -0.5)
    cos_pre = float(
        torch.nn.functional.cosine_similarity(out_prefill.float().reshape(-1), ref_prefill.float().reshape(-1), dim=0).item()
    )
    assert cos_pre > 0.999

    # 2. Single-token decode past sink prefix
    q_dec = torch.randn((1, h_q, d), dtype=torch.bfloat16, device=device)
    out_dec = lsc.gqa_d256_int8_sink5_attention(
        q_dec, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, start=total - 1, counters=counters
    )
    assert counters.gqa_sink5_merge_calls == 2
    ref_dec = lsc._gqa_causal_fp32_reference(q_dec, k_all, v_all, start=total - 1, scale=d ** -0.5)
    cos_dec = float(
        torch.nn.functional.cosine_similarity(out_dec.float().reshape(-1), ref_dec.float().reshape(-1), dim=0).item()
    )
    assert cos_dec > 0.999

    # 3. Multi-token speculative decode (M=4) past sink prefix
    q_spec = torch.randn((4, h_q, d), dtype=torch.bfloat16, device=device)
    out_spec = lsc.gqa_d256_int8_sink5_attention(
        q_spec, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, start=total - 4, counters=counters
    )
    assert counters.gqa_i8_prefill_calls == 2
    assert counters.gqa_sink5_merge_calls == 3
    ref_spec = lsc._gqa_causal_fp32_reference(q_spec, k_all, v_all, start=total - 4, scale=d ** -0.5)
    cos_spec = float(
        torch.nn.functional.cosine_similarity(out_spec.float().reshape(-1), ref_spec.float().reshape(-1), dim=0).item()
    )
    assert cos_spec > 0.999


@pytest.mark.skipif(not _has_nvrtc_cuda_kernels(), reason="Requires live CUDA GPU with comfy-kitchen NVRTC ops")
def test_live_cuda_device_route_compact_parity_and_router_perturbation(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    torch.manual_seed(55)
    ops_cls = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = qwen4_mod.Qwen4Config(
        hidden_size=128,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    moe = qwen4_mod.Qwen4SparseMoe(cfg, device=device, dtype=torch.bfloat16, ops=ops_cls)
    with torch.no_grad():
        moe.gate.weight = torch.nn.Parameter(torch.randn((256, 128), device=device, dtype=torch.bfloat16) * 0.2, requires_grad=False)
        moe.experts.gate_up_proj.weight = torch.nn.Parameter(
            torch.randn((256, 128, 128), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.experts.down_proj.weight = torch.nn.Parameter(
            torch.randn((256, 128, 64), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert.gate_proj.weight = torch.nn.Parameter(
            torch.randn((64, 128), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert.up_proj.weight = torch.nn.Parameter(
            torch.randn((64, 128), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert.down_proj.weight = torch.nn.Parameter(
            torch.randn((128, 64), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert_gate.weight = torch.nn.Parameter(
            torch.randn((1, 128), device=device, dtype=torch.bfloat16) * 0.1, requires_grad=False
        )

    counters = qwen4_mod.Qwen4ExecutionCounters()
    moe._exec_counters = counters
    x = torch.randn((1, 6, 128), device=device, dtype=torch.bfloat16)

    y_compact = moe(x)
    assert counters.device_route_compact_calls == 1

    # Compare against exact fallback (route op disabled)
    monkeypatch.setattr(lsc, "resolve_comfy_kitchen_nvrtc_op", lambda _name, device=None: None)
    y_fallback = moe(x)
    assert counters.device_route_compact_calls == 1
    monkeypatch.undo()

    rel = float(((y_compact.float() - y_fallback.float()).norm() / y_fallback.float().norm()).item())
    assert rel < 1e-2

    # Router perturbation sensitivity: flipping router logits must change live routed output
    with torch.no_grad():
        moe.gate.weight.neg_()
    y_perturbed = moe(x)
    assert counters.device_route_compact_calls == 2
    diff = float(((y_perturbed.float() - y_compact.float()).norm() / y_compact.float().norm()).item())
    assert diff > 0.05, f"Expected router perturbation to alter output, got rel diff {diff}"


@pytest.mark.skipif(not _has_nvrtc_cuda_kernels(), reason="Requires live CUDA GPU with comfy-kitchen NVRTC ops")
def test_live_cuda_graph_capture_and_replay_all_wired_paths() -> None:
    """Verify CUDA Graph capture + multi-step replay with updated inputs across all wired ops."""
    device = torch.device("cuda")
    torch.manual_seed(314)

    # 1. W8A8-G32 adapter
    w_g32 = torch.randn((128, 256), device=device, dtype=torch.bfloat16)
    adp_g32 = comfy_ops.W8A8G32LinearAdapter.from_float_weight(w_g32, group_size=32)

    # 2. Per-channel W8A8 IMMA prefill adapter (M=32)
    w_pc = torch.randn((128, 256), device=device, dtype=torch.bfloat16)
    w_pc_i8, w_pc_sc = _quantize_per_channel_ref(w_pc)
    adp_imma = comfy_ops.Dp4aInt8LinearAdapter(w_pc_i8, w_pc_sc)

    # 3. INT8-sink5 decode tensors (M=1, S_sink=5, S_tail=32)
    k_all = torch.randn((2, 37, 256), device=device, dtype=torch.bfloat16)
    v_all = torch.randn((2, 37, 256), device=device, dtype=torch.bfloat16)
    k_sink, v_sink = k_all[:, :5].contiguous(), v_all[:, :5].contiguous()
    k_i8, k_sc = lsc.quantize_kv_int8_butterfly(k_all[:, 5:])
    v_i8, v_sc = lsc.quantize_kv_int8_butterfly(v_all[:, 5:])

    # 4. 256-expert Qwen4SparseMoe (zero-sync device_route_compact_256 path)
    ops_cls = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = qwen4_mod.Qwen4Config(
        hidden_size=128,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    moe = qwen4_mod.Qwen4SparseMoe(cfg, device=device, dtype=torch.bfloat16, ops=ops_cls)
    with torch.no_grad():
        moe.gate.weight = torch.nn.Parameter(torch.randn((256, 128), device=device, dtype=torch.bfloat16) * 0.2, requires_grad=False)
        moe.experts.gate_up_proj.weight = torch.nn.Parameter(
            torch.randn((256, 128, 128), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.experts.down_proj.weight = torch.nn.Parameter(
            torch.randn((256, 128, 64), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert.gate_proj.weight = torch.nn.Parameter(
            torch.randn((64, 128), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert.up_proj.weight = torch.nn.Parameter(
            torch.randn((64, 128), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert.down_proj.weight = torch.nn.Parameter(
            torch.randn((128, 64), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False
        )
        moe.shared_expert_gate.weight = torch.nn.Parameter(
            torch.randn((1, 128), device=device, dtype=torch.bfloat16) * 0.1, requires_grad=False
        )

    # Static buffers for graph capture
    x_g32_buf = torch.randn((4, 256), device=device, dtype=torch.bfloat16)
    x_imma_buf = torch.randn((32, 256), device=device, dtype=torch.bfloat16)
    q_sink_buf = torch.randn((1, 8, 256), device=device, dtype=torch.bfloat16)
    x_moe_buf = torch.randn((1, 2, 128), device=device, dtype=torch.bfloat16)

    def _run_step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o1 = adp_g32.forward(x_g32_buf)
        o2 = adp_imma.forward(x_imma_buf)
        o3 = lsc.gqa_d256_int8_sink5_attention(
            q_sink_buf, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, start=36
        )
        o4 = moe(x_moe_buf)
        return o1, o2, o3, o4

    # Warmup on side stream before CUDA Graph capture
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        _run_step()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out1, out2, out3, out4 = _run_step()

    # Mutate static inputs and replay -> must match fresh eager run
    x_g32_buf.copy_(torch.randn_like(x_g32_buf))
    x_imma_buf.copy_(torch.randn_like(x_imma_buf))
    q_sink_buf.copy_(torch.randn_like(q_sink_buf))
    x_moe_buf.copy_(torch.randn_like(x_moe_buf))
    g.replay()
    torch.cuda.synchronize(device)

    e1, e2, e3, e4 = _run_step()
    torch.cuda.synchronize(device)
    assert torch.equal(out1, e1)
    assert torch.equal(out2, e2)
    assert torch.equal(out3, e3)
    assert torch.allclose(out4.float(), e4.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not _has_nvrtc_cuda_kernels(), reason="Requires live CUDA GPU with comfy-kitchen NVRTC ops")
def test_live_cuda_qwen4_load_clip_e2e_generate_all_counters(tmp_path: Path) -> None:
    """Real comfy.sd.load_clip -> Qwen4ExecutionAdapter E2E load & generate proving all 5 live counters > 0."""
    device = torch.device("cuda")
    ckpt = _build_synthetic_qwen4_checkpoint(tmp_path / "qwen4_e2e_cuda.safetensors")

    clip = comfy_sd.load_clip([str(ckpt)], embedding_directory=None)
    qwen4_model = clip.cond_stage_model.qwen4.transformer
    qwen4_model.to(device=device)

    adapter = qwen4_mod.Qwen4ExecutionAdapter(clip)
    n_attached = adapter.enable_dp4a_int8_adapters()
    assert n_attached >= 2  # Group-32 lm_head + per-channel o_proj

    # 36-token prompt (> 32 -> triggers IMMA prefill & q_grid INT8 prefill & sink5 merge & G32 lm_head & device_route_compact)
    prompt_ids = [1 + (i % 100) for i in range(36)]
    res_sink5 = adapter.stream_generate_tokens(
        prompt_ids,
        max_new_tokens=4,
        device=device,
        kv_cache_mode="int8_sink5",
    )
    assert res_sink5["completed"] is True
    assert len(res_sink5["generated_token_ids"]) == 4
    assert all(0 <= tid < 128 for tid in res_sink5["generated_token_ids"])

    c = res_sink5["execution_counters"]
    assert c["w8a8_g32_calls"] > 0, f"Expected live W8A8-G32 calls > 0, got {c}"
    assert c["w8a8_imma_prefill_calls"] > 0, f"Expected live IMMA prefill calls > 0, got {c}"
    assert c["gqa_sink5_merge_calls"] > 0, f"Expected live GQA sink5 merge calls > 0, got {c}"
    assert c["gqa_i8_prefill_calls"] > 0, f"Expected live GQA INT8 prefill calls > 0, got {c}"
    assert c["device_route_compact_calls"] > 0, f"Expected live device_route_compact calls > 0, got {c}"

    # Verify default bf16 KV cache mode also works cleanly on the same loaded model
    adapter.counters.reset()
    res_bf16 = adapter.stream_generate_tokens(
        prompt_ids,
        max_new_tokens=4,
        device=device,
        kv_cache_mode="bf16",
    )
    assert res_bf16["completed"] is True
    assert len(res_bf16["generated_token_ids"]) == 4
    c_bf16 = res_bf16["execution_counters"]
    assert c_bf16["gqa_sink5_merge_calls"] == 0
    assert c_bf16["gqa_i8_prefill_calls"] == 0
    assert c_bf16["w8a8_g32_calls"] > 0
    assert c_bf16["w8a8_imma_prefill_calls"] > 0
    assert c_bf16["device_route_compact_calls"] > 0


@pytest.mark.skipif(not _has_nvrtc_cuda_kernels(), reason="Requires live CUDA GPU with comfy-kitchen NVRTC ops")
def test_live_cuda_dyn2tier_moe_with_device_route_compact() -> None:
    """Verify Qwen4SparseMoe with a 256-expert Dyn NVFP4 bank dispatches device_route_compact_256 + grouped MoE."""
    device = torch.device("cuda")
    torch.manual_seed(2026)
    ops_cls = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    hidden, mid = 256, 256
    cfg = qwen4_mod.Qwen4Config(
        hidden_size=hidden,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=mid,
        shared_expert_intermediate_size=mid,
    )
    moe = qwen4_mod.Qwen4SparseMoe(cfg, device=device, dtype=torch.bfloat16, ops=ops_cls)
    with torch.no_grad():
        moe.gate.weight = torch.nn.Parameter(torch.randn((256, hidden), device=device, dtype=torch.bfloat16) * 0.2, requires_grad=False)
        moe.shared_expert.gate_proj.weight = torch.nn.Parameter(torch.randn((mid, hidden), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False)
        moe.shared_expert.up_proj.weight = torch.nn.Parameter(torch.randn((mid, hidden), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False)
        moe.shared_expert.down_proj.weight = torch.nn.Parameter(torch.randn((hidden, mid), device=device, dtype=torch.bfloat16) * 0.05, requires_grad=False)
        moe.shared_expert_gate.weight = torch.nn.Parameter(torch.randn((1, hidden), device=device, dtype=torch.bfloat16) * 0.1, requires_grad=False)

    tier_mask = torch.ones((256,), dtype=torch.uint8, device=device)
    w4_ids = torch.arange(256, dtype=torch.int16, device=device)
    st_ids = torch.empty((0,), dtype=torch.int16, device=device)

    gu_bank = comfy_ops.Dyn2TierExpertBank(
        num_experts=256,
        out_features=2 * mid,
        in_features=hidden,
        tier_mask=tier_mask,
        w4_expert_ids=w4_ids,
        st16_expert_ids=st_ids,
        w4_qdata=torch.randint(0, 256, (256, 2 * mid, hidden // 2), dtype=torch.uint8, device=device),
        w4_block_scale=torch.full((256, 2 * mid, hidden // 16), 0.25, dtype=torch.float8_e4m3fn, device=device),
        w4_global_scale=torch.full((256,), 0.05, dtype=torch.float32, device=device),
        st16_tiles=None,
    )
    dn_bank = comfy_ops.Dyn2TierExpertBank(
        num_experts=256,
        out_features=hidden,
        in_features=mid,
        tier_mask=tier_mask,
        w4_expert_ids=w4_ids,
        st16_expert_ids=st_ids,
        w4_qdata=torch.randint(0, 256, (256, hidden, mid // 2), dtype=torch.uint8, device=device),
        w4_block_scale=torch.full((256, hidden, mid // 16), 0.25, dtype=torch.float8_e4m3fn, device=device),
        w4_global_scale=torch.full((256,), 0.05, dtype=torch.float32, device=device),
        st16_tiles=None,
    )
    moe.experts.gate_up_proj.dyn_bank = gu_bank
    moe.experts.gate_up_proj.weight = torch.nn.Parameter(gu_bank.w4_qdata, requires_grad=False)
    moe.experts.down_proj.dyn_bank = dn_bank
    moe.experts.down_proj.weight = torch.nn.Parameter(dn_bank.w4_qdata, requires_grad=False)

    counters = qwen4_mod.Qwen4ExecutionCounters()
    moe._exec_counters = counters
    x = torch.randn((1, 4, hidden), device=device, dtype=torch.bfloat16)
    out = moe(x)
    assert out.shape == (1, 4, hidden)
    assert torch.isfinite(out).all()
    assert counters.device_route_compact_calls == 1
    assert counters.dyn_moe_dispatches == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA device")
def test_cuda_graceful_fallback_without_optional_kernels(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify CUDA Qwen4 E2E load + generate runs cleanly when optional NVRTC kernels are absent."""
    monkeypatch.setattr(comfy_ops, "_resolve_ck_nvrtc_op", lambda _name, _dev=None: None)
    monkeypatch.setattr(lsc, "resolve_comfy_kitchen_nvrtc_op", lambda _name, device=None: None)

    device = torch.device("cuda")
    ckpt = _build_synthetic_qwen4_checkpoint(tmp_path / "qwen4_cuda_fb.safetensors")
    clip = comfy_sd.load_clip([str(ckpt)], embedding_directory=None)
    clip.cond_stage_model.qwen4.transformer.to(device=device)
    adapter = qwen4_mod.Qwen4ExecutionAdapter(clip)
    adapter.enable_dp4a_int8_adapters()
    res = adapter.stream_generate_tokens(
        [1 + (i % 100) for i in range(16)],
        max_new_tokens=3,
        device=device,
        kv_cache_mode="int8_sink5",
    )
    assert res["completed"] is True
    assert len(res["generated_token_ids"]) == 3
    c = res["execution_counters"]
    assert c["w8a8_g32_calls"] == 0
    assert c["w8a8_imma_prefill_calls"] == 0
    assert c["gqa_sink5_merge_calls"] == 0
    assert c["gqa_i8_prefill_calls"] == 0
    assert c["device_route_compact_calls"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA device")
def test_int8_sink5_whole_model_cuda_graph_parity_and_short_prompt_transition() -> None:
    """Verify int8_sink5 whole-model CUDA Graph matches eager parity across <5 eager -> >=5 graph transition & hot Run 2."""
    torch.manual_seed(53)
    device = torch.device("cuda:0")
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = {
        "vocab_size": 256,
        "hidden_size": 128,
        "hc_count": 4,
        "hc_lowrank": 32,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "mrope_section": [11, 11, 10],
        "indexer_n_heads": 2,
        "indexer_head_dim": 64,
        "indexer_compress_ratio": 4,
        "indexer_budget": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "conv_kernel_size": 4,
        "num_experts": 0,
        "intermediate_size": 256,
        "ple_layer_idx": -1,
        "lm_head": True,
        "mtp": False,
        "has_vision": False,
        "stop_tokens": [0, 1],
        "kv_cache_mode": "int8_sink5",
    }

    def _init_weights(model: torch.nn.Module) -> None:
        with torch.no_grad():
            for mod in model.modules():
                if hasattr(mod, "in_features") and hasattr(mod, "out_features") and not hasattr(mod, "weight"):
                    mod.weight = torch.nn.Parameter(
                        torch.randn(mod.out_features, mod.in_features, device=device, dtype=torch.bfloat16) * 0.02,
                        requires_grad=False,
                    )
            for p in model.parameters():
                if not p.is_meta and p.dtype in (torch.float32, torch.float16, torch.bfloat16):
                    p.normal_(0.0, 0.02)

    model_e = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=ops)
    _init_weights(model_e)
    with torch.no_grad():
        model_e.model.lm_head.weight.mul_(5.0)
    model_e.model.enable_block_cuda_graphs = False
    model_e.model.enable_whole_model_cuda_graph = False

    model_g = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=ops)
    _init_weights(model_g)
    model_g.load_state_dict(model_e.state_dict(), strict=True)
    model_g.model.enable_block_cuda_graphs = True
    model_g.model.enable_whole_model_cuda_graph = True
    model_g.persist_cuda_graphs = True
    counters = qwen4_mod.attach_qwen4_execution_counters(model_g)

    # Short prompt (len=3 < sink_len=5): steps at past_len=3,4 run eager, then past_len>=5 captures & replays whole-model graph!
    prompt_ids = torch.tensor([[5, 9, 13]], dtype=torch.long, device=device)
    with torch.inference_mode():
        prompt_emb = model_e.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        toks_e = model_e.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=10,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        toks_g1 = model_g.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=10,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert len(toks_e) == 10 and len(toks_g1) == 10
        assert toks_g1 == toks_e
        assert counters.whole_graph_captures == 1
        assert counters.whole_graph_replays >= 4

        # Hot Run 2 (prompt len=7 >= sink_len=5): ZERO recaptures!
        captures_before = counters.whole_graph_captures
        replays_before = counters.whole_graph_replays
        prompt_long = torch.tensor([[5, 9, 13, 17, 21, 25, 29]], dtype=torch.long, device=device)
        emb_long = model_e.model.embed_tokens(prompt_long, out_dtype=torch.bfloat16)
        toks_e2 = model_e.generate(
            embeds=emb_long,
            do_sample=False,
            max_length=8,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        toks_g2 = model_g.generate(
            embeds=emb_long,
            do_sample=False,
            max_length=8,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert toks_g2 == toks_e2
        assert counters.whole_graph_captures == captures_before
        assert counters.whole_graph_replays == replays_before + 7

