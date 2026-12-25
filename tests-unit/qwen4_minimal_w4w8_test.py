"""Focused unit tests for minimal W4/W8 Qwen4 support directly off master.

Covers:
1. Qwen4 CLIPLoader type, TEModel detection, TextGenerateV2 continuation wiring,
   and BaseGenerate.logits() override.
2. Host-only PLE (_comfy_host_only) CPU residency and ModelPatcher.model_size() exclusion.
3. W8A8-G32 (Dp4aInt8LinearAdapter): scale_is_amax=True/False, _apply rebind,
   state_dict roundtrip, weight_function/autograd safety, and shared G32 quant.
4. Single-tier NVFP4 MoEExperts (Nvfp4ExpertBank): layout conversion, state_dict
   roundtrip, PyTorch reference, and optional nvfp4_moe_grouped_dp4a_ws dispatch.
5. torch.inference_mode() safety and auto resident block CUDA Graphs parity & invalidation.
"""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

cli_args.cpu = not torch.cuda.is_available()
import comfy.model_management as mm
import comfy.model_patcher as mp
import comfy.model_state as model_state_mod
import comfy.ops as comfy_ops
import comfy.sd as comfy_sd
import nodes
from comfy.text_encoders import llama as llama_mod
from comfy.text_encoders import qwen4 as qwen4_mod
from comfy_extras.nodes_textgen import TextGenerateV2


def _make_tiny_qwen4_config(**overrides) -> dict:
    cfg = {
        "vocab_size": 256,
        "hidden_size": 128,
        "hc_count": 4,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "mrope_section": [2, 1, 1],
        "indexer_n_heads": 0,
        "indexer_head_dim": 0,
        "indexer_compress_ratio": 0,
        "indexer_budget": 0,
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
    }
    cfg.update(overrides)
    return cfg


def _pack_comfy_nvfp4_weights(
    w_float: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack float [E, N, K] weights into ComfyUI high-first blocked NVFP4 layout."""
    e_cnt, n, k = w_float.shape
    qdatas = []
    bscales = []
    gscales = []
    for ei in range(e_cnt):
        qt = comfy_ops.QuantizedTensor.from_float(w_float[ei], "TensorCoreNVFP4Layout")
        qdatas.append(qt._qdata)
        bscales.append(qt._params.block_scale)
        gscales.append(qt._params.scale.reshape(()))
    return (
        torch.stack(qdatas, dim=0),
        torch.stack(bscales, dim=0),
        torch.stack(gscales, dim=0),
    )


def _init_missing_linear_weights(module: torch.nn.Module, *, device: str | torch.device, dtype: torch.dtype) -> None:
    """Populate deterministic finite weights on uninitialized test modules (avoiding uninitialized CUDA memory)."""
    with torch.no_grad():
        for mod in module.modules():
            if hasattr(mod, "in_features") and hasattr(mod, "out_features") and not hasattr(mod, "weight"):
                w = torch.randn(mod.out_features, mod.in_features, device=device, dtype=dtype) * 0.02
                mod.weight = torch.nn.Parameter(w, requires_grad=False)
        for p in module.parameters():
            if not p.is_meta and p.dtype in (torch.float32, torch.float16, torch.bfloat16):
                p.normal_(0.0, 0.02)


def test_cliploader_qwen4_detection_textgen_and_logits() -> None:
    clip_types = nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]
    assert "qwen4" in clip_types
    assert comfy_sd.CLIPType.QWEN4.name == "QWEN4"

    fake_sd = {
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros(4, 128),
        "model.language_model.layers.0.linear_attn.A_log": torch.zeros(4),
    }
    assert comfy_sd.detect_te_model(fake_sd) == comfy_sd.TEModel.QWEN4

    # Verify BaseGenerate.logits() override uses lm_head and increments counter.
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    model = qwen4_mod.Qwen4(_make_tiny_qwen4_config(), dtype=torch.float32, device="cpu", ops=ops)
    _init_missing_linear_weights(model, device="cpu", dtype=torch.float32)
    counters = qwen4_mod.attach_qwen4_execution_counters(model)
    hidden = torch.randn(1, 3, 128, dtype=torch.float32)
    lg = model.logits(hidden)
    assert lg.shape == (1, 1, 256)
    assert counters.dense_lm_head_calls == 1

    # Verify TextGenerateV2 passes continuation state and enforces positive repetition_penalty.
    with pytest.raises(ValueError, match="repetition_penalty"):
        llama_mod.validate_repetition_penalty(0.0)
    assert llama_mod.validate_repetition_penalty(1.05) == pytest.approx(1.05)

    captured = {}

    class _FakeClip:
        def tokenize(self, prompt, **kwargs):
            captured["prompt"] = prompt
            captured.update(kwargs)
            return {"qwen4": [[(10, 1.0)]]}

        def generate(self, tokens, **kwargs):
            return [11, 12]

        def decode(self, ids, skip_special_tokens=True):
            return "ok"

    state = model_state_mod.ModelState()
    state.metadata["pending"] = [42]
    TextGenerateV2.hidden = SimpleNamespace(dynprompt=None, unique_id="1")
    out = TextGenerateV2.execute(
        clip=_FakeClip(),
        prompt="next turn",
        sampling_mode={"sampling_mode": "off"},
        max_length=4,
        thinking=False,
        use_default_template=True,
        system_prompt="sys",
        model_state=state,
    )
    assert out[0] == "ok"
    assert captured["is_continuation"] is True
    assert captured["continuation_pending"] == [42]
    assert captured["system_prompt"] == ""


def test_host_only_ple_residency_and_model_size_exclusion() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _make_tiny_qwen4_config(
        ple_layer_idx=0,
        ngram_size=2,
        ple_n_heads=2,
        ple_head_dim=16,
        ple_conv_kernel_size=2,
        ple_shard_sizes=[64, 64],
        ple_fp8=False,
    )
    model = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", ops=ops)
    _init_missing_linear_weights(model, device="cpu", dtype=torch.float32)
    ple_emb = model.model.layers[0].ple.ple_embedding
    host_table = ple_emb.ngram_embedding
    assert getattr(host_table.shard_0, "_comfy_host_only", False) is True
    assert getattr(host_table.shard_1, "_comfy_host_only", False) is True

    total_all = mm.module_size(model, exclude_host_only=False)
    total_dev = mm.module_size(model, exclude_host_only=True)
    ple_bytes = mm.module_size(host_table, exclude_host_only=False)
    assert ple_bytes > 0
    assert total_all - total_dev == ple_bytes

    patcher = mp.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    assert patcher.model_size() == total_dev

    # Preflight dynamic VRAM accounting separates host-only bytes cleanly.
    est = mm.estimate_dynamic_vram_resident_bytes(model)
    assert est["host_only_bytes"] == ple_bytes
    assert est["total_device_eligible_bytes"] == total_dev
    assert est["total_physical_model_bytes"] == total_all

    # FP8 Embedding.host_rows gathers selected rows on host without staging full table.
    emb = ops.Embedding(32, 16, device="cpu", dtype=torch.float32)
    emb._comfy_host_only = True
    raw_w = torch.randn(32, 16, dtype=torch.float32).to(torch.float8_e4m3fn)
    scale = torch.linspace(0.5, 2.0, 32, dtype=torch.float32).unsqueeze(-1)
    qconf = torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")), dtype=torch.uint8)
    emb.load_state_dict({"weight": raw_w, "weight_scale": scale, "comfy_quant": qconf}, strict=True)
    idx = torch.tensor([[1, 5, 17]], dtype=torch.long)
    rows = emb.host_rows(idx, out_dtype=torch.float32)
    expected = raw_w[idx].float() * scale[idx]
    assert torch.allclose(rows, expected, atol=1e-5)

    # Full-load move to CUDA (if available) must leave host-only PLE strictly on CPU.
    if torch.cuda.is_available() and mm.cpu_state != mm.CPUState.CPU:
        gpu_patcher = mp.ModelPatcher(model, load_device=torch.device("cuda:0"), offload_device=torch.device("cpu"))
        gpu_patcher.load(device_to=torch.device("cuda:0"), full_load=True)
        for p in host_table.parameters():
            assert p.device.type == "cpu"
        assert model.model.embed_tokens.weight.device.type == "cuda"
        gpu_patcher.detach()


def test_w8a8_g32_adapter_roundtrip_apply_weight_fn_and_shared_quant() -> None:
    torch.manual_seed(7)
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    n, k = 64, 128
    w_ref = torch.randn(n, k, dtype=torch.float32) * 0.25
    b_ref = torch.randn(n, dtype=torch.float32) * 0.1

    # 1. Build G32 adapter from float weight & test scale_is_amax=True vs False parity.
    adp_amax = comfy_ops.Dp4aInt8LinearAdapter.from_float_weight(w_ref, bias=b_ref, group_size=32)
    adp_g32_cls = comfy_ops.W8A8G32LinearAdapter.from_float_weight(w_ref, bias=b_ref, group_size=32)
    assert isinstance(adp_g32_cls, comfy_ops.W8A8G32LinearAdapter) and adp_g32_cls.is_group32
    assert adp_amax.is_group32
    assert adp_amax.w_amax_f16 is not None
    w_scale_div127 = adp_amax.w_amax_f16.float() / 127.0
    adp_step = comfy_ops.W8A8G32LinearAdapter(
        adp_amax.qweight.clone(),
        w_scale_div127,
        bias=b_ref.clone(),
        scale_is_amax=False,
    )
    x = torch.randn(2, 4, k, dtype=torch.float32)
    y1 = adp_amax(x, use_dp4a_kernel=False)
    y2 = adp_step(x, use_dp4a_kernel=False)
    assert torch.allclose(y1, y2, atol=1e-3, rtol=1e-3)
    assert torch.allclose(y1, adp_g32_cls(x, use_dp4a_kernel=False), atol=1e-5)

    # 2. Load into MixedPrecisionOps.Linear, verify state_dict roundtrip and weight_function safety.
    lin = ops.Linear(k, n, bias=True, device="cpu", dtype=torch.float32)
    qconf = torch.tensor(
        list(json.dumps({"format": "w8a8_g32", "group_size": 32, "scale_is_amax": True}).encode("utf-8")),
        dtype=torch.uint8,
    )
    lin.load_state_dict(
        {
            "weight": adp_amax.qweight.clone(),
            "weight_scale": adp_amax.w_amax_f16.clone(),
            "bias": b_ref.clone(),
            "comfy_quant": qconf,
        },
        strict=True,
    )
    assert lin._dp4a_adapter is not None
    assert lin._dp4a_adapter.is_group32
    assert lin._dp4a_adapter.w_amax_f16.data_ptr() == lin._dp4a_w_amax.data_ptr()

    sd_out = lin.state_dict()
    assert "weight" in sd_out and "weight_scale" in sd_out and "comfy_quant" in sd_out
    rt_conf = json.loads(sd_out["comfy_quant"].numpy().tobytes())
    assert rt_conf["format"] == "w8a8_g32" and rt_conf["scale_is_amax"] is True

    lin2 = ops.Linear(k, n, bias=True, device="cpu", dtype=torch.float32)
    lin2.load_state_dict(sd_out, strict=True)
    assert torch.allclose(lin(x), lin2(x), atol=1e-5)

    # weight_function patching must take the dequantized path cleanly.
    lin.weight_function = [lambda w: w * 2.0]
    y_patched = lin(x)
    y_base = lin2(x)
    assert torch.allclose(y_patched - b_ref, (y_base - b_ref) * 2.0, atol=1e-4)
    lin.weight_function = []

    # Autograd path must flow gradients cleanly through input.
    x_req = x.clone().requires_grad_(True)
    lin(x_req).sum().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    # Reloading dense float weight must clear stale _dp4a_adapter.
    lin.load_state_dict({"weight": w_ref.clone(), "bias": b_ref.clone()}, strict=True)
    assert lin._dp4a_adapter is None
    assert getattr(lin, "_dp4a_w_amax", None) is None

    # 3. _apply rebind & shared G32 forward on CUDA if available.
    if torch.cuda.is_available():
        lin2.to("cuda:0")
        assert lin2._dp4a_adapter.qweight.device.type == "cuda"
        assert lin2._dp4a_adapter.w_amax_f16.device.type == "cuda"
        assert lin2._dp4a_adapter.qweight.data_ptr() == lin2.weight.data_ptr()
        assert lin2._dp4a_adapter.w_amax_f16.data_ptr() == lin2._dp4a_w_amax.data_ptr()

        lin3 = ops.Linear(k, n, bias=True, device="cpu", dtype=torch.float32)
        lin3.load_state_dict(sd_out, strict=True)
        lin3.to("cuda:0")
        x_cuda = x.to("cuda:0", dtype=torch.bfloat16)
        shared_out = comfy_ops.g32_linear_group_forward(x_cuda, (lin2, lin3))
        if shared_out is not None:
            o_a, o_b = shared_out
            assert torch.allclose(o_a.float(), lin2(x_cuda).float(), atol=5e-2, rtol=5e-2)
            assert torch.allclose(o_b.float(), lin3(x_cuda).float(), atol=5e-2, rtol=5e-2)


def test_single_tier_nvfp4_moe_experts_roundtrip_and_dispatch(monkeypatch) -> None:
    torch.manual_seed(11)
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    num_experts, n_out, k_in = 4, 64, 128
    w_float = torch.randn(num_experts, n_out, k_in, dtype=torch.float32) * 0.2

    # 1. Direct Nvfp4ExpertBank state_dict load + roundtrip + PyTorch dequant reference.
    try:
        import importlib.util

        has_ck_nvfp4 = importlib.util.find_spec("comfy_kitchen.tensor.nvfp4") is not None
        if has_ck_nvfp4:
            from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout  # noqa: F401
    except ImportError:
        has_ck_nvfp4 = False

    if has_ck_nvfp4:
        qdata, bscale, gscale = _pack_comfy_nvfp4_weights(w_float)
        qconf = torch.tensor(list(json.dumps({"format": "nvfp4"}).encode("utf-8")), dtype=torch.uint8)
        moe_comfy = ops.MoEExperts(num_experts, k_in, n_out, bias=False, device="cpu", dtype=torch.float32)
        moe_comfy.load_state_dict(
            {
                "weight": qdata,
                "weight_scale": bscale,
                "weight_scale_2": gscale,
                "comfy_quant": qconf,
            },
            strict=True,
        )
        assert moe_comfy.nvfp4_layout_id == comfy_ops.NVFP4_LAYOUT_COMFY_HIFIRST_BLOCKED
        ref_w0 = moe_comfy.expert_weight(0).dequantize().float()

        bank = moe_comfy.convert_to_nvfp4_linear_bank(device="cpu")
        assert isinstance(bank, comfy_ops.Nvfp4ExpertBank)
        assert moe_comfy.nvfp4_layout_id == comfy_ops.NVFP4_LAYOUT_LOWFIRST_LINEAR
        assert torch.allclose(bank.dequantize_expert(0, dtype=torch.float32), ref_w0, atol=1e-5)

        sd = moe_comfy.state_dict()
        assert "w4_qdata" in sd and "w4_block_scale" in sd and "w4_global_scale" in sd
        assert "st16_tiles" not in sd
        moe_rt = ops.MoEExperts(num_experts, k_in, n_out, bias=False, device="cpu", dtype=torch.float32)
        moe_rt.load_state_dict(sd, strict=True)
        assert moe_rt.nvfp4_bank is not None
        x_in = torch.randn(3, k_in, dtype=torch.float32)
        assert torch.allclose(moe_comfy.expert_linear(x_in, 2), moe_rt.expert_linear(x_in, 2), atol=1e-5)
    else:
        # Synthetic valid low-first linear bank fallback when comfy_kitchen NVFP4 packer is absent.
        w4_q = torch.randint(0, 256, (num_experts, n_out, k_in // 2), dtype=torch.uint8)
        w4_bs = torch.ones((num_experts, n_out, k_in // 16), dtype=torch.float8_e4m3fn)
        w4_gs = torch.ones((num_experts,), dtype=torch.float32)
        moe_rt = ops.MoEExperts(num_experts, k_in, n_out, bias=False, device="cpu", dtype=torch.float32)
        moe_rt.load_state_dict(
            {"w4_qdata": w4_q, "w4_block_scale": w4_bs, "w4_global_scale": w4_gs},
            strict=True,
        )
        assert moe_rt.nvfp4_bank is not None
        sd = moe_rt.state_dict()
        assert "w4_qdata" in sd and "st16_tiles" not in sd
        x_in = torch.randn(2, k_in, dtype=torch.float32)
        out = moe_rt.expert_linear(x_in, 0)
        assert out.shape == (2, n_out) and torch.isfinite(out).all()

    # 2. Verify optional nvfp4_moe_grouped_dp4a_ws dispatch hook in Qwen4SparseMoe.
    if torch.cuda.is_available():
        cfg = qwen4_mod.Qwen4Config(
            hidden_size=128,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
        )
        moe = qwen4_mod.Qwen4SparseMoe(cfg, device="cuda:0", dtype=torch.bfloat16, ops=ops)
        _init_missing_linear_weights(moe, device="cuda:0", dtype=torch.bfloat16)
        for proj, n_o, k_i in (
            (moe.experts.gate_up_proj, 256, 128),
            (moe.experts.down_proj, 128, 128),
        ):
            proj.load_state_dict(
                {
                    "w4_qdata": torch.zeros((256, n_o, k_i // 2), dtype=torch.uint8, device="cuda:0"),
                    "w4_block_scale": torch.ones((256, n_o, k_i // 16), dtype=torch.float8_e4m3fn, device="cuda:0"),
                    "w4_global_scale": torch.ones((256,), dtype=torch.float32, device="cuda:0"),
                },
                strict=True,
            )
        calls = []

        def _fake_route(topk_vals, topk_idx, tier_slot, n_w4, cap_w4, cap_st):
            m = topk_vals.shape[0]
            w = torch.softmax(topk_vals, dim=-1)
            offsets = torch.arange(0, m * 8 + 1, dtype=torch.int32, device=topk_vals.device)
            eids = topk_idx.reshape(-1).to(torch.int32)
            gather_idx = torch.arange(m, dtype=torch.int32, device=topk_vals.device).repeat_interleave(8)
            row_idx = torch.arange(m * 8, dtype=torch.int32, device=topk_vals.device).view(m, 8)
            return w, offsets, eids, gather_idx, row_idx

        def _fake_grouped(x_i8x4, x_scale, w4_q, w4_bs, w4_gs, expert_ids, out=None, *, expert_offsets=None, out_dtype=None):
            calls.append((tuple(x_i8x4.shape), tuple(w4_q.shape), out_dtype))
            t_out = int(expert_ids.shape[0]) if (expert_offsets is None and expert_ids is not None) else int(x_i8x4.shape[0])
            if out is not None:
                return out.zero_()
            return torch.zeros((t_out, w4_q.shape[1]), dtype=out_dtype or torch.float32, device=x_i8x4.device)

        def _fake_resolve(op_name, device=None):
            if op_name == "device_route_compact_256":
                return _fake_route
            if op_name == "nvfp4_moe_grouped_dp4a_ws":
                return _fake_grouped
            return None

        monkeypatch.setattr(comfy_ops, "resolve_comfy_kitchen_nvrtc_op", _fake_resolve)
        counters = qwen4_mod.Qwen4ExecutionCounters()
        moe._exec_counters = counters
        y = moe(torch.randn(1, 1, 128, device="cuda:0", dtype=torch.bfloat16))
        assert y.shape == (1, 1, 128) and torch.isfinite(y).all()
        assert len(calls) == 2
        assert counters.nvfp4_moe_grouped_cuda_calls == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for resident block CUDA Graphs test")
@pytest.mark.parametrize("batch,mode", [(1, "bf16"), (4, "bf16"), (8, "int8_sink5"), (16, "int8_sink5")])
def test_inference_mode_and_resident_block_cuda_graphs_parity_and_invalidation(batch, mode) -> None:
    torch.manual_seed(23)
    device = torch.device("cuda:0")
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = _make_tiny_qwen4_config(kv_cache_mode=mode)
    if batch > 1:
        cfg.update(indexer_n_heads=2, indexer_head_dim=16, indexer_compress_ratio=4, indexer_budget=4)

    model_eager = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=ops)
    _init_missing_linear_weights(model_eager, device=device, dtype=torch.bfloat16)
    model_eager.model.enable_block_cuda_graphs = False
    model_graph = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=ops)
    model_graph.load_state_dict(model_eager.state_dict(), strict=True)
    model_graph.model.enable_block_cuda_graphs = True
    model_graph.model.enable_whole_model_cuda_graph = False
    counters = qwen4_mod.attach_qwen4_execution_counters(model_graph)

    # Verify _tensor_version_safe never raises inside torch.inference_mode().
    with torch.inference_mode():
        t_inf = torch.ones((4, 4), device=device, dtype=torch.bfloat16)
        assert qwen4_mod._tensor_version_safe(t_inf) == -1

        cache_e = model_eager.create_cache(batch_size=batch, max_seq_len=32, device=device, dtype=torch.bfloat16)
        cache_g = model_graph.create_cache(batch_size=batch, max_seq_len=32, device=device, dtype=torch.bfloat16)

        slots = torch.arange(batch, device=device)[:, None]
        prompt = torch.tensor([[3, 7, 11, 15]], dtype=torch.long, device=device) + slots
        lg_e, cache_e = model_eager.forward_logits(prompt, past_key_values=cache_e, last_only=True)
        lg_g, cache_g = model_graph.forward_logits(prompt, past_key_values=cache_g, last_only=True)
        assert torch.allclose(lg_e.float(), lg_g.float(), atol=5e-2, rtol=5e-2)

        # Decode 4 tokens: step 0 warms, step 1 captures, steps 2-3 replay.
        for step, tok_val in enumerate((21, 22, 23, 24)):
            tok = slots + tok_val
            lengths = 5 + step - slots[:, 0].int() % 4 if batch > 1 else None
            lg_e, cache_e = model_eager.forward_logits(tok, past_key_values=cache_e, last_only=True, seq_lens=lengths)
            lg_g, cache_g = model_graph.forward_logits(tok, past_key_values=cache_g, last_only=True, seq_lens=lengths)
            assert torch.allclose(lg_e.float(), lg_g.float(), atol=5e-2, rtol=5e-2)

    assert counters.graph_block_captures == 2
    assert counters.graph_block_replays == 4

    # Invalidation clears cached graphs cleanly.
    dropped = model_graph.model.invalidate_cuda_graphs()
    assert dropped == 2
    assert len(model_graph.model._block_graphs) == 0


def test_fast_python_ple_hash_and_sharded_fp8_gather_parity() -> None:
    torch.manual_seed(31)
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = qwen4_mod.Qwen4Config(
        vocab_size=256,
        hidden_size=64,
        hc_count=4,
        num_hidden_layers=1,
        ple_layer_idx=0,
        ngram_size=3,
        ple_n_heads=4,
        ple_head_dim=16,
        ple_conv_kernel_size=2,
        ple_shard_sizes=[32, 32, 32, 32],
        ple_fp8=True,
        ple_eos_token_id=2,
    )
    ple = qwen4_mod.Qwen4PLE(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    _init_missing_linear_weights(ple, device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        ple.ple_embedding.layer_multipliers.copy_(torch.tensor([11400714819323198485 - (1 << 64), 31337, 65537], dtype=torch.int64))
        ple.ple_embedding.ngram_heads_offsets.copy_(torch.tensor([0, 32, 64, 96], dtype=torch.int64))
        ple.ple_embedding.ngram_heads_vocab_sizes.copy_(torch.tensor([32, 32, 32, 32], dtype=torch.int64))
        ple.ple_embedding.ngram_embedding.weight_scale.fill_(0.25)
        for s in range(4):
            emb = getattr(ple.ple_embedding.ngram_embedding, f"shard_{s}")
            emb.weight = torch.nn.Parameter(
                (torch.randn(32, 16, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn),
                requires_grad=False,
            )
    ple.ple_embedding.ngram_embedding._invalidate_shard_cache()

    prev = [7, 19]
    tok = 42
    rows_np, hist_np = ple.ple_embedding.hash_ngrams_cpu(None, prev, host_token_ids=[tok])
    rows_py, hist_py = ple.ple_embedding.hash_single_token_py(tok, prev)
    assert rows_py == rows_np[0, 0].tolist()
    assert hist_py == hist_np

    # Verify fast sharded FP8 gather matches general host_rows_from_cpu_indices bitwise.
    ref = ple.ple_embedding.ngram_embedding.host_rows_from_cpu_indices(
        rows_np, target_device=torch.device("cpu"), out_dtype=torch.bfloat16
    ).reshape(1, 1, -1)
    fast = ple.ple_embedding.ngram_embedding.gather_single_token_pinned(
        rows_py, torch.bfloat16, pin=False
    )
    assert torch.equal(fast, ref)

    # EOS reset edge case in history window.
    rows_np_eos, hist_np_eos = ple.ple_embedding.hash_ngrams_cpu(None, [9, 2], host_token_ids=[15])
    rows_py_eos, hist_py_eos = ple.ple_embedding.hash_single_token_py(15, [9, 2])
    assert rows_py_eos == rows_np_eos[0, 0].tolist()
    assert hist_py_eos == hist_np_eos


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for whole-model CUDA Graph tests")
@pytest.mark.parametrize("mode", ["bf16", "int8_sink5"])
def test_whole_model_cuda_graph_generate_parity_zero_recapture_handoff_and_invalidation(monkeypatch, mode) -> None:
    torch.manual_seed(47)
    device = torch.device("cuda:0")
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    # Include GDN + QSA with indexer + PLE + dense MLP (and head_dim=256 so flash_attention_decode_gqa runs on SM80+).
    cfg = _make_tiny_qwen4_config(
        vocab_size=256,
        hidden_size=128,
        hc_count=4,
        hc_lowrank=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        partial_rotary_factor=0.25,
        mrope_section=[11, 11, 10],
        indexer_n_heads=2,
        indexer_head_dim=64,
        indexer_compress_ratio=4,
        indexer_budget=8,
        kv_cache_mode=mode,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        ple_layer_idx=0,
        ngram_size=3,
        ple_n_heads=4,
        ple_head_dim=16,
        ple_conv_kernel_size=2,
        ple_shard_sizes=[32, 32],
        ple_fp8=True,
        ple_eos_token_id=1,
        stop_tokens=[0, 1],
    )

    model_eager = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=ops)
    _init_missing_linear_weights(model_eager, device=device, dtype=torch.bfloat16)
    # Initialize PLE host tables & hash buffers cleanly on CPU.
    ple_e = model_eager.model.layers[0].ple.ple_embedding
    with torch.no_grad():
        ple_e.layer_multipliers.copy_(torch.tensor([1315423911, 2654435761, 40503], dtype=torch.int64, device=device))
        ple_e.ngram_heads_offsets.copy_(torch.tensor([0, 16, 32, 48], dtype=torch.int64, device=device))
        ple_e.ngram_heads_vocab_sizes.copy_(torch.tensor([16, 16, 16, 16], dtype=torch.int64, device=device))
        ple_e.ngram_embedding.weight_scale.fill_(0.5)
        for s in range(2):
            emb = getattr(ple_e.ngram_embedding, f"shard_{s}")
            emb.weight = torch.nn.Parameter(
                (torch.randn(32, 16, dtype=torch.float32) * 0.25).to(torch.float8_e4m3fn),
                requires_grad=False,
            )
    # Attach W8A8-G32 adapter on GDN out_proj to exercise qwen4_gdn_norm_gate_quant_g32_i8 -> prequant!
    gdn_out = model_eager.model.layers[0].linear_attn.out_proj
    g32_adp = comfy_ops.W8A8G32LinearAdapter.from_float_weight(gdn_out.weight.detach().cpu(), group_size=32)
    qconf = torch.tensor(
        list(json.dumps({"format": "w8a8_g32", "group_size": 32, "scale_is_amax": True}).encode("utf-8")),
        dtype=torch.uint8,
    )
    gdn_out.load_state_dict(
        {"weight": g32_adp.qweight.to(device), "weight_scale": g32_adp.w_amax_f16.to(device), "comfy_quant": qconf},
        strict=True,
    )
    # Give lm_head a well-conditioned scale so greedy argmax isn't a 1-ULP random BF16 tie.
    with torch.no_grad():
        model_eager.model.lm_head.weight.mul_(5.0)
    model_eager.model.enable_block_cuda_graphs = False
    model_eager.model.enable_whole_model_cuda_graph = False

    model_graph = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=ops)
    _init_missing_linear_weights(model_graph, device=device, dtype=torch.bfloat16)
    model_graph.load_state_dict(model_eager.state_dict(), strict=True)
    # Ensure host-only PLE shards stay on CPU after load_state_dict.
    for s in range(2):
        se = getattr(model_eager.model.layers[0].ple.ple_embedding.ngram_embedding, f"shard_{s}")
        sg = getattr(model_graph.model.layers[0].ple.ple_embedding.ngram_embedding, f"shard_{s}")
        sg.weight = torch.nn.Parameter(se.weight.detach().cpu().clone(), requires_grad=False)
    model_graph.model.layers[0].ple.ple_embedding.ngram_embedding._invalidate_shard_cache()
    model_graph.model.enable_block_cuda_graphs = True
    model_graph.model.enable_whole_model_cuda_graph = True
    model_graph.persist_cuda_graphs = True
    counters = qwen4_mod.attach_qwen4_execution_counters(model_graph)

    # Check replay continues past the eight-token sparse budget.
    prompt_ids = torch.tensor([[5, 9, 13, 17]], dtype=torch.long, device=device)
    with torch.inference_mode():
        prompt_emb = model_eager.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        toks_eager = model_eager.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=10,
            stop_tokens=[],
            initial_input_ids=prompt_ids,
            execution_dtype=torch.bfloat16,
        )
        toks_graph_run1 = model_graph.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=10,
            stop_tokens=[],
            initial_input_ids=prompt_ids,
            execution_dtype=torch.bfloat16,
        )
        assert len(toks_eager) == 10 and len(toks_graph_run1) == 10
        assert toks_graph_run1 == toks_eager
        assert counters.whole_graph_captures == 1
        assert counters.whole_graph_replays >= 7

        # 2. Hot Run 2 must incur ZERO recaptures (reuses resident KV pool + whole-model graph).
        captures_before = counters.whole_graph_captures
        replays_before = counters.whole_graph_replays
        toks_graph_run2 = model_graph.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=10,
            stop_tokens=[],
            initial_input_ids=prompt_ids,
            execution_dtype=torch.bfloat16,
        )
        assert toks_graph_run2 == toks_eager
        assert counters.whole_graph_captures == captures_before
        assert counters.whole_graph_replays > replays_before

        # 3. Sampled + repetition penalty parity using the exact same captured graph (0 recaptures!).
        toks_samp_e = model_eager.generate(
            embeds=prompt_emb,
            do_sample=True,
            temperature=0.05,
            top_k=8,
            top_p=0.95,
            repetition_penalty=1.15,
            seed=123,
            max_length=6,
            stop_tokens=[],
            initial_input_ids=prompt_ids,
            execution_dtype=torch.bfloat16,
        )
        toks_samp_g = model_graph.generate(
            embeds=prompt_emb,
            do_sample=True,
            temperature=0.05,
            top_k=8,
            top_p=0.95,
            repetition_penalty=1.15,
            seed=123,
            max_length=6,
            stop_tokens=[],
            initial_input_ids=prompt_ids,
            execution_dtype=torch.bfloat16,
        )
        assert toks_samp_g == toks_samp_e
        assert counters.whole_graph_captures == captures_before

        # 4. LoRA / weight_function invalidation must automatically fall back to eager without crashing.
        fb_before = counters.whole_graph_eager_fallbacks
        model_graph.model.layers[1].self_attn.q_proj.weight_function = [lambda w: w]
        toks_lora = model_graph.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=4,
            stop_tokens=[],
            initial_input_ids=prompt_ids,
            execution_dtype=torch.bfloat16,
        )
        assert len(toks_lora) == 4
        assert counters.whole_graph_eager_fallbacks == fb_before + 1
        model_graph.model.layers[1].self_attn.q_proj.weight_function = []

        # 5. --disable-cuda-graphs must bypass whole-model capture cleanly.
        monkeypatch.setattr(mm.args, "disable_cuda_graphs", True)
        replays_before_dis = counters.whole_graph_replays
        toks_dis = model_graph.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=4,
            stop_tokens=[],
            initial_input_ids=prompt_ids,
            execution_dtype=torch.bfloat16,
        )
        assert len(toks_dis) == 4
        assert counters.whole_graph_replays == replays_before_dis
        monkeypatch.setattr(mm.args, "disable_cuda_graphs", False)

    # 6. Offload (_apply) clears captured graphs & pooled KV cleanly.
    model_graph.model.to("cpu")
    assert model_graph.model._whole_graph is None
    assert len(model_graph.model._resident_kv_pool) == 0


def test_cuda_graph_and_kv_pool_scoped_release_and_unload_hooks() -> None:
    torch.manual_seed(53)
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _make_tiny_qwen4_config(vocab_size=64, hidden_size=64, num_hidden_layers=2)
    model = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", ops=ops)
    _init_missing_linear_weights(model, device="cpu", dtype=torch.float32)

    assert model.persist_cuda_graphs is False
    assert model.model.persist_cuda_graphs is False

    class _FakeGraph:
        def __init__(self, *, should_raise: bool = False) -> None:
            self.reset_calls = 0
            self.should_raise = should_raise

        def reset(self) -> None:
            self.reset_calls += 1
            if self.should_raise:
                raise RuntimeError("simulated reset error")

    def _populate_caches() -> list[_FakeGraph]:
        graphs = [
            _FakeGraph(),
            _FakeGraph(),
            _FakeGraph(),
            _FakeGraph(should_raise=True),
            _FakeGraph(),
            _FakeGraph(),
        ]
        model.model._whole_graph = {"graph": graphs[0]}
        model.model._whole_graph_warmed = {"sig": ("whole",)}
        model.model._whole_verify_graphs[(2, (0,))] = {"graph": graphs[1]}
        model.model._whole_verify_warmed[(2, (0,))] = {"sig": ("verify",)}
        model.model._block_graphs[0] = {"graph": graphs[2]}
        model.model._block_graphs[1] = {"graph": graphs[3]}
        model.model._block_graph_warmed[0] = ("blk0",)
        model.model._resident_kv_pool[(1, "cuda:0", torch.bfloat16, "bf16")] = (64, object())
        model.model._rope_cos_sin_tables[("cuda:0", 4096)] = torch.zeros(4)
        model.model._graph_capture_streams["cuda:0"] = object()
        model._mtp_draft_graph = {"graph": graphs[4]}
        model._mtp_draft_warmed = {"sig": ("mtp_draft",)}
        model._mtp_sync_graph = {"graph": graphs[5]}
        model._mtp_sync_warmed = {"sig": ("mtp_sync",)}
        model._mtp_kv_pool[("cuda:0", torch.bfloat16)] = (64, object())
        return graphs

    def _assert_all_cleared(graphs: list[_FakeGraph]) -> None:
        assert all(g.reset_calls == 1 for g in graphs)
        assert model.model._whole_graph is None
        assert model.model._whole_graph_warmed is None
        assert len(model.model._whole_verify_graphs) == 0
        assert len(model.model._whole_verify_warmed) == 0
        assert len(model.model._block_graphs) == 0
        assert len(model.model._block_graph_warmed) == 0
        assert len(model.model._resident_kv_pool) == 0
        assert len(model.model._rope_cos_sin_tables) == 0
        assert len(model.model._graph_capture_streams) == 0
        assert model._mtp_draft_graph is None
        assert model._mtp_draft_warmed is None
        assert model._mtp_sync_graph is None
        assert model._mtp_sync_warmed is None
        assert len(model._mtp_kv_pool) == 0

    prompt_emb = torch.randn(1, 3, 64, dtype=torch.float32)

    # 1. Default persist_cuda_graphs=False releases all graphs, pools, and buffers on generate() exit.
    gen_before = model.model._graph_generation
    graphs = _populate_caches()
    toks = model.generate(
        embeds=prompt_emb,
        do_sample=False,
        max_length=2,
        stop_tokens=[],
        execution_dtype=torch.float32,
    )
    assert len(toks) == 2
    assert model.model._graph_generation > gen_before
    _assert_all_cleared(graphs)

    # 2. persist_cuda_graphs=True retains caches across generate(), then ModelPatcher.partially_unload() clears them.
    model.persist_cuda_graphs = True
    graphs = _populate_caches()
    toks2 = model.generate(
        embeds=prompt_emb,
        do_sample=False,
        max_length=2,
        stop_tokens=[],
        execution_dtype=torch.float32,
    )
    assert len(toks2) == 2
    assert all(g.reset_calls == 0 for g in graphs)
    assert model.model._whole_graph is not None
    assert len(model.model._resident_kv_pool) == 1
    assert model._mtp_draft_graph is not None

    patcher = mp.ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    patcher.partially_unload(torch.device("cpu"), memory_to_free=1024)
    _assert_all_cleared(graphs)

    # 3. ModelPatcher.unpatch_model() clears all graphs & pools even with persist_cuda_graphs=True.
    graphs = _populate_caches()
    patcher.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    _assert_all_cleared(graphs)

    # 4. Qwen4._apply() and Qwen4._load_from_state_dict() invalidate both parent MTP and transformer graphs.
    graphs = _populate_caches()
    model.to("cpu")
    _assert_all_cleared(graphs)

    graphs = _populate_caches()
    model.load_state_dict(model.state_dict(), strict=True)
    _assert_all_cleared(graphs)

    # 5. Duck-typed model_management.invalidate_model_cuda_graphs() helper works via ModelPatcher.
    graphs = _populate_caches()
    dropped = mm.invalidate_model_cuda_graphs(patcher)
    assert dropped == 6
    _assert_all_cleared(graphs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph lifecycle test")
def test_cuda_graph_generate_default_releases_all_pools_and_model_patcher_unload() -> None:
    torch.manual_seed(59)
    device = torch.device("cuda:0")
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = _make_tiny_qwen4_config(vocab_size=128, hidden_size=128, num_hidden_layers=2, head_dim=64)
    model = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=ops)
    _init_missing_linear_weights(model, device=device, dtype=torch.bfloat16)
    model.model.enable_block_cuda_graphs = True
    model.model.enable_whole_model_cuda_graph = True
    counters = qwen4_mod.attach_qwen4_execution_counters(model)

    assert model.persist_cuda_graphs is False
    prompt_ids = torch.tensor([[5, 9, 13]], dtype=torch.long, device=device)

    with torch.inference_mode():
        prompt_emb = model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        # 1. Default scoped-to-generate release: captures & replays during decode, then releases everything on exit.
        toks_default = model.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=5,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert len(toks_default) == 5
        assert counters.whole_graph_captures == 1
        assert counters.whole_graph_replays >= 1
        assert model.model._whole_graph is None
        assert model.model._whole_graph_warmed is None
        assert len(model.model._whole_verify_graphs) == 0
        assert len(model.model._block_graphs) == 0
        assert len(model.model._resident_kv_pool) == 0
        assert len(model.model._rope_cos_sin_tables) == 0
        assert len(model.model._graph_capture_streams) == 0
        assert model._mtp_draft_graph is None
        assert model._mtp_sync_graph is None
        assert len(model._mtp_kv_pool) == 0

        # 2. persist_cuda_graphs=True keeps caches across generate() calls, then ModelPatcher unload releases them.
        model.persist_cuda_graphs = True
        model.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=5,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert model.model._whole_graph is not None
        assert len(model.model._resident_kv_pool) == 1
        cap_after_first = counters.whole_graph_captures

        model.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=5,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert counters.whole_graph_captures == cap_after_first

    patcher = mp.ModelPatcher(model, load_device=device, offload_device=torch.device("cpu"))
    patcher.partially_unload(torch.device("cpu"), memory_to_free=1024)
    assert model.model._whole_graph is None
    assert len(model.model._resident_kv_pool) == 0
    assert len(model.model._rope_cos_sin_tables) == 0
    assert len(model.model._graph_capture_streams) == 0

    with torch.inference_mode():
        model.to(device)
        prompt_emb = model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        model.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=5,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert model.model._whole_graph is not None

    patcher.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    assert model.model._whole_graph is None
    assert len(model.model._resident_kv_pool) == 0
    assert len(model.model._rope_cos_sin_tables) == 0
    assert len(model.model._graph_capture_streams) == 0


@pytest.mark.parametrize("batch", [2, 4, 8, 16])
@pytest.mark.parametrize("mode", ["bf16", "int8_sink5"])
def test_independent_slot_decode(batch, mode):
    torch.manual_seed(43)
    cfg = _make_tiny_qwen4_config(
        hidden_size=64, hc_lowrank=16, indexer_n_heads=2, indexer_head_dim=16,
        indexer_compress_ratio=4, indexer_budget=8, kv_cache_mode=mode,
        ple_layer_idx=1, ple_n_heads=4, ple_head_dim=8, ple_shard_sizes=[128], ple_eos_token_id=2,
    )
    model = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device="cpu", ops=comfy_ops.manual_cast)
    with torch.inference_mode():
        for param in model.parameters():
            param.normal_(std=0.03)
        ple = model.model.layers[1].ple.ple_embedding
        ple.layer_multipliers.copy_(torch.tensor([-29, 37, 65537]))
        ple.ngram_heads_vocab_sizes.fill_(32)
        ple.ngram_heads_offsets.copy_(torch.arange(4) * 32)
        caches = model.create_cache(batch_size=batch, max_seq_len=32)
        single = [model.create_cache(max_seq_len=32) for _ in range(batch)]
        # Start from different prefix lengths. Copy each slot's convolution,
        # recurrence, indexer and PLE state from its own independently run prefix.
        lengths = torch.arange(batch, dtype=torch.int32) + 3
        for slot, (cache, length) in enumerate(zip(single, lengths.tolist())):
            prompt = torch.randint(0, 128, (1, length))
            if slot % 2:
                prompt[0, -1] = 2
            model.forward_logits(prompt, cache)
            for src, dst in zip(cache["caches"], caches["caches"]):
                for name in src.state_tensors():
                    getattr(dst, name)[slot].copy_(getattr(src, name)[0])
                dst.index = 1
            caches["ple_state"].conv_state[slot].copy_(cache["ple_state"].conv_state[0])
            caches["ple_state"].token_history.append(cache["ple_state"].token_history)
            caches["ple_state"].index = 1
        for _ in range(4):
            lengths.add_(1)
            ids = torch.randint(0, 128, (batch, 1))
            actual, _ = model.forward_logits(ids, caches, seq_lens=lengths)
            expected = torch.cat([model.forward_logits(row[None], cache)[0] for row, cache in zip(ids, single)])
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
            assert caches["ple_state"].token_history == [c["ple_state"].token_history for c in single]
            for i, state in enumerate(caches["caches"]):
                for name in state.state_tensors():
                    reference = torch.cat([getattr(c["caches"][i], name) for c in single])
                    torch.testing.assert_close(getattr(state, name), reference)
        kv = caches["caches"][1]
        attn = model.model.layers[1].self_attn
        sig = attn.graph_cache_signature(kv, torch.device("cpu"))
        assert sig is not None
        if mode == "int8_sink5":
            assert kv.key.dtype == torch.int8 and kv.k_sink.shape[2] == 5
            kv.k_scale = kv.k_scale.clone()
            assert sig != attn.graph_cache_signature(kv, torch.device("cpu"))


@pytest.mark.parametrize("mode", ["bf16", "int8_sink5"])
@torch.inference_mode()
def test_qsa_decode_across_sparse_budget(mode, monkeypatch):
    torch.manual_seed(53)
    device = torch.device("cpu")
    cfg = _make_tiny_qwen4_config(
        indexer_n_heads=4, indexer_head_dim=16, indexer_compress_ratio=4,
        indexer_budget=2048, kv_cache_mode=mode,
    )
    model = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=device, ops=comfy_ops.manual_cast)
    attn = model.model.layers[1].self_attn
    for param in attn.parameters():
        param.normal_(std=0.03)
    lengths = torch.tensor([512, 2047, 2049, 4096], dtype=torch.int32)
    cache = attn.init_kv_cache(4, 4096, device, torch.bfloat16, {})
    for t in (cache.key, cache.value):
        if t.dtype == torch.int8:
            t.random_(-127, 128)
        else:
            t.normal_()
    if cache.k_sink is not None:
        cache.k_sink.normal_()
        cache.v_sink.normal_()
        cache.k_scale.fill_(1 / 64)
        cache.v_scale.fill_(1 / 64)
    cache.k_pool.normal_()
    cache.k_raw.normal_()
    x = torch.randn(4, 1, cfg["hidden_size"], dtype=torch.bfloat16)
    pos = lengths - 1
    cos, sin, _ = qwen4_mod.precompute_freqs_cis(attn.rotary_dim, pos[:, None], attn.rope_theta, device=device)
    cs = torch.stack((cos[..., :sin.shape[-1]], sin), -2)
    monkeypatch.setattr(torch, "topk", lambda *a, **kw: pytest.fail("Unexpected eager topk"))
    actual, _ = attn(
        x, past_key_value=cache, graph_kv_pos=pos, graph_kv_seqlen=lengths,
        graph_rope_pos=pos[:, None].expand(-1, 3), graph_rope_cs=cs,
    )
    # Compare each slot to the ordinary attention path with an explicit prefix.
    for slot, length in enumerate(lengths.tolist()):
        single = attn.init_kv_cache(1, 4096, device, torch.bfloat16, {})
        for name in single.state_tensors():
            getattr(single, name)[0].copy_(getattr(cache, name)[slot])
        single.index = length - 1
        ids = pos[slot:slot + 1, None]
        expected, _ = attn(
            x[slot:slot + 1], past_key_value=single, position_ids=ids,
            freqs_cis=model.model.compute_freqs_cis(ids, device),
            optimized_attention=qwen4_mod.optimized_attention_for_device(device, mask=False, small_input=True),
        )
        torch.testing.assert_close(actual[slot], expected[0], atol=1e-3, rtol=1e-3)

def _make_sparse_moe(device, dtype, *, quantized=False, dense_gate_up=False):
    torch.manual_seed(731)
    cfg = qwen4_mod.Qwen4Config(
        hidden_size=128, num_experts=256, num_experts_per_tok=8,
        moe_intermediate_size=128, shared_expert_intermediate_size=128,
    )
    ops = comfy_ops.mixed_precision_ops({}, dtype, full_precision_mm=True)
    moe = qwen4_mod.Qwen4SparseMoe(cfg, device=device, dtype=dtype, ops=ops)
    _init_missing_linear_weights(moe, device=device, dtype=dtype)
    for proj in (moe.experts.gate_up_proj, moe.experts.down_proj):
        n, k = proj.out_features, proj.in_features
        if quantized:
            proj.load_state_dict({
                "w4_qdata": torch.randint(256, (256, n, k // 2), dtype=torch.uint8),
                "w4_block_scale": torch.ones((256, n, k // 16), dtype=torch.float8_e4m3fn),
                "w4_global_scale": torch.full((256,), 0.015625),
            })
        else:
            proj.load_state_dict({"weight": torch.randn(256, n, k, dtype=dtype) * 0.05})
    if quantized:
        sh = moe.shared_expert
        conf = json.dumps({"format": "w8a8_g32", "group_size": 32, "scale_is_amax": True})
        projections = (sh.down_proj,) if dense_gate_up else (sh.gate_proj, sh.up_proj, sh.down_proj)
        for proj in projections:
            adp = comfy_ops.W8A8G32LinearAdapter.from_float_weight(torch.randn(128, 128) * 0.05, group_size=32)
            proj.load_state_dict({
                "weight": adp.qweight,
                "weight_scale": adp.w_amax_f16,
                "comfy_quant": torch.tensor(list(conf.encode()), dtype=torch.uint8),
            })
    hc = qwen4_mod.HyperConnection(cfg, device=device, dtype=dtype, ops=ops)
    return moe, hc


@pytest.mark.parametrize("m", (1, 4, 8, 16))
@pytest.mark.parametrize("quantized", (False, True))
def test_sparse_moe_cpu_parity(m, quantized):
    moe, hc = _make_sparse_moe("cpu", torch.float32, quantized=quantized)
    moe.overlap_shared_expert = True
    x = torch.randn(1, m, 128)
    residual = torch.randn(1, m, 4, 128)
    inject = torch.randn(1, m, 4)
    logits, ids = (x[0] @ moe.gate.weight.T).topk(8, dim=-1)
    weights = logits.softmax(-1)
    expected = torch.zeros_like(x)
    for t in range(m):
        for expert, weight in zip(ids[t], weights[t]):
            gate, up = (moe.experts.gate_up_proj.expert_weight(int(expert)) @ x[0, t]).chunk(2)
            mid = torch.nn.functional.silu(gate) * up
            expected[0, t] += weight * (moe.experts.down_proj.expert_weight(int(expert)) @ mid)
    sh = moe.shared_expert
    gate, up, down = [
        proj._dp4a_adapter.dequantize_weight() if quantized else proj.weight
        for proj in (sh.gate_proj, sh.up_proj, sh.down_proj)
    ]
    act = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
    expected += (x @ moe.shared_expert_gate.weight.T).sigmoid() * (act @ down.T)
    assert (moe(x) - expected).abs().max() < 1e-4
    mixed = residual + expected.unsqueeze(2) * (2 * inject.sigmoid()).unsqueeze(-1)
    assert (moe(x, hc=(hc, residual, inject)) - mixed).abs().max() < 1e-4
    assert moe._shared_stream is None


@pytest.mark.parametrize("failure", ("_forward_shared", "_forward_routed"))
def test_sparse_moe_joins_on_error(monkeypatch, failure):
    moe, _ = _make_sparse_moe("cpu", torch.float32)
    waits = []
    main = SimpleNamespace(record_event=lambda: "fork", wait_event=waits.append)
    aux = SimpleNamespace(record_event=lambda: "join", wait_event=waits.append)
    monkeypatch.setattr(moe, "_get_shared_stream", lambda flat: aux)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())

    def fail(*args):
        raise RuntimeError("projection failed")

    monkeypatch.setattr(moe, failure, fail)
    with pytest.raises(RuntimeError, match="projection failed"):
        moe(torch.randn(1, 1, 128))
    assert waits == ["fork", "join"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for stream capture")
@pytest.mark.parametrize("m", (1, 4, 8, 16))
def test_quantized_moe_overlap_graph(m, monkeypatch):
    device = torch.device("cuda:0")
    moe, hc = _make_sparse_moe(device, torch.bfloat16, quantized=True, dense_gate_up=m == 8)
    x = torch.randn(1, m, 128, device=device, dtype=torch.bfloat16)
    residual = torch.randn(1, m, 4, 128, device=device, dtype=torch.bfloat16)
    inject = torch.randn(1, m, 4, device=device)
    resolve = comfy_ops.resolve_comfy_kitchen_nvrtc_op
    calls = []

    def track(name, dev):
        op = resolve(name, dev)
        if name not in ("qwen4_moe_swiglu_quant_g32", "qwen4_moe_shared_hc_postmix"):
            return op

        def run(*args, **kwargs):
            calls.append((name, torch.cuda.current_stream(dev)))
            return op(*args, **kwargs)

        return run

    monkeypatch.setattr(comfy_ops, "resolve_comfy_kitchen_nvrtc_op", track)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        expected = hc.post_combine(residual, moe(x), inject)
        moe.overlap_shared_expert = True

        def run_block():
            return moe(x, hc=(hc, residual.clone(), inject))

        actual = run_block()
        assert torch.equal(actual, expected)
        assert moe._shared_stream is not None and moe._shared_stream != stream
        graph = torch.cuda.CUDAGraph()
        calls.clear()
        with torch.cuda.graph(graph, stream=stream):
            output = run_block()
        assert calls == [
            ("qwen4_moe_swiglu_quant_g32", moe._shared_stream),
            ("qwen4_moe_swiglu_quant_g32", stream),
            ("qwen4_moe_shared_hc_postmix", stream),
        ]
        for _ in range(3):
            x.normal_()
            expected = hc.post_combine(residual, moe(x), inject)
            graph.replay()
            assert torch.equal(output, expected)
    torch.cuda.current_stream(device).wait_stream(stream)

def _nvfp4_block(device, threshold):
    cfg = qwen4_mod.Qwen4Config(
        hidden_size=128, num_experts=256, moe_intermediate_size=128,
        shared_expert_intermediate_size=128, moe_mma_min_rows=threshold,
    )
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    block = qwen4_mod.Qwen4SparseMoe(cfg, device=device, dtype=torch.float32, ops=ops)
    projections = (block.experts.gate_up_proj, block.experts.down_proj)
    for proj in projections:
        proj.load_state_dict({
            "w4_qdata": torch.full((256, proj.out_features, 64), 0x11, dtype=torch.uint8, device=device),
            "w4_block_scale": torch.full((256, proj.out_features, 8), 0x20, dtype=torch.uint8, device=device),
            "w4_global_scale": torch.ones(256, device=device),
        })
    return block


@pytest.mark.parametrize("m,threshold,available,expected", [
    (1, 4, True, None), (3, 2, True, None), (4, 4, True, 4),
    (8, 6, True, 6), (8, 9, True, None), (16, 4, False, None),
])
def test_nvfp4_grouped_dispatch(monkeypatch, m, threshold, available, expected):
    block = _nvfp4_block("cpu", threshold)
    projections = (block.experts.gate_up_proj, block.experts.down_proj)
    offsets = torch.arange(8 * m + 1, dtype=torch.int32).clamp_max(8) * m
    ids = torch.arange(8 * m, dtype=torch.int32)
    rows = ids.view(8, m).T.contiguous()

    def route(*args):
        return torch.full((m, 8), 0.125), offsets, ids, ids % m, rows

    calls = []

    def grouped(x, xs, q, bs, gs, expert_ids, out, expert_offsets, out_dtype, mma_min_rows=None):
        assert expert_offsets is (None if m == 1 else offsets)
        assert expert_ids is ids
        assert q.data_ptr() == projections[len(calls)].weight.data_ptr()
        calls.append((x.shape[0], mma_min_rows))
        return out.zero_() if out is not None else torch.zeros((8 * m, q.shape[1]), dtype=out_dtype)

    def resolve(name, device):
        if name == "nvfp4_moe_grouped_occupancy":
            assert m >= 4 and m >= threshold
            return grouped if available else None
        if name == "nvfp4_moe_grouped_dp4a_ws":
            return grouped

    # Exercise the CUDA dispatch boundary with CPU tensors and stand-in launches.
    flat = torch.randn(m, 128)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is flat))
    monkeypatch.setattr(comfy_ops, "resolve_comfy_kitchen_nvrtc_op", resolve)
    routed, slots, weights, path = block._forward_routed_device_compact(flat, torch.randn(m, 256), route, None)
    out, _ = block._scatter_weighted_out(routed, slots, weights, m, 128, flat.dtype, None, None)
    assert path == "nvfp4_grouped_cuda" and out.shape == flat.shape
    assert calls == [(1 if m == 1 else 8 * m, expected), (8 * m, expected)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_occupancy_graph_replay():
    block = _nvfp4_block("cuda", 4)
    block.experts.down_proj._nvfp4_global_scale[8:] = 0.5
    flat = torch.full((8, 128), 0.125, device="cuda")
    logits = torch.zeros(8, 256, device="cuda")
    logits[:, :8] = 1
    route = comfy_ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", flat.device)
    assert comfy_ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_occupancy", flat.device) is not None

    def project():
        routed, slots, weights, path = block._forward_routed_device_compact(flat, logits, route, None)
        out, _ = block._scatter_weighted_out(routed, slots, weights, 8, 128, flat.dtype, None, None)
        assert path == "nvfp4_grouped_cuda"
        return out

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        project()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = project()

    # Capture with eight populated experts, then replay with 64 singletons.
    block.moe_mma_min_rows = 9
    reference = project()
    graph.replay()
    torch.testing.assert_close(result, reference)
    logits.zero_().scatter_(1, torch.arange(8, 72, device="cuda").view(8, 8), 1.0)
    graph.replay()
    torch.testing.assert_close(result, project())
    torch.testing.assert_close(result, reference * 0.5)


def test_g32_review_fixes_precision_hooks_set_weight_and_metadata() -> None:
    torch.manual_seed(7)
    ops_fp = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    ops_q = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=False)

    # Fix 10: malformed comfy_quant JSON must raise ValueError instead of falling back to G32 defaults.
    lin_bad = ops_q.Linear(64, 32, bias=False, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="Invalid comfy_quant metadata"):
        lin_bad.load_state_dict({
            "weight": torch.randint(-100, 100, (32, 64), dtype=torch.int8),
            "weight_scale": torch.ones((32, 2), dtype=torch.float16),
            "comfy_quant": torch.tensor(list(b"{not-json"), dtype=torch.uint8),
        })

    # Fix 3: full_precision_mm=True and full_precision_matrix_mult=True bypass G32 fast/grouped/prequant paths.
    adp = comfy_ops.Dp4aInt8LinearAdapter.from_float_weight(torch.randn(32, 64) * 0.1, group_size=32)
    lin_fp = ops_fp.Linear(64, 32, bias=True, device="cpu", dtype=torch.float32)
    lin_fp.set_g32_adapter(adp)
    lin_fp.bias = torch.nn.Parameter(torch.zeros(32), requires_grad=False)
    assert not comfy_ops.is_g32_prequant_eligible(lin_fp, torch.device("cpu"))
    assert comfy_ops.g32_linear_group_forward(torch.randn(1, 64), (lin_fp, lin_fp)) is None
    def _fail_fast(*_a, **_kw):
        raise AssertionError("fast adapter must not run under full_precision_mm=True")
    orig_fwd = adp.forward
    adp.forward = _fail_fast
    try:
        out_fp = lin_fp(torch.randn(1, 64))
        assert out_fp.dtype == torch.float32
    finally:
        adp.forward = orig_fwd

    # Fix 5: weight_function and bias_function apply exactly once when comfy_cast_weights=True.
    lin_hook = ops_fp.Linear(64, 32, bias=True, device="cpu", dtype=torch.float32)
    lin_hook.set_g32_adapter(adp)
    lin_hook.bias = torch.nn.Parameter(torch.ones(32), requires_grad=False)
    lin_hook.comfy_cast_weights = True
    wf_calls = []
    bf_calls = []
    lin_hook.weight_function = [lambda w: (wf_calls.append(w.dtype), w * 2.0)[1]]
    lin_hook.bias_function = [lambda b: (bf_calls.append(b.dtype), b + 3.0)[1]]
    x = torch.randn(2, 64)
    out_hook = lin_hook(x)
    ref_hook = torch.nn.functional.linear(x, adp.dequantize_weight(dtype=torch.float32, device="cpu") * 2.0, torch.full((32,), 4.0))
    assert wf_calls == [torch.float32]
    assert bf_calls == [torch.float32]
    torch.testing.assert_close(out_hook, ref_hook, atol=1e-5, rtol=1e-5)

    # Fix 6: set_weight() keeps patched float weights lossless and allows restoring original INT8 weight.
    lin_patch = ops_q.Linear(64, 32, bias=False, device="cpu", dtype=torch.float32)
    lin_patch.set_g32_adapter(adp)
    orig_param = lin_patch.weight
    orig_out = lin_patch(x)
    deq = lin_patch.convert_weight(orig_param)
    assert deq.dtype == torch.float32
    patched_w = deq + 0.5
    assert lin_patch.set_weight(patched_w, return_weight=True).dtype == torch.float32
    lin_patch.set_weight(patched_w)
    assert lin_patch.weight.dtype == torch.float32
    torch.testing.assert_close(lin_patch(x), torch.nn.functional.linear(x, patched_w), atol=1e-5, rtol=1e-5)
    lin_patch.weight = orig_param
    torch.testing.assert_close(lin_patch(x), orig_out, atol=1e-5, rtol=1e-5)


def test_convrot_hadamard_cache_is_bounded_and_clearable() -> None:
    comfy_ops.clear_convrot_hadamard_cache()
    h4 = comfy_ops.build_convrot_hadamard(4, device="cpu", dtype=torch.float32)
    assert h4.shape == (4, 4)
    assert len(comfy_ops._CONVROT_HADAMARD_CACHE) == 1
    # group_size > max (256) must not be retained globally
    h1024 = comfy_ops.build_convrot_hadamard(1024, device="cpu", dtype=torch.float32)
    assert h1024.shape == (1024, 1024)
    assert len(comfy_ops._CONVROT_HADAMARD_CACHE) == 1
    comfy_ops.clear_convrot_hadamard_cache()
    assert len(comfy_ops._CONVROT_HADAMARD_CACHE) == 0


def test_nvfp4_linear_bank_metadata_validation_and_bias() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    moe = ops.MoEExperts(2, 64, 32, bias=True, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="Unsupported comfy_quant format"):
        moe.load_state_dict({
            "w4_qdata": torch.zeros((2, 32, 32), dtype=torch.uint8),
            "w4_block_scale": torch.zeros((2, 32, 4), dtype=torch.uint8),
            "w4_global_scale": torch.ones((2,), dtype=torch.float32),
            "comfy_quant": torch.tensor(list(b'{"format":"bogus"}'), dtype=torch.uint8),
        }, strict=False)
    bias = torch.full((2, 32), 1.25, dtype=torch.float32)
    moe.load_state_dict({
        "w4_qdata": torch.zeros((2, 32, 32), dtype=torch.uint8),
        "w4_block_scale": torch.zeros((2, 32, 4), dtype=torch.uint8),
        "w4_global_scale": torch.ones((2,), dtype=torch.float32),
        "bias": bias,
        "comfy_quant": torch.tensor(list(json.dumps({"format": comfy_ops.NVFP4_LINEAR_FORMAT_V1}).encode("utf-8")), dtype=torch.uint8),
    }, strict=True)
    torch.testing.assert_close(moe.bias, bias)
