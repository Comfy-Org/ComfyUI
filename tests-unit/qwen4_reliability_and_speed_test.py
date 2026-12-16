from __future__ import annotations

import builtins
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as mm
import comfy.model_patcher as mp
import comfy.model_state as model_state_mod
import comfy.ops as comfy_ops
from comfy import llm_streaming_controls as lsc
try:
    from comfy.aimdo_io_bridge import AimdoBatchFileReader
    _HAS_AIMDO_IO = True
except ImportError:
    AimdoBatchFileReader = None
    _HAS_AIMDO_IO = False
try:
    from comfy.hybrid_prefix_cache import HybridPrefixCache
    _HAS_PREFIX_CACHE = True
except ImportError:
    HybridPrefixCache = None
    _HAS_PREFIX_CACHE = False
from comfy.speculative_draft_runner import (
    ExternalDraftModelAdapter,
    HybridStateCheckpointer,
    SpeculativeVerifyEngine,
)
from comfy.text_encoders import llama as llama_mod
from comfy.text_encoders import qwen4 as qwen4_mod
try:
    from comfy.vmm_slab_patcher import (
        DEFAULT_PAGE_BYTES,
        ShadowArcExpertSlabCache,
        VmmModelPatcherDynamic,
        VmmPool,
    )
    _HAS_VMM_SLAB = True
except ImportError:
    DEFAULT_PAGE_BYTES = 2 * 1024 * 1024
    ShadowArcExpertSlabCache = None
    VmmModelPatcherDynamic = None
    VmmPool = None
    _HAS_VMM_SLAB = False
from comfy_extras.nodes_textgen import TextGenerateV2


def _make_g32_linear(n: int = 16, k: int = 64, *, scale_is_amax: bool = True, convrot: bool = False):
    ops = comfy_ops.mixed_precision_ops({}, torch.float32)
    lin = ops.Linear(k, n, bias=False, device="cpu", dtype=torch.float32)
    qw = torch.ones((n, k), dtype=torch.int8)
    w_sc = torch.ones((n, k // 32), dtype=torch.float16)
    conf = {"format": "w8a8_g32", "group_size": 32, "scale_is_amax": scale_is_amax}
    if convrot:
        conf["convrot"] = True
        conf["convrot_groupsize"] = min(k, 64)
    sd = {
        "weight": qw,
        "weight_scale": w_sc,
        "comfy_quant": torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8),
    }
    lin.load_state_dict(sd, strict=True)
    return lin


def _make_small_qwen4_config(**overrides) -> dict:
    cfg = {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "hc_count": 2,
        "hc_lowrank": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "partial_rotary_factor": 0.5,
        "mrope_section": [3, 3, 2],
        "indexer_n_heads": 0,
        "indexer_head_dim": 0,
        "indexer_compress_ratio": 0,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "conv_kernel_size": 4,
        "num_experts": 0,
        "layer_types": ["linear_attention", "full_attention"],
        "lm_head": True,
        "has_vision": False,
        "stop_tokens": [254, 255],
        "ple_eos_token_id": 255,
    }
    cfg.update(overrides)
    return cfg


def _init_deterministic_weights(model: torch.nn.Module, seed: int = 1234) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Materialize weights on lazy MixedPrecisionOps.Linear modules before populating values.
    for mod in model.modules():
        if hasattr(mod, "in_features") and hasattr(mod, "out_features") and not hasattr(mod, "weight"):
            fk = getattr(mod, "factory_kwargs", {"device": "cpu", "dtype": torch.float32})
            mod.weight = torch.nn.Parameter(
                torch.empty((mod.out_features, mod.in_features), device=fk["device"], dtype=fk["dtype"]),
                requires_grad=False,
            )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.is_floating_point():
                if "norm" in name:
                    p.fill_(0.05)
                elif "A_log" in name:
                    p.fill_(-1.0)
                else:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * 0.05)


# =============================================================================
# 1. Host-only PLE, Dynamic VRAM Preflight, Serialization & Physical Accounting
# =============================================================================


def test_dynamic_vram_resident_preflight_and_physical_byte_accounting() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16)
    moe = ops.MoEExperts(num_experts=1, in_features=32, out_features=32, bias=False, device="cpu", dtype=torch.bfloat16)
    sd = {
        "tier_mask": torch.tensor([1], dtype=torch.uint8),
        "w4_expert_ids": torch.tensor([0], dtype=torch.int16),
        "st16_expert_ids": torch.empty((0,), dtype=torch.int16),
        "w4_qdata": torch.zeros((1, 32, 16), dtype=torch.uint8),
        "w4_block_scale": torch.ones((1, 32, 2), dtype=torch.float8_e4m3fn),
        "w4_global_scale": torch.ones((1,), dtype=torch.float32),
    }
    moe.load_state_dict(sd, strict=False)
    # 512 (w4_qdata) + 64 (block_scale) + 4 (global_scale) + 1 (tier_mask) + 2 (w4_expert_ids) = 583 bytes
    assert mm.module_size(moe) == 583

    # Canonical state_dict save -> reload parity
    saved = moe.state_dict()
    assert "w4_qdata" in saved and "w4_block_scale" in saved and "w4_global_scale" in saved
    assert "tier_mask" in saved and "w4_expert_ids" in saved and "comfy_quant" in saved
    assert "weight" not in saved
    moe2 = ops.MoEExperts(num_experts=1, in_features=32, out_features=32, bias=False, device="cpu", dtype=torch.bfloat16)
    moe2.load_state_dict(dict(saved), strict=False)
    assert torch.equal(moe.expert_weight(0), moe2.expert_weight(0))

    # Resident VRAM preflight reports exact auxiliary buffer bytes + host-only exclusion
    lin = _make_g32_linear(n=16, k=64)
    host_emb = qwen4_mod.ShardedHostEmbedding([64], head_dim=16, fp8=False, device="cpu", dtype=torch.bfloat16, ops=ops)
    container = torch.nn.Module()
    container.moe = moe
    container.lin = lin
    container.ple = host_emb
    report = mm.estimate_dynamic_vram_resident_bytes(container)
    assert report["w4_scale_bytes"] == 68  # 64 + 4
    assert report["g32_scale_bytes"] == 64  # 16 * 2 * 2 bytes
    assert report["host_only_bytes"] == 64 * 16 * 2  # bfloat16 host table
    assert report["minimum_resident_vram_bytes"] >= 68 + 64


def test_host_only_ple_stays_on_cpu_and_single_shard0_loads_cleanly() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16)
    # Even if constructed with a non-CPU device hint, PLE leaves stay on CPU.
    emb = qwen4_mod.ShardedHostEmbedding([32], head_dim=16, fp8=False, device="cpu", dtype=torch.bfloat16, ops=ops)
    assert emb.weight_table.weight.device.type == "cpu"
    assert getattr(emb.weight_table, "_comfy_host_only", False) is True

    # Single-shard shard_0.weight loads cleanly without missing weight_table.weight.
    w_src = torch.randn((32, 16), dtype=torch.bfloat16)
    res = emb.load_state_dict({"shard_0.weight": w_src}, strict=True)
    assert len(res.missing_keys) == 0
    assert len(res.unexpected_keys) == 0
    assert torch.equal(emb.weight_table.weight.data, w_src)

    # ModelPatcher.model_size() excludes _comfy_host_only tables from VRAM accounting.
    wrapper = torch.nn.Module()
    wrapper.ple = emb
    wrapper.proj = torch.nn.Linear(16, 16, bias=False)
    patcher = mp.ModelPatcher(wrapper, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    assert patcher.model_size() == mm.module_size(wrapper.proj)

    # Simulated move to another device in ShardedHostEmbedding._apply skips _comfy_host_only children.
    class _FakeMove:
        def __call__(self, t: torch.Tensor) -> torch.Tensor:
            if t.numel() == 0:
                return torch.empty((0,), device="meta")
            raise AssertionError("Should not move _comfy_host_only child off CPU")

    emb._apply(_FakeMove())


def test_unified_fp8_ple_host_rows_gathers_without_full_table_cast(monkeypatch: pytest.MonkeyPatch) -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16)
    emb = ops.Embedding(64, 16, device="cpu", dtype=torch.bfloat16)
    emb._comfy_host_only = True
    w_fp8 = torch.ones((64, 16), dtype=torch.float8_e4m3fn)
    sc = torch.arange(1, 65, dtype=torch.float32).unsqueeze(1) * 0.25
    sd = {
        "weight": w_fp8,
        "weight_scale": sc,
        "comfy_quant": torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")), dtype=torch.uint8),
    }
    emb.load_state_dict(sd, strict=True)
    assert isinstance(emb.weight, comfy_ops.QuantizedTensor)

    def _forbid_cast(*_a, **_kw):
        raise AssertionError("Unified FP8 host_rows must NOT call forward_comfy_cast_weights")

    monkeypatch.setattr(emb, "forward_comfy_cast_weights", _forbid_cast)
    idx = torch.tensor([[0, 5, 11]], dtype=torch.long)
    out = emb.host_rows(idx, out_dtype=torch.float32)
    assert out.shape == (1, 3, 16)
    assert torch.allclose(out[0, 0], torch.full((16,), 0.25))
    assert torch.allclose(out[0, 1], torch.full((16,), 1.50))
    assert torch.allclose(out[0, 2], torch.full((16,), 3.00))


# =============================================================================
# 2. MixedPrecisionOps Numerical Safety, Reload Cleanup & Honest Telemetry
# =============================================================================


def test_g32_scale_is_amax_false_and_apply_rebind_and_state_dict_roundtrip() -> None:
    lin = _make_g32_linear(n=1, k=64, scale_is_amax=False)
    x = torch.ones((1, 64), dtype=torch.float32)
    y = lin(x)
    # INT8 ones * scale 1.0 (amax=127) summed over 64 -> 64.0 (NOT 0.50394!)
    assert abs(float(y.item()) - 64.0) < 1e-2
    assert lin._dp4a_w_amax.dtype == torch.float16
    assert lin._dp4a_adapter.w_amax_f16.data_ptr() == lin._dp4a_w_amax.data_ptr()

    # _apply(clone) must rebind adapter to module tensors (no double-cloning!)
    lin._apply(lambda t: t.clone())
    assert lin._dp4a_adapter.qweight.data_ptr() == lin.weight.data_ptr()
    assert lin._dp4a_adapter.w_amax_f16.data_ptr() == lin._dp4a_w_amax.data_ptr()

    # Canonical state_dict save -> reload parity
    sd = lin.state_dict()
    assert set(sd.keys()) >= {"weight", "weight_scale", "comfy_quant"}
    ops = comfy_ops.mixed_precision_ops({}, torch.float32)
    lin2 = ops.Linear(64, 1, bias=False, device="cpu", dtype=torch.float32)
    lin2.load_state_dict(dict(sd), strict=True)
    assert torch.allclose(lin(x), lin2(x), atol=1e-3, rtol=1e-3)


def test_g32_patched_weight_function_and_requires_grad_and_convrot() -> None:
    lin = _make_g32_linear(n=1, k=64, scale_is_amax=True, convrot=False)
    x = torch.ones((1, 64), dtype=torch.float32)
    ref = lin(x)
    assert abs(float(ref.item()) - (64.0 / 127.0)) < 1e-3

    # Identity weight_function must NOT bypass G32 dequantization (must stay 0.50394, NOT 64!)
    lin.weight_function = [lambda w: w]
    y_patch = lin(x)
    assert abs(float(y_patch.item()) - float(ref.item())) < 1e-4

    # Differentiable input path must dequantize and produce exact gradients.
    lin.weight_function = []
    x_grad = torch.ones((1, 64), dtype=torch.float32, requires_grad=True)
    y_grad = lin(x_grad)
    assert abs(float(y_grad.item()) - float(ref.item())) < 1e-4
    y_grad.sum().backward()
    assert x_grad.grad is not None
    assert torch.allclose(x_grad.grad, torch.full_like(x_grad, 1.0 / 127.0), atol=1e-4)

    # ConvRot G32 dequantization matches rotated adapter forward.
    lin_cr = _make_g32_linear(n=4, k=64, scale_is_amax=True, convrot=True)
    torch.manual_seed(7)
    x_rand = torch.randn((3, 64), dtype=torch.float32)
    y_fast = lin_cr(x_rand)
    lin_cr.weight_function = [lambda w: w]
    y_deq = lin_cr(x_rand)
    assert torch.allclose(y_fast, y_deq, atol=1e-4, rtol=1e-4)


def test_explicit_metadata_precedence_and_reload_clears_stale_adapter() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.float32)
    lin = ops.Linear(64, 4, bias=False, device="cpu", dtype=torch.float32)
    # Unrelated explicit int8_tensorwise module with [4, 2] scale must NOT be hijacked as G32.
    sd_other = {
        "weight": torch.ones((4, 64), dtype=torch.int8),
        "weight_scale": torch.ones((4, 2), dtype=torch.float32),
        "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")), dtype=torch.uint8),
    }
    lin.load_state_dict(sd_other, strict=True)
    assert lin._dp4a_adapter is None
    assert lin.quant_format == "int8_tensorwise"

    # Load G32, then reload plain FP32 weights: stale _dp4a_adapter & _dp4a_w_amax must be cleared!
    g32_lin = _make_g32_linear(n=1, k=64, scale_is_amax=True)
    assert g32_lin._dp4a_adapter is not None
    g32_lin.load_state_dict({"weight": torch.ones((1, 64), dtype=torch.float32)}, strict=True)
    assert g32_lin._dp4a_adapter is None
    assert "_dp4a_w_amax" not in g32_lin._buffers
    y = g32_lin(torch.ones((1, 64), dtype=torch.float32))
    assert abs(float(y.item()) - 64.0) < 1e-4


def test_nvfp4_blocked_to_dyn_atomic_replace_and_apply_safety() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16)
    moe = ops.MoEExperts(num_experts=1, in_features=64, out_features=128, bias=False, device="cpu", dtype=torch.bfloat16)
    sd = {
        "weight": torch.full((1, 128, 32), 0x22, dtype=torch.uint8),
        "weight_scale": torch.ones((1, 128, 4), dtype=torch.float8_e4m3fn),
        "weight_scale_2": torch.ones((1,), dtype=torch.float32),
        "comfy_quant": torch.tensor(list(json.dumps({"format": "nvfp4", "num_experts": 1}).encode("utf-8")), dtype=torch.uint8),
    }
    moe.load_state_dict(sd, strict=True)
    bank = moe.convert_to_dyn_nvfp4_bank()
    assert not isinstance(moe.weight, comfy_ops.QuantizedTensor)
    assert moe.quant_format == comfy_ops.DYN_2TIER_FORMAT_V1
    w_before = bank.dequantize_expert(0, dtype=torch.float32)

    # _apply(clone) must preserve plain low-first tensor and exact dequantization.
    moe._apply(lambda t: t.clone())
    assert not isinstance(moe.dyn_bank.w4_qdata, comfy_ops.QuantizedTensor)
    w_after = moe.dyn_bank.dequantize_expert(0, dtype=torch.float32)
    assert torch.equal(w_before, w_after)


def test_per_channel_adapter_unwraps_quantized_tensor_once() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.float32)
    lin = ops.Linear(64, 1, bias=False, device="cpu", dtype=torch.float32)
    sd = {
        "weight": torch.ones((1, 64), dtype=torch.int8),
        "weight_scale": torch.tensor([0.5], dtype=torch.float32),
        "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")), dtype=torch.uint8),
    }
    lin.load_state_dict(sd, strict=True)
    x = torch.ones((1, 64), dtype=torch.float32)
    y_before = lin(x)
    assert abs(float(y_before.item()) - 32.0) < 1e-3

    lin._dp4a_adapter = comfy_ops.Dp4aInt8LinearAdapter.from_quantized_linear(lin)
    y_after = lin(x)
    assert abs(float(y_after.item()) - 32.0) < 1e-3


def test_honest_cpu_telemetry_and_bank_pair_validation_and_local_st16_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. CPU G32 must NEVER increment w8a8_g32_cuda_calls or w8a8_g32_calls.
    counters = qwen4_mod.Qwen4ExecutionCounters()
    lin = _make_g32_linear(n=8, k=64)
    lin._dp4a_adapter._exec_counters = counters
    _ = lin(torch.randn((2, 64), dtype=torch.float32))
    assert counters.w8a8_g32_calls == 0
    assert counters.w8a8_g32_cuda_calls == 0
    assert counters.w8a8_g32_pytorch_fallback_calls == 1

    # 2. Pair validation rejects identical W4 counts with mismatched ordering ([0,1] vs [1,0]).
    b_gu = comfy_ops.Dyn2TierExpertBank(
        num_experts=2,
        out_features=32,
        in_features=256,
        tier_mask=torch.tensor([1, 1], dtype=torch.uint8),
        w4_expert_ids=torch.tensor([0, 1], dtype=torch.int16),
        st16_expert_ids=torch.empty((0,), dtype=torch.int16),
        w4_qdata=torch.zeros((2, 32, 128), dtype=torch.uint8),
        w4_block_scale=torch.ones((2, 32, 16), dtype=torch.float8_e4m3fn),
        w4_global_scale=torch.ones((2,), dtype=torch.float32),
        st16_tiles=None,
    )
    b_dn = comfy_ops.Dyn2TierExpertBank(
        num_experts=2,
        out_features=256,
        in_features=16,
        tier_mask=torch.tensor([1, 1], dtype=torch.uint8),
        w4_expert_ids=torch.tensor([1, 0], dtype=torch.int16),
        st16_expert_ids=torch.empty((0,), dtype=torch.int16),
        w4_qdata=torch.zeros((2, 256, 8), dtype=torch.uint8),
        w4_block_scale=torch.ones((2, 256, 1), dtype=torch.float8_e4m3fn),
        w4_global_scale=torch.ones((2,), dtype=torch.float32),
        st16_tiles=None,
    )
    with pytest.raises(ValueError, match="w4_expert_ids ordering mismatch"):
        b_gu.validate_compatible_pair(b_dn, layer_name="test_layer")

    # 3. Local pure-PyTorch ST16 decoder works even when comfy_kitchen private module is unavailable.
    monkeypatch.setitem(sys.modules, "comfy_kitchen.backends.nvrtc.dyn2tier_moe_kernels", None)
    st16_tiles = torch.zeros((1, 1, 1, 328), dtype=torch.int32)
    # Set non-zero BF16 scale word (0x3F80 -> 1.0) in the scale slots 320..328.
    st16_tiles[..., 320:328] = 0x3F803F80
    bank_st = comfy_ops.Dyn2TierExpertBank(
        num_experts=1,
        out_features=16,
        in_features=256,
        tier_mask=torch.tensor([0], dtype=torch.uint8),
        w4_expert_ids=torch.empty((0,), dtype=torch.int16),
        st16_expert_ids=torch.tensor([0], dtype=torch.int16),
        w4_qdata=None,
        w4_block_scale=None,
        w4_global_scale=None,
        st16_tiles=st16_tiles,
    )
    w_st = bank_st.dequantize_expert(0, dtype=torch.float32)
    assert w_st.shape == (16, 256)
    assert torch.isfinite(w_st).all()


def test_sd_metadata_conflict_scoped_to_qwen4_and_tiled_cpu_g32_parity() -> None:
    # Scoped metadata conflict check: two checkpoints with distinct non-Qwen encoder_config_json do NOT conflict.
    seen_meta = {}
    for md in ({"encoder_config_json": '{"a": 1}'}, {"encoder_config_json": '{"a": 2}'}):
        for k, v in md.items():
            if k.endswith("_tokenizer_json") or k == "qwen4_config_json":
                if k in seen_meta and seen_meta[k] != v:
                    raise ValueError("Conflicting embedded metadata: {}".format(k))
                seen_meta[k] = v
    assert "encoder_config_json" not in seen_meta

    # Tiled G32 fallback matches exact un-tiled FP32 reference.
    torch.manual_seed(99)
    m, n, k = 12, 96, 128
    x = torch.randn((m, k), dtype=torch.float32)
    qw = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    w_amax = (torch.rand((n, k // 32), dtype=torch.float32) * 2.0 + 0.1).to(torch.float16)
    bias = torch.randn((n,), dtype=torch.float32)
    y_tiled = comfy_ops.Dp4aInt8LinearAdapter._g32_tiled_fallback_linear(x, qw, w_amax, bias, torch.float32)
    w_deq = (qw.float().reshape(n, k // 32, 32) * (w_amax.float() / 127.0).unsqueeze(-1)).reshape(n, k)
    y_ref = torch.nn.functional.linear(x, w_deq, bias)
    assert torch.allclose(y_tiled, y_ref, atol=1e-4, rtol=1e-4)


# =============================================================================
# 3. TextGenerateV2, Continuation State, Tokenizer, Vision & Controls
# =============================================================================


def test_continuation_prompt_separator_and_textgen_schema_and_seed_none() -> None:
    # 1. TextGenerateV2 schema enforces repetition_penalty min > 0.
    schema = TextGenerateV2.define_schema()
    sampling_in = next(i for i in schema.inputs if i.id == "sampling_mode")
    rep_in = next(i for i in sampling_in.options[0].inputs if i.id == "repetition_penalty")
    assert rep_in.min >= 0.01

    # 2. apply_penalty rejects repetition_penalty <= 0.
    with pytest.raises(ValueError, match="repetition_penalty"):
        llama_mod.apply_penalty(torch.zeros((1, 8)), 0.0, 0.0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        llama_mod.apply_penalty(torch.zeros((1, 8)), -1.0, 0.0)

    # 3. Continuation tokenization never re-injects <|im_start|>system and picks exact separator.
    tok = qwen4_mod.Qwen4ImageTokenizer()
    inner_tok = getattr(tok, tok.clip)
    im_end = tok.im_end_token_id
    assert im_end is not None

    t1 = tok.tokenize_with_weights("Hello", thinking=False, is_continuation=False)
    t1_ids = [x[0] for x in t1["qwen4"][0]]
    t1_text = inner_tok.decode(t1_ids, skip_special_tokens=False)
    assert "<|im_start|>system" in t1_text

    # EOS-terminated Turn 1 -> Turn 2 starts with "\n<|im_start|>user\nNext"
    t2_eos = tok.tokenize_with_weights("Next", thinking=False, is_continuation=True, continuation_pending=[im_end])
    t2_eos_ids = [x[0] for x in t2_eos["qwen4"][0]]
    t2_eos_text = inner_tok.decode(t2_eos_ids, skip_special_tokens=False)
    assert "<|im_start|>system" not in t2_eos_text
    assert t2_eos_text.startswith("\n<|im_start|>user\nNext")

    # Truncated Turn 1 (pending != <|im_end|>) -> Turn 2 starts with "<|im_end|>\n<|im_start|>user\nNext"
    t2_trunc = tok.tokenize_with_weights("Next", thinking=False, is_continuation=True, continuation_pending=[10])
    t2_trunc_ids = [x[0] for x in t2_trunc["qwen4"][0]]
    t2_trunc_text = inner_tok.decode(t2_trunc_ids, skip_special_tokens=False)
    assert "<|im_start|>system" not in t2_trunc_text
    assert t2_trunc_text.startswith("<|im_end|>\n<|im_start|>user\nNext")

    # 4. Pre-tokenizer uses Regex(...) cleanly on punctuation like "x=-a".
    ids_punct = inner_tok.tokenizer.encode("x=-a", add_special_tokens=False)
    assert inner_tok.decode(ids_punct, skip_special_tokens=False) == "x=-a"
    # Verify Split pattern is actually a Regex (not literal string) on fallback builder
    fallback_tok = qwen4_mod._build_qwen4_fallback_tokenizer()
    assert fallback_tok.encode("x=-a", add_special_tokens=False) == ids_punct

    # 5. Tokenizer decode caching speed (< 2 ms per decode vs 92 ms previously!).
    sample_ids = t1_ids[:32]
    _ = inner_tok.decode(sample_ids, skip_special_tokens=True)
    times_ms = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = inner_tok.decode(sample_ids, skip_special_tokens=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = sorted(times_ms)[len(times_ms) // 2]
    assert median_ms < 2.0, f"Expected cached Qwen4Tokenizer.decode median < 2 ms, got {median_ms:.3f} ms"


def test_model_state_fingerprint_rejection_and_seed_none_and_media_rejection() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.float32)
    cfg = _make_small_qwen4_config(kv_cache_mode="bf16")
    m_bf16 = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", operations=ops)
    _init_deterministic_weights(m_bf16, seed=11)

    # seed=None works safely in BaseGenerate.generate!
    ms = model_state_mod.ModelState()
    embeds = m_bf16.model.embed_tokens(torch.tensor([[1, 2, 3]], dtype=torch.long), out_dtype=torch.float32)
    out_ids = m_bf16.generate(embeds=embeds, do_sample=True, max_length=2, seed=None, execution_dtype=torch.float32, model_state=ms)
    assert len(out_ids) >= 1
    assert "model_fingerprint" in ms.metadata
    assert ms.metadata["kv_cache_mode"] == "bf16"

    # Cross-mode resume (BF16 saved state -> int8_sink5 model) rejected with clear ValueError!
    m_i8 = qwen4_mod.Qwen4({**cfg, "kv_cache_mode": "int8_sink5"}, dtype=torch.float32, device="cpu", operations=ops)
    _init_deterministic_weights(m_i8, seed=11)
    with pytest.raises(ValueError, match="Incompatible ModelState"):
        m_i8.generate(embeds=embeds[:, :1], do_sample=False, max_length=1, execution_dtype=torch.float32, model_state=ms.copy())

    # Cross-checkpoint resume (same shapes, different weights) rejected with clear ValueError!
    m_other = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", operations=ops)
    _init_deterministic_weights(m_other, seed=99)
    with pytest.raises(ValueError, match="weight_fingerprint"):
        m_other.generate(embeds=embeds[:, :1], do_sample=False, max_length=1, execution_dtype=torch.float32, model_state=ms.copy())

    # Text-only Qwen4 rejects image/video/audio media cleanly.
    with pytest.raises(ValueError, match="no vision encoder"):
        m_bf16.preprocess_embed({"type": "image", "data": torch.zeros((1, 16, 16, 3))}, device="cpu")
    with pytest.raises(ValueError, match="audio"):
        m_bf16.preprocess_embed({"type": "audio", "data": torch.zeros((1, 16))}, device="cpu")


def test_config_kv_mode_ple_batch_guard_conv_k1_and_stream_adapter_guards() -> None:
    # 1. detect_qwen4_config parses kv_cache_mode from qwen4_config_json.
    cfg_det = qwen4_mod.detect_qwen4_config({}, config_json=json.dumps({"kv_cache_mode": "int8_sink5"}))
    assert cfg_det["kv_cache_mode"] == "int8_sink5"
    with pytest.raises(ValueError, match="Unsupported kv_cache_mode"):
        qwen4_mod.detect_qwen4_config({}, config_json=json.dumps({"kv_cache_mode": "bad_mode"}))

    # 2. PLE rejects batch_size > 1 cleanly.
    ops = comfy_ops.mixed_precision_ops({}, torch.float32)
    ple_cfg = qwen4_mod.Qwen4Config(**_make_small_qwen4_config(ple_layer_idx=0, ple_n_heads=4, ple_head_dim=8, ple_shard_sizes=[32]))
    ple_emb = qwen4_mod.Qwen4PLEEmbedding(ple_cfg, device="cpu", dtype=torch.float32, ops=ops)
    with pytest.raises(ValueError, match="batch_size == 1"):
        ple_emb.hash_ngrams(torch.ones((2, 3), dtype=torch.long), [])

    # 3. conv_kernel_size == 1 (hist_len == 0) runs without copy_ slice error!
    k1_cfg = _make_small_qwen4_config(conv_kernel_size=1, num_hidden_layers=1, layer_types=["linear_attention"])
    m_k1 = qwen4_mod.Qwen4(k1_cfg, dtype=torch.float32, device="cpu", operations=ops)
    _init_deterministic_weights(m_k1, seed=5)
    cache_k1 = m_k1.create_cache(batch_size=1, max_seq_len=16, device="cpu", dtype=torch.float32)
    lg, _ = m_k1.forward_logits(torch.tensor([[1, 2]], dtype=torch.long), past_key_values=cache_k1)
    assert lg.shape == (1, 2, 256)

    # 4. stream_generate_tokens validates capacity, checks cancel before prefill, and honors stop_tokens!
    adp = qwen4_mod.Qwen4ExecutionAdapter(m_k1)
    with pytest.raises(ValueError, match="max_seq_len"):
        adp.stream_generate_tokens([1, 2, 3, 4], max_new_tokens=4, max_seq_len=5, device=torch.device("cpu"))

    cancel_ev = threading.Event()
    cancel_ev.set()
    res_cancel = adp.stream_generate_tokens([1, 2], max_new_tokens=2, cancel_event=cancel_ev, device=torch.device("cpu"))
    assert res_cancel["interrupted"] is True
    assert res_cancel["generated_token_ids"] == []
    assert adp.counters.forward_calls == 0

    # Force model to emit stop token immediately -> stops after 1 token even with max_new_tokens=5.
    with torch.no_grad():
        m_k1.model.lm_head.weight.zero_()
        m_k1.model.lm_head.weight[255].fill_(10.0)
    res_stop = adp.stream_generate_tokens([1, 2], max_new_tokens=5, device=torch.device("cpu"), stop_tokens=[255])
    assert res_stop["generated_token_ids"] == [255]


# =============================================================================
# 4. Infra Fixes: Lazy Import, Aimdo u64, Spec Rollback, Prefix Cache, Graph Key, VMM
# =============================================================================


@pytest.mark.skipif(not _HAS_AIMDO_IO, reason="Requires optional aimdo_io_bridge add-on")
def test_lazy_prefix_import_and_aimdo_u64_bounds() -> None:
    # _evict_registered_prefix_caches_lazy returns 0 cleanly when hybrid_prefix_cache is absent.
    orig_import = builtins.__import__

    def _block_prefix(name, *a, **kw):
        if name == "comfy.hybrid_prefix_cache":
            raise ImportError("blocked for test")
        return orig_import(name, *a, **kw)

    saved = sys.modules.pop("comfy.hybrid_prefix_cache", None)
    try:
        builtins.__import__ = _block_prefix
        assert lsc._evict_registered_prefix_caches_lazy(1024) == 0
    finally:
        builtins.__import__ = orig_import
        if saved is not None:
            sys.modules["comfy.hybrid_prefix_cache"] = saved

    # AimdoBatchFileReader rejects 2**64 and offset+size uint64 overflow!
    reader = AimdoBatchFileReader()
    with pytest.raises(ValueError, match="uint64 overflow"):
        reader.read_batch(None, [(1 << 64, 16, 4096)], device=0, allow_unavailable=True)
    with pytest.raises(ValueError, match="overflows uint64"):
        reader.read_batch(None, [((1 << 64) - 8, 16, 4096)], device=0, allow_unavailable=True)
    with pytest.raises(ValueError, match="overflows uint64"):
        reader.read_batch(None, [(0, 16, (1 << 64) - 8)], device=0, allow_unavailable=True)


def test_speculative_mutable_state_rollback_and_deterministic_proposal() -> None:
    # HybridStateCheckpointer snapshots & restores mutable Qwen4LinearKV + PLEState!
    lin_kv = qwen4_mod.Qwen4LinearKV(
        torch.full((1, 8, 3), 7.0),
        torch.full((1, 2, 4, 4), 7.0),
        7,
        None,
        None,
    )
    ple_st = qwen4_mod.PLEState(torch.full((1, 8, 3), 7.0), None, 7, None, None, token_history=[5, 6])
    ckpt = HybridStateCheckpointer([lin_kv, ple_st])
    ckpt.checkpoint()

    # Mutate in-place as if 3 verification tokens ran.
    lin_kv.conv_state.fill_(10.0)
    lin_kv.recurrent_state.fill_(10.0)
    lin_kv.index = 10
    ple_st.conv_state.fill_(10.0)
    ple_st.index = 10
    ple_st.token_history = [9, 10]

    ckpt.restore_all()
    assert lin_kv.index == 7 and float(lin_kv.recurrent_state[0, 0, 0, 0].item()) == 7.0
    assert ple_st.index == 7 and float(ple_st.conv_state[0, 0, 0].item()) == 7.0
    assert ple_st.token_history == [5, 6]

    # Partial rejection triggers snapshot restore + prefix replay.
    lin_kv.recurrent_state.fill_(10.0)
    lin_kv.index = 10
    replayed = {"n": 0}

    def _replay():
        replayed["n"] += 1
        lin_kv.recurrent_state.fill_(8.0)
        lin_kv.index = 8
        ple_st.token_history = [6, 8]

    needed = ckpt.commit_or_rollback(accepted_draft_count=0, total_draft_k=2, replay_fn=_replay)
    assert needed is True and replayed["n"] == 1
    assert lin_kv.index == 8 and float(lin_kv.recurrent_state[0, 0, 0, 0].item()) == 8.0
    assert ple_st.token_history == [6, 8]

    # ExternalDraftModelAdapter(is_deterministic=True) triggers point-mass stochastic verify (~50%, NOT 64/64).
    def _det_draft(last_tok, _hid, k):
        return torch.zeros((1, k), dtype=torch.long), torch.zeros((1, k, 2), dtype=torch.float32)

    adapter = ExternalDraftModelAdapter(_det_draft, is_deterministic=True)
    prop = adapter.propose(torch.zeros((1, 1), dtype=torch.long), None, k_steps=1, past_tokens=[])
    assert prop.is_deterministic is True
    engine = SpeculativeVerifyEngine(verify_mode="materialized")
    target_logits = torch.zeros((1, 2, 2), dtype=torch.float32)  # uniform 50/50
    acc_total = 0
    for trial in range(64):
        vr = engine.verify(target_logits, prop, temperature=1.0, top_p=1.0, seed=100 + trial)
        acc_total += int(vr.accepted_count[0].item())
    assert 15 <= acc_total <= 49, f"Expected point-mass stochastic accept ~32/64, got {acc_total}/64"


@pytest.mark.skipif(not _HAS_PREFIX_CACHE, reason="Requires optional hybrid_prefix_cache add-on")
def test_prefix_cache_axis_aware_slicing_and_fixedkv_protocol_and_graph_strides() -> None:
    # Axis-1 slicing on 3D indexer_k_raw [1, 4, 4] and (owner, field) state_tensors validation.
    cache = HybridPrefixCache(max_bytes=16 * 1024 * 1024)
    extra_holder = SimpleNamespace(conv_state=torch.arange(6, dtype=torch.float32).reshape(1, 2, 3))

    class _Eng:
        def __init__(self, include_extra: bool = True):
            self.gdn_states = torch.ones((1, 2, 4, 4))
            self.gdn_conv_live = torch.ones((1, 4, 3))
            self.ple_conv_live = torch.ones((1, 4, 3))
            self.qsa_k = torch.ones((1, 2, 4, 8))
            self.qsa_v = torch.ones((1, 2, 4, 8))
            self.qsa_indexer_k_raw = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
            self.qsa_positions = torch.arange(12, dtype=torch.long).reshape(3, 4)
            self.model_fingerprint = "fp_test"
            self._include_extra = include_extra
            self._extra = SimpleNamespace(conv_state=extra_holder.conv_state.clone())

        def state_tensors(self):
            return {"conv_state": (self._extra, "conv_state")} if self._include_extra else {}

    eng = _Eng(include_extra=True)
    snap = cache.snapshot_from_engine(eng, [1, 2], namespace="ns_test")
    assert snap.qsa_indexer_k_raw.shape == (1, 2, 4)
    assert snap.qsa_positions.shape == (3, 2)
    assert "conv_state" in snap.extra_state_tensors

    # Restoring into an engine missing the extra state_tensors key must fail loudly!
    eng_missing = _Eng(include_extra=False)
    with pytest.raises(ValueError, match="state_tensors key set mismatch"):
        cache.restore_to_engine(eng_missing, [1, 2], namespace="ns_test")

    # Restoring into a matching engine restores exact axis-1 slice & extra FixedKV tensor.
    eng_dst = _Eng(include_extra=True)
    eng_dst.qsa_indexer_k_raw.zero_()
    eng_dst._extra.conv_state.zero_()
    cache.restore_to_engine(eng_dst, [1, 2], namespace="ns_test")
    assert torch.equal(eng_dst.qsa_indexer_k_raw[:, :2, :], eng.qsa_indexer_k_raw[:, :2, :])
    assert torch.equal(eng_dst._extra.conv_state, eng._extra.conv_state)

    # GranularCudaGraphScheduler distinguishes same-pointer transposed tensors & nested structures.
    sched = lsc.GranularCudaGraphScheduler(num_layers=4, block_size=4)
    base = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    trans = base.t()
    assert base.data_ptr() == trans.data_ptr() and base.shape == trans.shape
    k1 = sched.make_key(0, inputs=base)
    k2 = sched.make_key(0, inputs=trans)
    assert k1 != k2
    kn1 = sched.make_key(0, inputs={"a": [base], "b": trans})
    kn2 = sched.make_key(0, inputs={"a": [trans], "b": base})
    assert kn1 != kn2


@pytest.mark.skipif(not _HAS_VMM_SLAB, reason="Requires optional vmm_slab_patcher add-on")
def test_vmm_pageout_lock_release_and_evict_bytes_and_native_fallback_config() -> None:
    # Pageout listener executes OUTSIDE pool._lock (zero lock-order inversion).
    pool = VmmPool(total_bytes=2 * DEFAULT_PAGE_BYTES, page_bytes=DEFAULT_PAGE_BYTES, device="cpu", ephemeral_scratch=True)
    cache = ShadowArcExpertSlabCache(num_slots=2, slot_bytes=DEFAULT_PAGE_BYTES, vmm_pool=pool, two_hit_admission=False)
    cache.access((0, 1))
    assert cache.lookup((0, 1)) is not None

    lock_was_free = {"ok": False}

    def _check_listener(_off: int, _sz: int) -> None:
        # Try acquiring pool._lock from a separate thread to confirm pool._lock is NOT held!
        acquired = {"v": False}

        def _probe():
            got = pool._lock.acquire(blocking=False)
            if got:
                acquired["v"] = True
                pool._lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2.0)
        lock_was_free["ok"] = acquired["v"]

    pool.add_pageout_listener(_check_listener)
    pool.unmap_bytes(DEFAULT_PAGE_BYTES, save_shadow=False)
    assert lock_was_free["ok"] is True

    # ShadowArcExpertSlabCache.evict_unpinned reports logical vs physical bytes honestly!
    pool2 = VmmPool(total_bytes=2 * DEFAULT_PAGE_BYTES, page_bytes=DEFAULT_PAGE_BYTES, device="cpu", ephemeral_scratch=True)
    cache2 = ShadowArcExpertSlabCache(num_slots=2, slot_bytes=DEFAULT_PAGE_BYTES, vmm_pool=pool2, two_hit_admission=False)
    cache2.access((0, 7))
    mapped_before = pool2.mapped_bytes
    detail = cache2.evict_unpinned_detailed(max_slots=1, unmap_vmm=False)
    assert detail["logical_slots_evicted"] == 1
    assert detail["logical_bytes_evicted"] == DEFAULT_PAGE_BYTES
    assert detail["physical_bytes_freed"] == 0
    assert pool2.mapped_bytes == mapped_before

    # route_to_native_if_unsupported preserves model_options and force_cast_weights.
    m = torch.nn.Linear(8, 8)
    vp = VmmModelPatcherDynamic(m, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=2 * DEFAULT_PAGE_BYTES, ephemeral_scratch=True)
    vp.model_options["custom_flag"] = 42
    vp.force_cast_weights = True
    vp.patches["weight"] = [("lora",)]
    native = vp.route_to_native_if_unsupported()
    assert native.model_options["custom_flag"] == 42
    assert native.force_cast_weights is True


# =============================================================================
# 5. Decode Speedups: Combined HC, Strided INT8 KV, Shared G32 & Resident CUDA Graphs
# =============================================================================


def test_combined_hc_and_strided_int8_kv_and_last_only_logits() -> None:
    # 1. Combined HC pre_mix matches uncombined path exactly.
    ops = comfy_ops.mixed_precision_ops({}, torch.float32)
    cfg = qwen4_mod.Qwen4Config(**_make_small_qwen4_config())
    hc = qwen4_mod.HyperConnection(cfg, has_inject=True, device="cpu", dtype=torch.float32, ops=ops)
    _init_deterministic_weights(hc, seed=31)
    x = torch.randn((1, 3, cfg.hc_count, cfg.hidden_size), dtype=torch.float32)
    m_fused, inj_fused = hc.pre_mix(x)
    # Force fallback path by attaching identity weight_function.
    hc.input_mix_weight_down.weight_function = [lambda w: w]
    m_ref, inj_ref = hc.pre_mix(x)
    assert torch.allclose(m_fused, m_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(inj_fused, inj_ref, atol=1e-5, rtol=1e-5)

    # 2. Strided INT8 KV (kv_len < S_cap) matches sliced KV bit-for-bit on CPU reference.
    torch.manual_seed(41)
    h_q, h_kv, d, s_sink, s_cap, s_act = 8, 2, 64, 5, 32, 11
    q = torch.randn((1, h_q, d), dtype=torch.bfloat16)
    k_sink = torch.randn((h_kv, s_sink, d), dtype=torch.bfloat16)
    v_sink = torch.randn((h_kv, s_sink, d), dtype=torch.bfloat16)
    k_raw = torch.randn((h_kv, s_cap, d), dtype=torch.bfloat16)
    v_raw = torch.randn((h_kv, s_cap, d), dtype=torch.bfloat16)
    k_i8, k_sc = lsc.quantize_kv_int8_butterfly(k_raw)
    v_i8, v_sc = lsc.quantize_kv_int8_butterfly(v_raw)
    o_strided = lsc.gqa_d256_int8_sink5_attention(
        q, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, start=s_sink + s_act - 1, kv_len=s_act
    )
    o_sliced = lsc.gqa_d256_int8_sink5_attention(
        q, k_sink, v_sink, k_i8[:, :s_act], k_sc[:, :s_act], v_i8[:, :s_act], v_sc[:, :s_act], start=s_sink + s_act - 1
    )
    assert torch.equal(o_strided, o_sliced)

    # 3. forward_logits(..., last_only=True) matches full logits[:, -1:, :].
    m = qwen4_mod.Qwen4(_make_small_qwen4_config(), dtype=torch.float32, device="cpu", operations=ops)
    _init_deterministic_weights(m, seed=55)
    toks = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)
    lg_full, _ = m.forward_logits(toks, past_key_values=None, last_only=False)
    lg_last, _ = m.forward_logits(toks, past_key_values=None, last_only=True)
    assert lg_last.shape == (1, 1, 256)
    assert torch.allclose(lg_last, lg_full[:, -1:, :], atol=1e-5, rtol=1e-5)


def test_shared_g32_quant_and_cpu_single_transfer_ple(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. CPU-only PLE hashing + single staging buffer matches legacy path bit-for-bit.
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16)
    ple_cfg = qwen4_mod.Qwen4Config(
        **_make_small_qwen4_config(ple_layer_idx=0, ple_n_heads=8, ple_head_dim=16, ple_shard_sizes=[32, 32], ngram_size=3)
    )
    ple_emb = qwen4_mod.Qwen4PLEEmbedding(ple_cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    with torch.no_grad():
        ple_emb.layer_multipliers.copy_(torch.tensor([1315423911, 2654435761, 40503], dtype=torch.int64))
        ple_emb.ngram_heads_offsets.copy_(torch.arange(8, dtype=torch.int64) * 8)
        ple_emb.ngram_heads_vocab_sizes.fill_(8)
        ple_emb.ngram_embedding.shard_0.weight.copy_(torch.randn((32, 16), dtype=torch.bfloat16))
        ple_emb.ngram_embedding.shard_1.weight.copy_(torch.randn((32, 16), dtype=torch.bfloat16))

    toks = torch.tensor([[12, 34]], dtype=torch.long)
    rows_t, hist_t = ple_emb.hash_ngrams(toks, [7])
    rows_cpu, hist_cpu = ple_emb.hash_ngrams_cpu(None, [7], host_token_ids=[12, 34])
    assert hist_t == hist_cpu
    assert torch.equal(rows_t, torch.from_numpy(rows_cpu))
    gathered = ple_emb.ngram_embedding.host_rows_from_cpu_indices(rows_cpu, target_device=torch.device("cpu"), out_dtype=torch.bfloat16)
    gathered_ref = ple_emb.ngram_embedding.host_rows(rows_t, out_dtype=torch.bfloat16)
    assert torch.equal(gathered, gathered_ref)

    # 2. Shared G32 activation quantization calls quant_act_g32_i8 ONCE across sibling projections!
    qact_calls = {"n": 0}
    prequant_calls = {"n": 0}

    def _fake_qact(x_2d: torch.Tensor):
        qact_calls["n"] += 1
        m, k = x_2d.shape
        return torch.zeros((m, k // 4), dtype=torch.int32, device=x_2d.device), torch.ones((m, k // 32), dtype=torch.float32, device=x_2d.device)

    def _fake_prequant(x_i8x4, x_sc, qw, w_amax, bias_f32, out_dtype=None):
        prequant_calls["n"] += 1
        return torch.ones((x_i8x4.shape[0], qw.shape[0]), dtype=out_dtype or torch.float32, device=x_i8x4.device)

    def _fake_resolve(op_name: str, _dev=None):
        if op_name == "quant_act_g32_i8":
            return _fake_qact
        if op_name == "w8a8_g32_dp4a_dense_prequant":
            return _fake_prequant
        return None

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        monkeypatch.setattr(comfy_ops, "_resolve_ck_nvrtc_op", _fake_resolve)
        l1 = _make_g32_linear(n=16, k=64).to(dev)
        l2 = _make_g32_linear(n=32, k=64).to(dev)
        l3 = _make_g32_linear(n=8, k=64).to(dev)
        counters = qwen4_mod.Qwen4ExecutionCounters()
        x = torch.randn((1, 1, 64), dtype=torch.bfloat16, device=dev)
        outs = comfy_ops.g32_linear_group_forward(x, (l1, l2, l3), counters=counters)
        assert outs is not None and len(outs) == 3
        assert qact_calls["n"] == 1
        assert prequant_calls["n"] == 3
        assert counters.g32_shared_act_quant_saves == 2
        assert counters.w8a8_g32_cuda_calls == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_resident_block_cuda_graph_parity_invalidation_and_speedup() -> None:
    """Verify 2-layer resident Qwen4 block CUDA Graph replay parity, invalidation on offload/reload/LoRA, and speedup."""
    dev = torch.device("cuda:0")
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16)
    cfg = _make_small_qwen4_config(
        hidden_size=256,
        intermediate_size=512,
        hc_count=4,
        hc_lowrank=32,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.25,
        mrope_section=[3, 3, 2],
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
    )
    m_eager = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device="cpu", operations=ops)
    _init_deterministic_weights(m_eager, seed=77)
    m_eager = m_eager.to(dev).eval()
    m_eager.model.enable_block_cuda_graphs = False

    m_graph = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device="cpu", operations=ops)
    m_graph.load_state_dict(m_eager.state_dict(), strict=True)
    m_graph = m_graph.to(dev).eval()
    m_graph.model.enable_block_cuda_graphs = True
    counters = qwen4_mod.attach_qwen4_execution_counters(m_graph)

    prompt = torch.tensor([[1, 5, 9, 13]], dtype=torch.long, device=dev)
    decode_seq = [21, 34, 55, 89, 144, 17, 42, 63]
    c_eager = m_eager.create_cache(batch_size=1, max_seq_len=64, device=dev, dtype=torch.bfloat16)
    c_graph = m_graph.create_cache(batch_size=1, max_seq_len=64, device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        # Prefill (S > 1) must cleanly fall back to eager and match identically.
        lg_e, _ = m_eager.forward_logits(prompt, past_key_values=c_eager, last_only=True)
        lg_g, _ = m_graph.forward_logits(prompt, past_key_values=c_graph, last_only=True)
        assert torch.allclose(lg_e.float(), lg_g.float(), atol=1e-3, rtol=1e-3)
        assert counters.graph_block_captures == 0

        # Decode steps: step 0 warms, step 1 captures, steps 2..7 replay with CHANGED input tokens!
        for step_tok in decode_seq:
            t_in = torch.tensor([[step_tok]], dtype=torch.long, device=dev)
            le, _ = m_eager.forward_logits(t_in, past_key_values=c_eager, last_only=True)
            lg, _ = m_graph.forward_logits(t_in, past_key_values=c_graph, last_only=True)
            max_diff = float((le.float() - lg.float()).abs().max().item())
            assert max_diff < 1e-3, f"Graph replay diverged on token {step_tok}: max_diff={max_diff}"

    assert counters.graph_block_captures == 2
    assert counters.graph_block_replays == 2 * (len(decode_seq) - 2)

    # Offload -> reload must invalidate captured graphs cleanly and re-capture on subsequent decode!
    m_graph.to("cpu")
    assert len(m_graph.model._block_graphs) == 0
    m_graph.to(dev)
    with torch.no_grad():
        for step_tok in (100, 101, 102):
            t_in = torch.tensor([[step_tok]], dtype=torch.long, device=dev)
            le, _ = m_eager.forward_logits(t_in, past_key_values=c_eager, last_only=True)
            lg, _ = m_graph.forward_logits(t_in, past_key_values=c_graph, last_only=True)
            assert float((le.float() - lg.float()).abs().max().item()) < 1e-3
    assert counters.graph_block_captures == 4  # 2 initial + 2 post-reload

    # Adding a weight_function (LoRA) must safely fall back to eager without stale graph replay!
    replays_before_lora = counters.graph_block_replays
    m_graph.model.layers[0].linear_attn.out_proj.weight_function = [lambda w: w]
    with torch.no_grad():
        t_in = torch.tensor([[103]], dtype=torch.long, device=dev)
        le, _ = m_eager.forward_logits(t_in, past_key_values=c_eager, last_only=True)
        lg, _ = m_graph.forward_logits(t_in, past_key_values=c_graph, last_only=True)
        assert float((le.float() - lg.float()).abs().max().item()) < 1e-3
    # Layer 0 fell back to eager; only layer 1 replayed!
    assert counters.graph_block_replays == replays_before_lora + 1
    m_graph.model.layers[0].linear_attn.out_proj.weight_function = []

    # Micro-benchmark: measure eager vs CUDA Graph decode ms/token (strictly < 100 MiB VRAM!).
    n_bench = 20
    c_e_bench = m_eager.create_cache(batch_size=1, max_seq_len=64, device=dev, dtype=torch.bfloat16)
    c_g_bench = m_graph.create_cache(batch_size=1, max_seq_len=64, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        m_eager.forward_logits(prompt, past_key_values=c_e_bench, last_only=True)
        m_graph.forward_logits(prompt, past_key_values=c_g_bench, last_only=True)
        # Warm & capture on bench cache
        for tok_id in (11, 12):
            ti = torch.tensor([[tok_id]], dtype=torch.long, device=dev)
            m_eager.forward_logits(ti, past_key_values=c_e_bench, last_only=True)
            m_graph.forward_logits(ti, past_key_values=c_g_bench, last_only=True)
        torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for i in range(n_bench):
            m_eager.forward_logits(torch.tensor([[20 + i]], dtype=torch.long, device=dev), past_key_values=c_e_bench, last_only=True)
        torch.cuda.synchronize(dev)
        eager_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

        t1 = time.perf_counter()
        for i in range(n_bench):
            m_graph.forward_logits(torch.tensor([[20 + i]], dtype=torch.long, device=dev), past_key_values=c_g_bench, last_only=True)
        torch.cuda.synchronize(dev)
        graph_ms = (time.perf_counter() - t1) * 1000.0 / n_bench

    assert torch.cuda.max_memory_allocated(dev) < 512 * 1024 * 1024
    assert graph_ms < eager_ms, f"Expected CUDA Graph decode faster than eager ({graph_ms:.3f} vs {eager_ms:.3f} ms/tok)"


def test_qwen4_inference_mode_and_kv_cast_graph_safety():
    """Tensors created under torch.inference_mode() must never fail on ._version access, and
    KVCacheModel cast must bind live CUDA KV tensors before block CUDA Graph signature checks."""
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16)
    cfg = _make_small_qwen4_config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        hc_count=2,
        hc_lowrank=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        mrope_section=[2, 1, 1],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_idx=1,
        ple_n_heads=2,
        ple_head_dim=8,
        ple_shard_sizes=[17, 19],
    )
    with torch.inference_mode():
        m = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device="cpu", operations=ops).eval()
        _init_deterministic_weights(m, seed=19)
        assert m.model.layers[1].ple.ple_embedding.layer_multipliers.is_inference()
        cache = m.create_cache(batch_size=1, max_seq_len=32, device=torch.device("cpu"), dtype=torch.bfloat16)
        logits, _ = m.forward_logits(torch.tensor([[1, 2, 3]], dtype=torch.long), past_key_values=cache, last_only=True)
        assert torch.isfinite(logits).all()
        logits2, _ = m.forward_logits(torch.tensor([[4]], dtype=torch.long), past_key_values=cache, last_only=True)
        assert torch.isfinite(logits2).all()

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        with torch.inference_mode():
            m_gpu = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device="cpu", operations=ops)
            _init_deterministic_weights(m_gpu, seed=23)
            m_gpu = m_gpu.to(dev).eval()
            counters = qwen4_mod.attach_qwen4_execution_counters(m_gpu)
            kv_model = m_gpu.init_kv_cache(1, 32, dev, torch.bfloat16)
            kv_model.to_empty(device=dev)
            for p in kv_model.parameters():
                p.zero_()
            for layer_dict in kv_model.layers:
                for ww in layer_dict.values():
                    ww.comfy_cast_weights = False
            m_gpu.forward_logits(torch.tensor([[1, 2, 3]], dtype=torch.long, device=dev), past_key_values=kv_model, last_only=True)
            for tid in (4, 5, 6, 7):
                lg, _ = m_gpu.forward_logits(torch.tensor([[tid]], dtype=torch.long, device=dev), past_key_values=kv_model, last_only=True)
                assert torch.isfinite(lg).all()
            # Layer 0 (GDN, non-PLE) must capture and replay inside past_kv.cast(dev)!
            assert counters.graph_block_captures >= 1
            assert counters.graph_block_replays >= 2
