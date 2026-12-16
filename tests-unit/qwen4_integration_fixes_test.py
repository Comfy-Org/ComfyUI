# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Qwen4 loader, Dyn 2-tier bank, NVFP4 boundary, ConvRot DP4A,
VMM dynamic pins/residency, CUDA Graph signature keying, hybrid prefix cache,
and transactional speculative decoding."""

from __future__ import annotations

import gc
import threading
import weakref
from typing import Any

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management as mm
import comfy.ops as comfy_ops
import comfy.sd as comfy_sd
try:
    from comfy.hybrid_prefix_cache import HybridPrefixCache
    _HAS_PREFIX_CACHE = True
except ImportError:
    HybridPrefixCache = None
    _HAS_PREFIX_CACHE = False
from comfy.llm_streaming_controls import (
    FP16_GROUP64_MAX_SCALE,
    KV_FORMAT_INT8_BUTTERFLY_PER_TOKEN_FP32,
    KV_FORMAT_INT8_GROUP64_FP16,
    GranularCudaGraphScheduler,
    LlmStreamingSession,
    dequantize_kv_int8_butterfly,
    quantize_kv_by_format,
    quantize_kv_int8_group64,
    register_prefix_cache_vbars_hook,
    releasable_streaming_memory_bytes,
)
from comfy.model_patcher import CallbacksMP, ModelPatcher
from comfy.speculative_draft_runner import (
    DraftProposal,
    HybridStateCheckpointer,
    SpeculativeVerifyEngine,
)
from comfy.text_encoders.llama import FixedKVCache
from comfy.text_encoders.qwen35 import LinearKV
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


def test_qwen4_detection_and_incomplete_rejection() -> None:
    sd_lm = {
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros(4, 64),
        "model.language_model.layers.0.linear_attn.A_log": torch.zeros(4),
    }
    assert comfy_sd.detect_te_model(sd_lm) == comfy_sd.TEModel.QWEN4

    sd_plain = {
        "model.layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros(4, 64),
        "model.layers.0.self_attn.indexer.index_qk_proj.weight": torch.zeros(320, 64),
    }
    assert comfy_sd.detect_te_model(sd_plain) == comfy_sd.TEModel.QWEN4

    with pytest.raises(ValueError, match="Unsupported or incomplete Qwen4"):
        comfy_sd.detect_te_model(
            {"model.layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros(4, 64)}
        )


def test_dyn_2tier_bank_loader_validation_and_malformed_rejection() -> None:
    ops_cls = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    e_cnt, n_out, k_in = 4, 32, 256
    w4_ids = torch.tensor([0, 2], dtype=torch.int16)
    st_ids = torch.tensor([1, 3], dtype=torch.int16)
    mask = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)

    sd = {
        "tier_mask": mask,
        "w4_expert_ids": w4_ids,
        "st16_expert_ids": st_ids,
        "gate_up_proj.w4_qdata": torch.zeros((2, n_out, k_in // 2), dtype=torch.uint8),
        "gate_up_proj.w4_block_scale": torch.ones((2, n_out, k_in // 16), dtype=torch.float8_e4m3fn),
        "gate_up_proj.w4_global_scale": torch.ones((2,), dtype=torch.float32),
        "gate_up_proj.st16_tiles": torch.zeros((2, n_out // 16, k_in // 256, 328), dtype=torch.int32),
    }
    mod = ops_cls.MoEExperts(e_cnt, k_in, n_out, bias=False, device="cpu", dtype=torch.bfloat16)
    mod._load_from_state_dict(sd, "gate_up_proj.", {}, True, [], [], [])
    assert mod.weight is not None
    assert mod.dyn_bank is not None
    assert mod.dyn_bank.num_w4_experts == 2 and mod.dyn_bank.num_st16_experts == 2

    bad_mod = ops_cls.MoEExperts(e_cnt, k_in, n_out, bias=False, device="cpu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="tier_mask"):
        bad_mod._load_from_state_dict(
            {"gate_up_proj.w4_qdata": torch.zeros((2, n_out, k_in // 2), dtype=torch.uint8)},
            "gate_up_proj.",
            {},
            True,
            [],
            [],
            [],
        )


def test_nvfp4_comfy_to_dyn_boundary_conversion_exact() -> None:
    import comfy_kitchen as ck
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout

    torch.manual_seed(0)
    w = torch.randn((2, 128, 256), dtype=torch.bfloat16)
    qdatas, bscales, gscales = [], [], []
    w_refs = []
    for e in range(2):
        qd, params = TensorCoreNVFP4Layout.quantize(w[e])
        qdatas.append(qd)
        bscales.append(params.block_scale)
        gscales.append(params.scale)
        w_refs.append(ck.dequantize_nvfp4(qd, params.scale, params.block_scale, torch.float32))

    bank = comfy_ops.convert_comfy_nvfp4_to_dyn_layout(
        torch.stack(qdatas, dim=0),
        torch.stack(bscales, dim=0),
        torch.stack(gscales, dim=0),
        out_features=128,
        in_features=256,
    )
    assert bank.w4_layout_id == comfy_ops.NVFP4_LAYOUT_DYN_LOWFIRST_LINEAR
    for e in range(2):
        w_conv = bank.dequantize_expert(e, dtype=torch.float32)
        rel = float(((w_conv - w_refs[e]).norm() / w_refs[e].norm()).item())
        assert rel < 1e-4, f"Expert {e} NVFP4 boundary rel err {rel}"


def test_convrot_dp4a_scale_normalization_and_basis_parity() -> None:
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    torch.manual_seed(7)
    w = torch.randn((32, 512), dtype=torch.bfloat16)
    x = torch.randn((3, 512), dtype=torch.bfloat16)
    qw, params = TensorWiseINT8Layout.quantize(
        w, is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256
    )
    assert tuple(params.scale.shape) == (32, 1)
    adapter = comfy_ops.Dp4aInt8LinearAdapter(qw, params.scale, convrot=True, convrot_groupsize=256)
    assert tuple(adapter.scale_1d.shape) == (32,)
    y_adp = adapter.forward(x, use_dp4a_kernel=False)
    w_ref = TensorWiseINT8Layout.dequantize(qw, params)
    y_ref = torch.nn.functional.linear(x.float(), w_ref.float())
    rel = float(((y_adp.float() - y_ref).norm() / y_ref.norm()).item())
    assert rel < 0.005


@pytest.mark.skipif(not _HAS_VMM_SLAB, reason="Requires optional vmm_slab_patcher add-on")
def test_vmm_dynamic_pins_callbacks_and_expert_residency() -> None:
    dev = torch.device("cpu")
    m = torch.nn.Linear(8, 8)
    p = VmmModelPatcherDynamic(m, load_device=dev, offload_device=dev, size=2 * DEFAULT_PAGE_BYTES, ephemeral_scratch=True)
    p.acquire_prompt_ref()
    assert m.dynamic_pins[dev]["prompt_refs"] == 1
    p.release_prompt_ref()

    log: list[str] = []
    p.add_callback_with_key(CallbacksMP.ON_UNLOAD_RAM, "state", lambda _p: log.append("unload_ram"))
    p.add_callback_with_key(CallbacksMP.ON_DETACH, "state", lambda _p, _ua: log.append("detach"))
    p.partially_unload_ram(1024)
    p.detach(unpatch_all=True)
    assert log == ["unload_ram", "detach"]

    p.patches["w"] = [("lora",)]
    routed = p.route_to_native_if_unsupported()
    assert isinstance(routed, ModelPatcher) and not isinstance(routed, VmmModelPatcherDynamic)
    p.patches.clear()
    p.close()

    pool = VmmPool(total_bytes=4 * DEFAULT_PAGE_BYTES, device=dev, chunk_bytes=DEFAULT_PAGE_BYTES, ephemeral_scratch=True)
    cache = ShadowArcExpertSlabCache(num_slots=2, slot_bytes=DEFAULT_PAGE_BYTES, two_hit_admission=False, vmm_pool=pool)
    cache.access("E0", pin=True)
    assert pool.unmap_bytes(4 * DEFAULT_PAGE_BYTES, respect_pins=True) == 0
    assert cache.lookup("E0") is not None
    cache.unpin("E0")
    assert pool.unmap_bytes(4 * DEFAULT_PAGE_BYTES, respect_pins=True) == DEFAULT_PAGE_BYTES
    assert cache.lookup("E0") is None
    pool.destroy()


def test_cuda_graph_scheduler_keying_and_kv_formats() -> None:
    sched = GranularCudaGraphScheduler(num_layers=8, block_size=4)
    for m in (1, 8, 32):
        x = torch.ones((m, 16))
        out, mode = sched.run_segment(0, lambda _s, t=x: t * 2, capture_fn=lambda _s, fn: (lambda: fn(_s)), inputs=x, phase="decode")
        assert mode == "capture" and tuple(out.shape) == (m, 16)
        out2, mode2 = sched.run_segment(0, lambda _s, t=x: t * 2, capture_fn=lambda _s, fn: (lambda: fn(_s)), inputs=x, phase="decode")
        assert mode2 == "replay" and tuple(out2.shape) == (m, 16)
    assert sched.invalidate_on_offload() == 3

    adv = torch.full((2, 4, 256), 65504.0, dtype=torch.float16)
    q, sc = quantize_kv_int8_group64(adv)
    assert float(sc.max().item()) <= FP16_GROUP64_MAX_SCALE
    assert torch.isfinite(q.to(torch.float16) * sc.repeat_interleave(64, dim=-1)).all()

    p_i32, sc_f32, fid = quantize_kv_by_format(
        torch.randn((2, 8, 256), dtype=torch.bfloat16),
        format_id=KV_FORMAT_INT8_BUTTERFLY_PER_TOKEN_FP32,
    )
    assert fid == KV_FORMAT_INT8_BUTTERFLY_PER_TOKEN_FP32
    assert p_i32.dtype == torch.int32 and tuple(p_i32.shape) == (2, 8, 64)
    assert sc_f32 is not None and sc_f32.dtype == torch.float32 and tuple(sc_f32.shape) == (2, 8)
    assert dequantize_kv_int8_butterfly(p_i32, sc_f32).shape == (2, 8, 256)


@pytest.mark.skipif(not _HAS_PREFIX_CACHE, reason="Requires optional hybrid_prefix_cache add-on")
def test_hybrid_prefix_cache_full_state_and_pressure_reclaim() -> None:
    class _Eng:
        def __init__(self) -> None:
            self.gdn_states = torch.randn((2, 2, 4), dtype=torch.float32)
            self.gdn_conv_live = torch.randn((2, 2, 4), dtype=torch.bfloat16)
            self.ple_conv_live = torch.randn((2, 2, 4), dtype=torch.bfloat16)
            self.qsa_k = torch.ones((1, 2, 8, 64), dtype=torch.int8)
            self.qsa_v = torch.ones((1, 2, 8, 64), dtype=torch.int8)
            self.qsa_k_scale = torch.full((1, 2, 8, 1), 1.5, dtype=torch.float16)
            self.qsa_v_scale = torch.full((1, 2, 8, 1), 0.5, dtype=torch.float16)
            self.qsa_indexer_k_raw = torch.randn((1, 1, 8, 16), dtype=torch.bfloat16)
            self.qsa_indexer_k_pooled = torch.randn((1, 1, 2, 16), dtype=torch.bfloat16)
            self.qsa_positions = torch.arange(8, dtype=torch.int64)
            self.ple_token_history = [1, 2, 3]
            self.kv_layout_id = KV_FORMAT_INT8_GROUP64_FP16
            self.model_fingerprint = "fp_v1"
            self.d_pos_gpu = torch.tensor(3, dtype=torch.int64)

    eng = _Eng()
    orig_ks = eng.qsa_k_scale[:, :, :3, :].clone()
    orig_pool = eng.qsa_indexer_k_pooled.clone()
    pc = HybridPrefixCache(max_bytes=16 * 1024 * 1024)
    pc.snapshot_from_engine(eng, [1, 2, 3])
    eng.qsa_k_scale.fill_(9.0)
    eng.qsa_indexer_k_pooled.zero_()
    eng.ple_token_history = [99]
    pc.restore_to_engine(eng, [1, 2, 3])
    assert torch.equal(eng.qsa_k_scale[:, :, :3, :], orig_ks)
    assert torch.equal(eng.qsa_indexer_k_pooled, orig_pool)
    assert eng.ple_token_history == [1, 2, 3]
    register_prefix_cache_vbars_hook()
    assert releasable_streaming_memory_bytes() >= pc.total_bytes
    mm.soft_empty_cache()
    assert pc.total_bytes == 0


def test_speculative_transactional_commit_and_point_mass_stochastic() -> None:
    shared = FixedKVCache.shared(batch=1, device=torch.device("cpu"))
    fk = FixedKVCache.zeros(1, 2, 16, 8, torch.device("cpu"), torch.bfloat16, shared)
    lk = LinearKV(
        key=torch.zeros((1, 4, 8)),
        value=torch.zeros((1, 2, 8, 8)),
        index=0,
        position=shared[0],
        seqlen=shared[1],
        ctl=torch.zeros(16, dtype=torch.int32),
        ctl_tracker={"host": [torch.zeros(16, dtype=torch.int32)] * 2, "parity": 0, "copied": None, "single": torch.zeros(14, dtype=torch.int32), "path": None, "tree": None, "step": None},
    )
    chk = HybridStateCheckpointer([lk, fk])
    chk.checkpoint()
    fk.index = 4
    lk.index = 4
    lk.uncommitted = 4
    chk.commit_or_rollback(accepted_draft_count=3, total_draft_k=3)
    assert fk.index == 4 and lk.index == 4

    # Deterministic draft at positive temperature uses exact point mass (never silently greedy)
    tl = torch.tensor([[[0.0, 0.0], [0.0, 0.0]]], dtype=torch.bfloat16)
    prop = DraftProposal(draft_tok_ids=torch.tensor([[0]], dtype=torch.long), draft_logits=None, is_deterministic=True)
    eng = SpeculativeVerifyEngine(verify_mode="zero_mat")
    counts = [0, 0]
    for s in range(200):
        res = eng.verify(tl, prop, temperature=1.0, top_p=1.0, seed=s + 50)
        assert res.backend_used == "point_mass_stochastic"
        counts[int(res.next_tokens[0, 0].item())] += 1
    assert counts[0] > 50 and counts[1] > 50


def test_session_traceback_free_interrupt_and_request_cancel() -> None:
    ref_holder: list[Any] = []

    def _run():
        sess = LlmStreamingSession(allow_fallback_tokenizer=True)

        def _step(i: int) -> torch.Tensor:
            buf = torch.empty((1024, 256), dtype=torch.float32)
            ref_holder.append(weakref.ref(buf))
            raise mm.InterruptProcessingException("cancel")

        res = sess.stream_generate(_step, max_new_tokens=4, raise_on_interrupt=False)
        assert res["interrupted"] is True
        assert sess.last_interrupt_exception.__traceback__ is None
        return sess

    s = _run()
    gc.collect()
    assert ref_holder[0]() is None

    ev = threading.Event()
    res2 = s.stream_generate(
        lambda i: (ev.set() if i == 1 else None) or torch.zeros(8),
        max_new_tokens=6,
        cancel_event=ev,
        raise_on_interrupt=False,
    )
    assert res2["interrupted"] is True and res2["tokens_emitted"] == 2
    s.close()
