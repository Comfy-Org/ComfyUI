"""CPU unit & stack integration tests for comfy.llm_streaming_controls (U1 + U2 + U3 + U4).

Runs under ``CUDA_VISIBLE_DEVICES=""`` and exercises:
  - ``LlmStreamingSession`` with real ``comfy.model_management.interrupt_current_processing()``
    and mid-step ``InterruptProcessingException`` unwind
  - Frozen ``LlmBridgeControls`` (8-bit ``lm_head`` default, BF16 ``65280.0`` KV clamp + ``nan_to_num``,
    ``W4A16``/``W4A8``/``W6A8`` MoE dispatch + prefill-only ``NVFP4 M>=64`` guard, BF16 HC invariant)
  - 4-block ``GranularCudaGraphScheduler`` capture/replay/invalidation/eager fallback
  - Non-invasive ``vbars_free()`` -> ``prefix_caches_release_memory()`` pressure wiring
  - End-to-end ``U1 + U2 + U3 + U4`` stack integration with ``comfy.ops`` on base commit
"""

from __future__ import annotations

import dataclasses
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.llm_streaming_controls as lsc
import comfy.memory_management as memory_management
import comfy.model_management as model_management
import comfy.ops
try:
    from comfy.aimdo_io_bridge import (
        MIB,
        RamCacheReleaseBridge,
        ZeroCommitPleMmapReader,
        configure_aimdo_cold_bypass,
    )
    _HAS_AIMDO_IO = True
except ImportError:
    MIB = 1024 * 1024
    RamCacheReleaseBridge = None
    ZeroCommitPleMmapReader = None
    configure_aimdo_cold_bypass = None
    _HAS_AIMDO_IO = False
try:
    from comfy.hybrid_prefix_cache import HybridPrefixCache
    _HAS_PREFIX_CACHE = True
except ImportError:
    HybridPrefixCache = None
    _HAS_PREFIX_CACHE = False
from comfy.llm_streaming_controls import (
    BF16_FP16_SAFE_MAX,
    CENTER_SEED_FALLBACK_FULL_VOCAB,
    DEFAULT_CUDA_GRAPH_BLOCK_SIZE,
    DEFAULT_TOKENIZER_PATHS,
    FP16_FINITE_MAX,
    NVFP4_MIN_TOKENS_M,
    VERIFY_GREEDY_EXACT,
    VERIFY_ZERO_MAT_STOCHASTIC,
    GranularCudaGraphScheduler,
    LlmBridgeControls,
    LlmStreamingSession,
    SamplerParams,
    SamplingConfig,
    clamp_kv_finite_fp16,
    install_vbars_prefix_cache_hook,
    load_llm_tokenizer,
    quantize_kv_int8_group64,
    register_prefix_cache_vbars_hook,
    resolve_lm_head_dispatch,
    resolve_moe_dispatch,
    resolve_sampler_flags,
    sample_token_ingraph,
    unregister_prefix_cache_vbars_hook,
)
try:
    from comfy.vmm_slab_patcher import (
        ShadowArcExpertSlabCache,
        VmmModelPatcherDynamic,
        vbars_free,
    )
    _HAS_VMM_SLAB = True
except ImportError:
    ShadowArcExpertSlabCache = None
    VmmModelPatcherDynamic = None
    vbars_free = None
    _HAS_VMM_SLAB = False

_HAS_OPTIONAL_ADDONS = _HAS_AIMDO_IO and _HAS_PREFIX_CACHE and _HAS_VMM_SLAB


def test_streaming_real_comfy_interrupt_and_sampling():
    vocab = 128

    def _step_logits(step_idx: int) -> torch.Tensor:
        lg = torch.full((vocab,), -4.0, dtype=torch.float32)
        lg[(step_idx * 7 + 5) % vocab] = 9.0
        return lg

    # Approximate head is disabled by default unless explicitly opted in
    with pytest.raises(ValueError, match="disabled by default"):
        resolve_lm_head_dispatch(SamplingConfig(temperature=0.0, lm_head_mode="approx_top_p32"))
    opt_in = resolve_lm_head_dispatch(
        SamplingConfig(
            temperature=0.0,
            lm_head_mode="approx_top_p32",
            allow_experimental_approx_head=True,
        )
    )
    assert opt_in["experimental_override"] is True

    # T=0 greedy streaming defaults to 8-bit fp8_exact
    emitted: list[tuple[int, str, dict]] = []
    sess = LlmStreamingSession(max_kv_slots=64, allow_fallback_tokenizer=True)
    res_t0 = sess.stream_generate(
        _step_logits,
        max_new_tokens=6,
        sampling=SamplingConfig(temperature=0.0),
        on_token=lambda tid, txt, m: emitted.append((tid, txt, m)),
        device=torch.device("cpu"),
    )
    assert res_t0["completed"] is True
    assert res_t0["interrupted"] is False
    assert res_t0["tokens_emitted"] == 6
    assert res_t0["active_kv_slots"] == 0
    assert res_t0["lm_head_dispatch"] == "fp8_exact"
    assert len(emitted) == 6
    assert emitted[0][2]["sampling_mode"] == "greedy_t0"

    # T>0 stochastic streaming defaults to 8-bit int8_exact
    res_t1 = sess.stream_generate(
        _step_logits,
        max_new_tokens=4,
        sampling=SamplingConfig(temperature=0.7, top_k=16, top_p=0.9, seed=123),
        device=torch.device("cpu"),
    )
    assert res_t1["completed"] is True
    assert res_t1["tokens_emitted"] == 4
    assert res_t1["lm_head_dispatch"] == "int8_exact"

    # Trigger real comfy.model_management.interrupt_current_processing(True) mid-stream
    model_management.interrupt_current_processing(False)

    def _interrupt_after_3(tok_id: int, text: str, metrics: dict) -> None:
        if metrics["step_idx"] == 2:
            model_management.interrupt_current_processing(True)

    # Default raise_on_interrupt=True unwinds, stores last_partial_result, AND re-raises
    with pytest.raises(model_management.InterruptProcessingException):
        sess.stream_generate(
            _step_logits,
            max_new_tokens=16,
            sampling=SamplingConfig(temperature=0.0),
            on_token=_interrupt_after_3,
            device=torch.device("cpu"),
        )
    res_int = sess.last_partial_result
    assert res_int is not None
    assert res_int["interrupted"] is True
    assert res_int["exception_type"] == "InterruptProcessingException"
    assert res_int["tokens_emitted"] == 3
    assert res_int["active_kv_slots"] == 0
    assert res_int["unwind_ms"] < 10.0
    assert isinstance(sess.last_interrupt_exception, model_management.InterruptProcessingException)

    # Explicit raise_on_interrupt=False returns partial dict after unwind
    model_management.interrupt_current_processing(True)
    res_opt = sess.stream_generate(
        _step_logits,
        max_new_tokens=8,
        raise_on_interrupt=False,
        device=torch.device("cpu"),
    )
    assert res_opt["interrupted"] is True
    assert sess.active_kv_slots == 0
    assert sess.last_unwind_ms < 10.0
    model_management.interrupt_current_processing(False)


@pytest.mark.skipif(not _HAS_VMM_SLAB, reason="Requires optional vmm_slab_patcher add-on")
def test_mid_step_interrupt_inside_step_logits_and_on_token():
    dev = torch.device("cpu")
    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=8 * MIB,
        chunk_bytes=4 * MIB,
        ephemeral_scratch=True,
    )
    try:
        patcher.partially_load(dev, 8 * MIB)
        assert patcher.loaded_size() == 8 * MIB
        sess = LlmStreamingSession(
            max_kv_slots=64, vmm_patcher=patcher, allow_fallback_tokenizer=True
        )

        # Case 1: Interrupt raised inside step_logits_fn (after 2 tokens emitted)
        model_management.interrupt_current_processing(False)

        def _mid_step_interrupt_logits(step_idx: int) -> torch.Tensor:
            if step_idx == 2:
                model_management.interrupt_current_processing(True)
                model_management.throw_exception_if_processing_interrupted()
            lg = torch.full((32,), -2.0, dtype=torch.float32)
            lg[step_idx % 32] = 6.0
            return lg

        with pytest.raises(model_management.InterruptProcessingException):
            sess.stream_generate(
                _mid_step_interrupt_logits,
                max_new_tokens=10,
                sampling=SamplingConfig(temperature=0.0),
                release_vmm_on_interrupt=True,
                device=dev,
            )
        res = sess.last_partial_result
        assert res is not None
        assert res["interrupted"] is True
        assert res["completed"] is False
        assert res["tokens_emitted"] == 2
        assert res["active_kv_slots"] == 0
        assert res["unwind_ms"] < 10.0
        assert patcher.loaded_size() == 0
        model_management.interrupt_current_processing(False)

        # Case 2: Interrupt raised inside on_token callback
        patcher.partially_load(dev, 8 * MIB)
        assert patcher.loaded_size() == 8 * MIB

        def _ok_logits(step_idx: int) -> torch.Tensor:
            lg = torch.full((32,), -2.0, dtype=torch.float32)
            lg[(step_idx + 1) % 32] = 6.0
            return lg

        def _interrupt_inside_cb(tok_id: int, text: str, metrics: dict) -> None:
            if metrics["step_idx"] == 1:
                raise model_management.InterruptProcessingException()

        with pytest.raises(model_management.InterruptProcessingException):
            sess.stream_generate(
                _ok_logits,
                max_new_tokens=10,
                sampling=SamplingConfig(temperature=0.0),
                on_token=_interrupt_inside_cb,
                release_vmm_on_interrupt=True,
                device=dev,
            )
        res2 = sess.last_partial_result
        assert res2 is not None
        assert res2["interrupted"] is True
        assert res2["tokens_emitted"] == 1
        assert res2["active_kv_slots"] == 0
        assert patcher.loaded_size() == 0
    finally:
        model_management.interrupt_current_processing(False)
        patcher.vmm_pool.destroy()


def test_streaming_validates_lm_head_mode_and_temperature():
    for bad_mode in ("typo_mode", "fp16", ""):
        with pytest.raises(ValueError, match="Unsupported lm_head_mode"):
            SamplingConfig(temperature=0.0, lm_head_mode=bad_mode)

    for bad_temp in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            SamplingConfig(temperature=bad_temp)

    for bad_tp in (0.0, -0.5, 1.5, float("nan")):
        with pytest.raises(ValueError, match="top_p"):
            SamplingConfig(top_p=bad_tp)

    with pytest.raises(ValueError, match="top_k"):
        SamplingConfig(top_k=-1)

    cfg = SamplingConfig(temperature=0.0, lm_head_mode="auto")
    cfg.lm_head_mode = "bogus_mutated_mode"
    with pytest.raises(ValueError, match="Unsupported lm_head_mode"):
        resolve_lm_head_dispatch(cfg)


def test_sampler_params_routing_six_modes():
    # 1) Greedy T=0, standard params -> no fallback, greedy-parity eligible
    f1 = resolve_sampler_flags(SamplerParams(temperature=0.0, top_k=0))
    assert f1["center_seed_fallback"] is None
    assert f1["use_zero_mat_verify"] is False
    assert f1["verify_mode"] == VERIFY_GREEDY_EXACT
    assert f1["greedy_parity_gate_eligible"] is True

    # 2) Stochastic T>0, top_k <= 64 -> zero-mat verify, no full-vocab fallback
    f2 = resolve_sampler_flags(SamplerParams(temperature=0.7, top_k=64, top_p=0.9))
    assert f2["center_seed_fallback"] is None
    assert f2["use_zero_mat_verify"] is True
    assert f2["verify_mode"] == VERIFY_ZERO_MAT_STOCHASTIC
    assert f2["distribution_exact_not_sample_identical"] is True
    assert f2["q_le_0_guard"] is True
    assert f2["greedy_parity_gate_eligible"] is False

    # 3) logit_bias -> full_vocab_bf16 fallback
    f3 = resolve_sampler_flags(SamplerParams(temperature=0.0, logit_bias={42: 2.0}))
    assert f3["center_seed_fallback"] == CENTER_SEED_FALLBACK_FULL_VOCAB
    assert "logit_bias" in f3["fallback_reasons"]

    # 4) repetition_penalty != 1.0 -> full_vocab_bf16 fallback
    f4 = resolve_sampler_flags(SamplerParams(temperature=0.5, repetition_penalty=1.15))
    assert f4["center_seed_fallback"] == CENTER_SEED_FALLBACK_FULL_VOCAB
    assert "repetition_penalty" in f4["fallback_reasons"]
    assert f4["use_zero_mat_verify"] is True

    # 5) return_logprobs=True -> full_vocab_bf16 fallback
    f5 = resolve_sampler_flags(SamplerParams(temperature=0.0, return_logprobs=True))
    assert f5["center_seed_fallback"] == CENTER_SEED_FALLBACK_FULL_VOCAB
    assert "return_logprobs" in f5["fallback_reasons"]

    # 6) top_k > 64 -> full_vocab_bf16 fallback
    f6 = resolve_sampler_flags(SamplerParams(temperature=0.8, top_k=100))
    assert f6["center_seed_fallback"] == CENTER_SEED_FALLBACK_FULL_VOCAB
    assert "top_k_gt_64" in f6["fallback_reasons"]
    assert f6["use_zero_mat_verify"] is True

    with pytest.raises(ValueError, match="repetition_penalty"):
        SamplerParams(repetition_penalty=0.0)


def test_kv_clamp_bf16_65280_frozen_controls_and_moe_dispatch():
    # No personal paths in DEFAULT_TOKENIZER_PATHS
    assert DEFAULT_TOKENIZER_PATHS == ()

    ctrl = LlmBridgeControls()
    assert ctrl.lm_head_mode == "auto"
    assert ctrl.resolve_lm_head(temperature=0.0)["precision_bits"] == 8
    assert ctrl.resolve_lm_head(temperature=0.7)["precision_bits"] == 8
    assert ctrl.kv_clamp_finite_fp16 is True
    assert ctrl.kv_clamp_max == FP16_FINITE_MAX == 65504.0
    assert ctrl.moe_decode_precision == "w4a16"
    assert ctrl.enable_prefill_nvfp4 is True
    assert ctrl.nvfp4_min_m == NVFP4_MIN_TOKENS_M == 64
    assert ctrl.bf16_hc_mixers is True
    assert ctrl.cuda_graph_block_size == DEFAULT_CUDA_GRAPH_BLOCK_SIZE == 4

    # Frozen immutability & validation
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctrl.kv_clamp_max = 10.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="not bool"):
        LlmBridgeControls(kv_clamp_max=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bool"):
        LlmBridgeControls(nvfp4_min_m=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bf16_hc_mixers"):
        LlmBridgeControls(bf16_hc_mixers=False)

    # BF16 65504 -> 65280 so casting to float16 never overflows to inf; NaN -> 0.0
    bf16_vals = torch.tensor(
        [65504.0, -65504.0, float("inf"), float("-inf"), float("nan"), 1.5],
        dtype=torch.bfloat16,
    )
    clamped_bf16 = clamp_kv_finite_fp16(bf16_vals)
    assert clamped_bf16.dtype == torch.bfloat16
    assert torch.isfinite(clamped_bf16).all()
    assert float(clamped_bf16.abs().max().item()) <= BF16_FP16_SAFE_MAX == 65280.0
    assert torch.isfinite(clamped_bf16.to(torch.float16)).all()
    assert float(clamped_bf16[4].item()) == 0.0

    # NaN sanitized and tiny non-zero group floored against fp16 scale underflow
    kv = torch.zeros((2, 64), dtype=torch.float32)
    kv[0, 0] = float("nan")
    kv[0, 1] = 3.0
    kv[1, 0] = 1e-6
    q, sc = quantize_kv_int8_group64(kv)
    assert torch.isfinite(sc).all()
    assert float(sc[1, 0].item()) > 0.0
    assert q.dtype == torch.int8

    # Adversarial BF16 +-1e10 outliers -> 0 Inf/NaN
    g = torch.Generator().manual_seed(2026)
    adv_bf16 = torch.randn((4, 64), generator=g, dtype=torch.bfloat16)
    adv_bf16[0, :16] = 0.0
    adv_bf16[0, 17] = 1e10
    q_c_bf, sc_c_bf = ctrl.quantize_kv(adv_bf16)
    deq_c_bf = q_c_bf.float() * sc_c_bf.float().unsqueeze(-1)
    assert int(torch.isinf(sc_c_bf).sum().item()) == 0
    assert int(torch.isnan(deq_c_bf).sum().item()) == 0

    # W4A16 / W4A8 / W6A8 decode dispatch + prefill-only NVFP4 M>=64 guard
    for prec in ("w4a16", "w4a8", "w6a8"):
        c_prec = LlmBridgeControls(moe_decode_precision=prec)
        d_prefill = c_prec.resolve_moe(64, kitchen_available=True)
        assert d_prefill["use_nvfp4"] is True
        assert d_prefill["backend"] == "comfy_kitchen_prefill_nvfp4"
        assert d_prefill["bf16_hc_mixers"] is True

        for small_m in (1, 16, 32, 63):
            d_dec = c_prec.resolve_moe(small_m, kitchen_available=True)
            assert d_dec["use_nvfp4"] is False
            assert d_dec["backend"] == f"moe_{prec}_decode"
            assert d_dec["decode_precision"] == prec
            assert d_dec["reason"] == "m_below_nvfp4_guard_64"

        d_no_k = c_prec.resolve_moe(128, kitchen_available=False)
        assert d_no_k["use_nvfp4"] is False
        assert d_no_k["backend"] == f"moe_{prec}_decode"
        assert d_no_k["reason"] == "comfy_kitchen_unavailable"

    d_dis = resolve_moe_dispatch(128, enable_prefill_nvfp4=False, kitchen_available=True)
    assert d_dis["use_nvfp4"] is False
    assert d_dis["reason"] == "prefill_nvfp4_disabled"

    with pytest.raises(ValueError, match="bf16_hc_mixers"):
        resolve_moe_dispatch(128, kitchen_available=True, bf16_hc_mixers=False)


def test_granular_cuda_graph_scheduler_four_block_capture_and_replay():
    ctrl = LlmBridgeControls(cuda_graph_block_size=4)
    sched = ctrl.create_graph_scheduler(num_layers=18)
    assert isinstance(sched, GranularCudaGraphScheduler)
    assert len(sched.segments) == 5  # 4 + 4 + 4 + 4 + 2
    assert [(s.start_layer, s.end_layer) for s in sched.segments] == [
        (0, 4),
        (4, 8),
        (8, 12),
        (12, 16),
        (16, 18),
    ]

    executed: list[int] = []

    def _capture_stub(seg, fn):
        val = fn(seg)
        return lambda _v=val: _v + 1

    out1, mode1 = sched.run_segment(
        0, lambda s: (executed.append(s.segment_idx) or s.num_layers), capture_fn=_capture_stub
    )
    assert mode1 == "capture"
    assert out1 == 5
    assert sched.is_captured(0) is True

    out2, mode2 = sched.run_segment(
        0, lambda s: (executed.append(s.segment_idx) or s.num_layers), capture_fn=_capture_stub
    )
    assert mode2 == "replay"
    assert out2 == 5
    assert len(executed) == 1  # replayed without re-running fn

    # Dynamic step bypasses capture cleanly
    out3, mode3 = sched.run_segment(1, lambda s: s.num_layers, can_capture=False)
    assert mode3 == "eager"
    assert out3 == 4

    assert sched.invalidate(0) == 1
    assert sched.is_captured(0) is False
    st = sched.stats()
    assert st["capture_count"] == 1
    assert st["replay_count"] == 1
    assert st["eager_fallback_count"] == 1


@pytest.mark.skipif(not _HAS_OPTIONAL_ADDONS, reason="Requires optional aimdo_io_bridge, hybrid_prefix_cache, and vmm_slab_patcher add-ons")
def test_full_u1_u2_u3_u4_stack_integration_and_vbars_free_prefix_hook():
    """End-to-end integration of U1 (aimdo IO) + U2 (prefix cache) + U3 (VMM/Shadow-ARC) + U4 (controls/streaming)."""
    dev = torch.device("cpu")

    # Verify base commit comfy.ops mixed_precision_ops exists alongside our stack
    assert callable(getattr(comfy.ops, "mixed_precision_ops", None))

    # U1: configure cold bypass + RAM cache release bridge + ZeroCommitPleMmapReader
    env: dict[str, str] = {}
    cfg_env = configure_aimdo_cold_bypass(2048, force_cold=False, env=env)
    assert cfg_env["AIMDO_DONTNEED_AVAIL_MIB"] == "2048"

    ram_bridge = RamCacheReleaseBridge(headroom_bytes=4 * MIB, avail_ram_fn=lambda: 0)
    ram_bridge.register_with_comfy(headroom=4 * MIB)

    # U2: HybridPrefixCache + verify U4 non-invasive vbars_free() hook releases it on VRAM pressure
    install_vbars_prefix_cache_hook()
    prefix_cache = HybridPrefixCache(max_entries=4, max_bytes=8 * MIB, namespace="qwen35:default")
    prefix_ids = [10, 20, 30, 40]
    prefix_cache.snapshot(
        prefix_ids,
        gdn_states=torch.ones((2, 2, 4, 4)),
        gdn_conv_live=torch.ones((2, 4, 2)),
        ple_conv_live=torch.ones((2, 4, 2)),
        ple_hist=(10, 20),
        qsa_k_prefix=torch.ones((1, 1, 4, 4)),
        qsa_v_prefix=torch.ones((1, 1, 4, 4)),
    )
    assert prefix_cache.total_bytes > 0

    # U3: VmmModelPatcherDynamic + ShadowArcExpertSlabCache (2-hit fixed-VA)
    patcher = VmmModelPatcherDynamic(
        model=nn.Identity(),
        load_device=dev,
        offload_device=dev,
        size=8 * MIB,
        chunk_bytes=2 * MIB,
        preserve_bytes=4 * MIB,
        ephemeral_scratch=True,
    )
    try:
        patcher.partially_load(dev, 8 * MIB)
        expert_cache = ShadowArcExpertSlabCache(
            num_slots=4, slot_bytes=2 * MIB, vmm_pool=patcher.vmm_pool
        )
        # 1st hit bypasses; 2nd hit admits into fixed VA
        assert expert_cache.access(("L0", 7)).bypassed is True
        admit = expert_cache.access(("L0", 7))
        assert admit.admitted is True and admit.slot is not None
        assert admit.slot.va_addr == patcher.vmm_pool.va_base + admit.slot.slot_idx * (2 * MIB)

        # U1 PLE mmap read
        with tempfile.TemporaryDirectory(prefix="comfy_stack_ple_") as td:
            ple_path = Path(td) / "ple.bin"
            payload = bytes((i * 13) & 0xFF for i in range(8192))
            with open(ple_path, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            with ZeroCommitPleMmapReader(ple_path) as ple_reader:
                assert ple_reader.read_slice(0, 64) == payload[:64]

        # U4: LlmBridgeControls + LlmStreamingSession
        controls = LlmBridgeControls(moe_decode_precision="w4a8")
        assert controls.resolve_moe(1, kitchen_available=True)["backend"] == "moe_w4a8_decode"
        assert controls.resolve_moe(64, kitchen_available=True)["use_nvfp4"] is True

        sess = LlmStreamingSession(
            max_kv_slots=32, vmm_patcher=patcher, allow_fallback_tokenizer=True
        )
        out = sess.stream_generate(
            lambda step: torch.arange(32, dtype=torch.float32) + float(step),
            max_new_tokens=3,
            sampler_params=SamplerParams(temperature=0.0),
            device=dev,
        )
        assert out["completed"] is True
        assert out["tokens_emitted"] == 3
        assert out["lm_head_dispatch"] == "fp8_exact"

        # Cooperative pressure: vbars_free() evicts unpinned VBAR pages AND invokes prefix cache release hook
        freed = vbars_free(16 * MIB, device=dev)
        assert freed > 0
        assert len(prefix_cache) == 0

        # ComfyUI host RAM release works cleanly
        ram_bridge.allocate_slab("host_ple", 4 * MIB)
        assert memory_management.extra_ram_release(4 * MIB) == 4 * MIB
    finally:
        patcher.vmm_pool.destroy()
        ram_bridge.close()
        assert lsc.DEFAULT_TOKENIZER_PATHS == ()


def test_u4_interrupt_unload_error_never_masks_interrupt():
    class _BrokenPatcher:
        offload_device = torch.device("cpu")

        def loaded_size(self) -> int:
            return 4096

        def partially_unload(self, _dev, _sz):
            raise RuntimeError("unload exploded")

    sess = LlmStreamingSession(
        vmm_patcher=_BrokenPatcher(), allow_fallback_tokenizer=True
    )
    model_management.interrupt_current_processing(True)
    try:
        with pytest.raises(model_management.InterruptProcessingException):
            sess.stream_generate(
                lambda _s: torch.zeros((16,)),
                max_new_tokens=4,
                release_vmm_on_interrupt=True,
            )
        assert sess.interrupted is True
        assert sess.active_kv_slots == 0
        assert sess.last_partial_result is not None
        assert sess.last_partial_result["interrupted"] is True
    finally:
        model_management.interrupt_current_processing(False)


def test_u4_64bit_seed_generator_rng_repetition_penalty_and_logit_bias():
    # 64-bit ComfyUI seed (>= 2**63) must not raise int64 overflow
    sess = LlmStreamingSession(allow_fallback_tokenizer=True)
    res = sess.stream_generate(
        lambda _s: torch.zeros((32,), dtype=torch.float32),
        max_new_tokens=5,
        sampling=SamplingConfig(temperature=0.8, seed=(1 << 64) - 1),
    )
    assert res["completed"] is True
    assert res["tokens_emitted"] == 5

    # Independent per-batch-row Gumbel draws via torch.Generator
    logits_batch = torch.zeros((8, 64), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(12345)
    toks, mode = sample_token_ingraph(logits_batch, SamplingConfig(temperature=1.0), generator=gen)
    assert mode == "stochastic_t_gt_0"
    assert len(set(toks.tolist())) > 1  # batch rows get independent noise

    # repetition_penalty suppresses previously generated tokens
    base_logits = torch.tensor([10.0, 9.0, 0.0, 0.0], dtype=torch.float32)
    tok_no_rp, _ = sample_token_ingraph(
        base_logits, SamplingConfig(temperature=0.0, repetition_penalty=1.0), past_tokens=[0]
    )
    tok_with_rp, _ = sample_token_ingraph(
        base_logits, SamplingConfig(temperature=0.0, repetition_penalty=2.0), past_tokens=[0]
    )
    assert int(tok_no_rp.item()) == 0
    assert int(tok_with_rp.item()) == 1

    # logit_bias boosts targeted token
    tok_bias, _ = sample_token_ingraph(
        base_logits, SamplingConfig(temperature=0.0, logit_bias={3: 50.0})
    )
    assert int(tok_bias.item()) == 3

    # Passing BOTH sampling and sampler_params is rejected cleanly
    with pytest.raises(ValueError, match="not both"):
        sess.stream_generate(
            lambda _s: base_logits,
            max_new_tokens=1,
            sampling=SamplingConfig(temperature=0.0),
            sampler_params=SamplerParams(temperature=0.5),
        )


def test_u4_incremental_utf8_decoding_and_explicit_tokenizer_contract(monkeypatch):
    # Explicit tokenizer required by default (no silent ASCII gibberish fallback)
    monkeypatch.delenv("COMFY_LLM_TOKENIZER_PATH", raising=False)
    with pytest.raises(ValueError, match="explicit tokenizer"):
        load_llm_tokenizer()
    with pytest.raises(ValueError, match="explicit tokenizer"):
        LlmStreamingSession()
    with pytest.raises(FileNotFoundError):
        load_llm_tokenizer("/nonexistent/path/to/tokenizer.json")

    # Incremental UTF-8 safe decoding holds back trailing U+FFFD until sequence completes
    class _SplitUtf8Tokenizer:
        backend = "utf8_test"
        _table = {
            1: b"Hi ",
            2: "😀".encode("utf-8")[:2],
            3: "😀".encode("utf-8")[2:],
            4: b" ok",
        }

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            raw = b"".join(self._table[i] for i in ids)
            return raw.decode("utf-8", errors="replace")

    emitted_chunks: list[str] = []
    seq = [1, 2, 3, 4]

    def _seq_logits(step_idx: int) -> torch.Tensor:
        lg = torch.full((8,), -5.0, dtype=torch.float32)
        lg[seq[step_idx]] = 10.0
        return lg

    sess = LlmStreamingSession(tokenizer=_SplitUtf8Tokenizer())
    res = sess.stream_generate(
        _seq_logits,
        max_new_tokens=4,
        sampling=SamplingConfig(temperature=0.0),
        on_token=lambda _tid, txt, _m: emitted_chunks.append(txt),
    )
    assert res["completed"] is True
    # Step 1 ("Hi "), step 2 held back (""), step 3 completes emoji ("😀"), step 4 (" ok")
    assert emitted_chunks == ["Hi ", "", "😀", " ok"]
    assert "".join(emitted_chunks) == "Hi 😀 ok"
    assert "\ufffd" not in "".join(emitted_chunks)


def test_u4_graph_scheduler_eager_without_capture_fn_and_replay_handle_parity(monkeypatch):
    # Even if CUDA is reported available, capture_fn=None MUST run eagerly (never stale closure)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    sched = GranularCudaGraphScheduler(num_layers=8, block_size=4)
    vals = []
    for step in range(3):
        out, mode = sched.run_segment(0, lambda _s, v=step: v * 10)
        assert mode == "eager"
        vals.append(out)
    assert vals == [0, 10, 20]
    assert sched.is_captured(0) is False

    # .replay()-style handle executes once on capture and once on replay (same as callable)
    replay_calls = [0]

    class _ReplayHandle:
        def replay(self):
            replay_calls[0] += 1
            return f"replayed_{replay_calls[0]}"

    out_cap, m_cap = sched.run_segment(
        0, lambda _s: None, capture_fn=lambda _seg, _fn: _ReplayHandle()
    )
    assert m_cap == "capture"
    assert out_cap == "replayed_1"
    assert replay_calls[0] == 1

    out_rep, m_rep = sched.run_segment(
        0, lambda _s: None, capture_fn=lambda _seg, _fn: _ReplayHandle()
    )
    assert m_rep == "replay"
    assert out_rep == "replayed_2"
    assert replay_calls[0] == 2


@pytest.mark.skipif(not _HAS_VMM_SLAB, reason="Requires optional vmm_slab_patcher add-on")
def test_u4_no_import_time_hook_and_explicit_idempotent_registration():
    import comfy.vmm_slab_patcher as vmm_mod

    unregister_prefix_cache_vbars_hook()
    before_hooks = len(vmm_mod._VBAR_PRESSURE_RELEASE_HOOKS)
    # Re-registering explicitly is idempotent
    register_prefix_cache_vbars_hook()
    register_prefix_cache_vbars_hook()
    assert len(vmm_mod._VBAR_PRESSURE_RELEASE_HOOKS) == before_hooks + 1
    unregister_prefix_cache_vbars_hook()
    assert len(vmm_mod._VBAR_PRESSURE_RELEASE_HOOKS) == before_hooks


@pytest.mark.skipif(not (_HAS_VMM_SLAB and _HAS_PREFIX_CACHE), reason="Requires optional vmm_slab_patcher and hybrid_prefix_cache add-ons")
def test_u4_r2_cpu_generator_device_draw_session_vbars_wiring_and_bounded_decode(monkeypatch):
    import comfy.vmm_slab_patcher as vmm_mod
    from comfy.hybrid_prefix_cache import HybridPrefixCache

    # [P1-4] CPU generator draws on gen.device first, then transfers to scaled.device
    cpu_gen = torch.Generator(device="cpu").manual_seed(12345)
    recorded_rand_devices: list[torch.device] = []
    orig_rand = torch.rand

    def _spy_rand(*args, **kwargs):
        if kwargs.get("generator") is cpu_gen:
            recorded_rand_devices.append(torch.device(kwargs["device"]))
        return orig_rand(*args, **kwargs)

    monkeypatch.setattr(torch, "rand", _spy_rand)
    logits = torch.tensor([0.1, 0.5, 2.0, -0.3], dtype=torch.float32)
    tok, mode = sample_token_ingraph(
        logits,
        SamplingConfig(temperature=0.8, top_k=3, top_p=0.95),
        generator=cpu_gen,
    )
    assert mode == "stochastic_t_gt_0"
    assert 0 <= int(tok.item()) < 4
    assert recorded_rand_devices == [torch.device("cpu")]
    monkeypatch.undo()

    # [P1-5] LlmStreamingSession(prefix_cache=...) automatically wires register_prefix_cache_vbars_hook()
    unregister_prefix_cache_vbars_hook()
    before = len(vmm_mod._VBAR_PRESSURE_RELEASE_HOOKS)
    cache = HybridPrefixCache(max_entries=4, max_bytes=4 * MIB, namespace="u4_auto_wire")
    sess = LlmStreamingSession(allow_fallback_tokenizer=True, prefix_cache=cache)
    try:
        assert len(vmm_mod._VBAR_PRESSURE_RELEASE_HOOKS) == before + 1
        # Verify hook signature works end-to-end through vmm_slab_patcher.vbars_free
        snap_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        cache.snapshot(
            [1, 2, 3, 4],
            gdn_states=torch.ones((1, 1, 4, 4), device=snap_dev),
            gdn_conv_live=torch.ones((1, 4, 2), device=snap_dev),
            ple_conv_live=torch.ones((1, 4, 2), device=snap_dev),
            ple_hist=(1, 2),
            qsa_k_prefix=torch.ones((1, 1, 4, 4), device=snap_dev),
            qsa_v_prefix=torch.ones((1, 1, 4, 4), device=snap_dev),
        )
        assert len(cache) == 1
        freed = vmm_mod.vbars_free(1)
        assert freed > 0
        assert len(cache) == 0
    finally:
        unregister_prefix_cache_vbars_hook()
    assert sess.prefix_cache is cache

    # [P2] Sliding decode window stays bounded (<= 16 tokens) over long generations
    max_window_seen = [0]

    class _CountingTokenizer:
        backend = "counting"

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            max_window_seen[0] = max(max_window_seen[0], len(ids))
            return "".join(chr(65 + (i % 26)) for i in ids)

    emitted: list[str] = []
    sess2 = LlmStreamingSession(tokenizer=_CountingTokenizer())
    res = sess2.stream_generate(
        lambda step: torch.nn.functional.one_hot(torch.tensor(step % 26), num_classes=26).float() * 10.0,
        max_new_tokens=40,
        sampling=SamplingConfig(temperature=0.0),
        on_token=lambda _tid, txt, _m: emitted.append(txt),
    )
    assert res["completed"] is True
    assert max_window_seen[0] <= 16
    assert "".join(emitted) == "".join(chr(65 + (i % 26)) for i in range(40))


@pytest.mark.skipif(not (_HAS_VMM_SLAB and _HAS_PREFIX_CACHE), reason="Requires optional vmm_slab_patcher and hybrid_prefix_cache add-ons")
def test_vbars_free_prefix_eviction_is_device_scoped(monkeypatch):
    import comfy.vmm_slab_patcher as vmm_mod
    from comfy.hybrid_prefix_cache import HybridPrefixCache

    class _FakeCudaTensor:
        def __init__(self, dev_idx: int, nbytes: int) -> None:
            self.device = torch.device(f"cuda:{dev_idx}")
            self._nbytes = nbytes

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def detach(self):
            return self

        def clone(self):
            return _FakeCudaTensor(self.device.index, self._nbytes)

        def record_stream(self, _stream) -> None:
            pass

    class _NoopEvent:
        def record(self, _stream) -> None:
            pass

    class _NoopDeviceCtx:
        def __init__(self, _dev):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _NoopEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=0: object())
    monkeypatch.setattr(torch.cuda, "device", _NoopDeviceCtx)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    cache = HybridPrefixCache(max_entries=8, max_bytes=8 * 1024 * 1024, namespace="u4_dev_scope")
    cache.snapshot(
        [1, 2],
        gdn_states=_FakeCudaTensor(0, 1024),
        gdn_conv_live=_FakeCudaTensor(0, 256),
        ple_conv_live=_FakeCudaTensor(0, 256),
        ple_hist=(1, 2),
        qsa_k_prefix=_FakeCudaTensor(0, 512),
        qsa_v_prefix=_FakeCudaTensor(0, 512),
    )
    cache.snapshot(
        [3, 4],
        gdn_states=_FakeCudaTensor(1, 2048),
        gdn_conv_live=_FakeCudaTensor(1, 256),
        ple_conv_live=_FakeCudaTensor(1, 256),
        ple_hist=(3, 4),
        qsa_k_prefix=_FakeCudaTensor(1, 512),
        qsa_v_prefix=_FakeCudaTensor(1, 512),
    )

    register_prefix_cache_vbars_hook()
    try:
        freed = vmm_mod.vbars_free(1024, device=torch.device("cuda:1"))
        assert freed == 2048 + 256 + 256 + 512 + 512
        assert cache.contains([3, 4]) is False
        assert cache.contains([1, 2]) is True
    finally:
        unregister_prefix_cache_vbars_hook()


def test_top_k_1_and_top_p_half_tie_masking():
    # top_k=1 with tied max logits [1.0, 1.0, -5.0] must admit ONLY the single topk index
    logits_k = torch.tensor([1.0, 1.0, -5.0], dtype=torch.float32)
    _, expected_k_idx = torch.topk(logits_k, 1, dim=-1)
    expected_k = int(expected_k_idx[0].item())
    cfg_k = SamplingConfig(temperature=1.0, top_k=1, top_p=1.0)
    for seed in range(50):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        tok, mode = sample_token_ingraph(logits_k, cfg_k, generator=gen)
        assert mode == "stochastic_t_gt_0"
        assert int(tok.item()) == expected_k

    # top_p=0.5 with two equal logits [0.0, 0.0] (probs 0.5, 0.5): index 0 already supplies 0.5,
    # so index 1 has cumulative mass strictly before it == 0.5 >= top_p and must be masked out.
    logits_p = torch.tensor([0.0, 0.0], dtype=torch.float32)
    _, sorted_idx = torch.sort(logits_p, descending=True, dim=-1)
    expected_p = int(sorted_idx[0].item())
    cfg_p = SamplingConfig(temperature=1.0, top_k=0, top_p=0.5)
    for seed in range(50):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        tok, mode = sample_token_ingraph(logits_p, cfg_p, generator=gen)
        assert mode == "stochastic_t_gt_0"
        assert int(tok.item()) == expected_p


def test_streaming_final_utf8_flush_and_atomic_on_token_interrupt():
    # 1) Trailing U+FFFD at end-of-generation is flushed on completion instead of dropped
    class _TrailingReplacementTokenizer:
        backend = "trailing_fffd"

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            mapping = {0: "hi", 1: "\ufffd"}
            return "".join(mapping.get(i, "") for i in ids)

    sess = LlmStreamingSession(tokenizer=_TrailingReplacementTokenizer())
    res = sess.stream_generate(
        lambda step: torch.nn.functional.one_hot(torch.tensor(step), num_classes=4).float() * 10.0,
        max_new_tokens=2,
        sampling=SamplingConfig(temperature=0.0),
    )
    assert res["completed"] is True
    assert res["text_emitted"] == "hi\ufffd"
    assert res["tokens_emitted"] == 2

    # 1b) 1-token "\uFFFD" generation delivers "\uFFFD" to on_token exactly once
    #     and matches text_emitted identically.
    class _SingleReplacementTokenizer:
        backend = "single-fffd"

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "\ufffd" * len(ids)

    cb_chunks: list[str] = []
    sess_1tok = LlmStreamingSession(tokenizer=_SingleReplacementTokenizer())
    res_1tok = sess_1tok.stream_generate(
        lambda _step: torch.tensor([10.0, 0.0, 0.0, 0.0]),
        max_new_tokens=1,
        sampling=SamplingConfig(temperature=0.0),
        on_token=lambda _tok, txt, _m: cb_chunks.append(txt),
    )
    assert res_1tok["completed"] is True
    assert res_1tok["tokens_emitted"] == 1
    assert cb_chunks == ["\ufffd"]
    assert "".join(cb_chunks) == res_1tok["text_emitted"] == "\ufffd"

    # 2) If on_token raises InterruptProcessingException on step 1, text_emitted,
    # tokens_emitted, and generated_tokens all describe the exact same committed prefix (step 0 only).
    class _WordTokenizer:
        backend = "word"

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            words = {0: "alpha", 1: "beta", 2: "gamma"}
            return "".join(words[i] for i in ids)

    sess2 = LlmStreamingSession(tokenizer=_WordTokenizer())

    def _interrupt_on_second(tok_id: int, text: str, metrics: dict[str, object]) -> None:
        if metrics["step_idx"] == 1:
            raise comfy.model_management.InterruptProcessingException()

    partial = sess2.stream_generate(
        lambda step: torch.nn.functional.one_hot(torch.tensor(step), num_classes=4).float() * 10.0,
        max_new_tokens=3,
        sampling=SamplingConfig(temperature=0.0),
        on_token=_interrupt_on_second,
        raise_on_interrupt=False,
    )
    assert partial["interrupted"] is True
    assert partial["tokens_emitted"] == 1
    assert sess2.generated_tokens == [0]
    assert partial["text_emitted"] == "alpha"


def test_granular_cuda_graph_scheduler_capture_fn_none_always_eager():
    sched = GranularCudaGraphScheduler(num_layers=8, block_size=4, enabled=True)
    replay_hits = [0]
    eager_hits = [0]

    def _cap(_seg, _fn):
        def _replay():
            replay_hits[0] += 1
            return "from_graph"
        return _replay

    out1, mode1 = sched.run_segment(0, lambda _s: "unused", can_capture=True, capture_fn=_cap)
    assert (out1, mode1) == ("from_graph", "capture")
    out2, mode2 = sched.run_segment(0, lambda _s: "unused", can_capture=True, capture_fn=_cap)
    assert (out2, mode2) == ("from_graph", "replay")
    assert replay_hits[0] == 2

    # Even after segment 0 is captured, capture_fn=None MUST run fn eagerly and NOT replay the old graph
    def _eager_fn(_seg):
        eager_hits[0] += 1
        return "fresh_eager"

    out3, mode3 = sched.run_segment(0, _eager_fn, can_capture=True, capture_fn=None)
    assert (out3, mode3) == ("fresh_eager", "eager")
    assert eager_hits[0] == 1
    assert replay_hits[0] == 2
