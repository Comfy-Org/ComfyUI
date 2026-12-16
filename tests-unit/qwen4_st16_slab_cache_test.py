from __future__ import annotations

import pytest
import torch

import comfy.model_management
import comfy.model_patcher
import comfy.ops
from comfy.text_encoders.qwen4 import (
    Qwen4,
    Qwen4Config,
    Qwen4SparseMoe,
    St16ExpertSlabCache,
    allocate_st16_slab_capacities,
    attach_qwen4_execution_counters,
)


def _init_mixed_linear_weights(module: torch.nn.Module, *, seed: int = 99, std: float = 0.02) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, sub in module.named_modules():
            if hasattr(sub, "in_features") and hasattr(sub, "out_features") and not hasattr(sub, "num_experts"):
                w = torch.randn((sub.out_features, sub.in_features), dtype=torch.bfloat16, generator=g) * std
                sub.weight = torch.nn.Parameter(w, requires_grad=False)
        for name, p in module.named_parameters():
            if p is not None and p.is_floating_point() and not isinstance(p, comfy.ops.QuantizedTensor):
                if "norm" in name or "A_log" in name or "dt_bias" in name:
                    p.fill_(0.0)
                elif name.endswith("embed_tokens.weight") or "conv1d" in name:
                    p.copy_(torch.randn(p.shape, dtype=p.dtype, generator=g) * std)


def _make_dyn2tier_state_dict(
    num_experts: int,
    n_w4: int,
    hidden: int,
    moe_inter: int,
    *,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_st = num_experts - n_w4
    tier_mask = torch.zeros((num_experts,), dtype=torch.uint8)
    tier_mask[:n_w4] = 1
    w4_ids = torch.arange(n_w4, dtype=torch.int16)
    st_ids = torch.arange(n_w4, num_experts, dtype=torch.int16)

    def _rand_st16(n_e: int, n_out: int, k_in: int) -> torch.Tensor:
        t = torch.randint(-1_000_000, 1_000_000, (n_e, n_out // 16, k_in // 256, 328), dtype=torch.int32, generator=g)
        # Set valid small BF16 scales in metadata words 320..327 so outputs stay finite and well-scaled.
        scale_bf16 = torch.full((n_e, n_out // 16, k_in // 256, 16), 0.05, dtype=torch.bfloat16)
        t[..., 320:328] = scale_bf16.view(torch.int32)
        return t

    def _rand_w4(n_e: int, n_out: int, k_in: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = torch.randint(0, 256, (n_e, n_out, k_in // 2), dtype=torch.uint8, generator=g)
        bs = torch.full((n_e, n_out, k_in // 16), 0.25, dtype=torch.float8_e4m3fn)
        gs = torch.full((n_e,), 0.05, dtype=torch.float32)
        return q, bs, gs

    gu_q, gu_bs, gu_gs = _rand_w4(n_w4, 2 * moe_inter, hidden)
    dn_q, dn_bs, dn_gs = _rand_w4(n_w4, hidden, moe_inter)
    gu_st = _rand_st16(n_st, 2 * moe_inter, hidden)
    dn_st = _rand_st16(n_st, hidden, moe_inter)
    return {
        "gate_up_proj.tier_mask": tier_mask,
        "gate_up_proj.w4_expert_ids": w4_ids,
        "gate_up_proj.st16_expert_ids": st_ids,
        "gate_up_proj.w4_qdata": gu_q,
        "gate_up_proj.w4_block_scale": gu_bs,
        "gate_up_proj.w4_global_scale": gu_gs,
        "gate_up_proj.st16_tiles": gu_st,
        "down_proj.tier_mask": tier_mask.clone(),
        "down_proj.w4_expert_ids": w4_ids.clone(),
        "down_proj.st16_expert_ids": st_ids.clone(),
        "down_proj.w4_qdata": dn_q,
        "down_proj.w4_block_scale": dn_bs,
        "down_proj.w4_global_scale": dn_gs,
        "down_proj.st16_tiles": dn_st,
    }


def test_resolve_st16_slab_cache_mib_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "2600")
    assert comfy.ops.resolve_st16_slab_cache_mib() == 2600

    for off_val in ("0", "off", "false", "none"):
        monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", off_val)
        assert comfy.ops.resolve_st16_slab_cache_mib() == 0

    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "not_a_number")
    assert comfy.ops.resolve_st16_slab_cache_mib() == 0


def test_allocate_st16_slab_capacities_proportional() -> None:
    # 40 layers mirroring realistic cold expert counts (112..231) and ~1.0 MiB/expert.
    expert_bytes = 1_007_616
    specs = [(112 + (i * 3), expert_bytes) for i in range(40)]
    caps = allocate_st16_slab_capacities(specs, cache_mib=2600)
    assert len(caps) == 40
    total_bytes = sum(c * expert_bytes for c in caps)
    assert total_bytes <= 2600 * 1024 * 1024
    assert total_bytes >= 2598 * 1024 * 1024
    for (num_st, _), c in zip(specs, caps):
        assert 8 <= c <= num_st
    assert caps[-1] > caps[0]

    # Generous budget caches 100% of cold experts without exceeding num_st.
    full_caps = allocate_st16_slab_capacities(specs, cache_mib=16000)
    assert full_caps == [n for n, _ in specs]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_st16_host_only_residency_and_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "2600")
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = Qwen4Config(
        vocab_size=512,
        hidden_size=512,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        num_experts=256,
        num_experts_per_tok=8,
        num_hidden_layers=1,
    )
    moe = Qwen4SparseMoe(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    sd = _make_dyn2tier_state_dict(256, 32, 512, 256, seed=7)
    moe.experts.load_state_dict(sd, strict=False)

    gu = moe.experts.gate_up_proj
    dn = moe.experts.down_proj
    assert gu._dyn_st16_host_only is True
    assert dn._dyn_st16_host_only is True
    assert gu.dyn_bank.st16_tiles.device.type == "cpu"
    assert dn.dyn_bank.st16_tiles.device.type == "cpu"

    # Accounting must classify st16_tiles as host-only, NOT GPU-resident.
    st16_expected_bytes = gu.dyn_bank.st16_tiles.nbytes + dn.dyn_bank.st16_tiles.nbytes
    est = comfy.model_management.estimate_dynamic_vram_resident_bytes(moe)
    assert est["st16_tile_bytes"] == 0
    assert est["host_only_bytes"] >= st16_expected_bytes
    gpu_size = comfy.model_management.module_physical_bytes(moe, exclude_host_only=True)
    full_size = comfy.model_management.module_physical_bytes(moe, exclude_host_only=False)
    assert full_size - gpu_size == st16_expected_bytes

    # Moving to CUDA via .to() AND via ModelPatcher must keep st16_tiles on CPU while moving hot weights to CUDA.
    dev = torch.device("cuda:0")
    moe.to(dev)
    assert gu.weight.device == dev
    assert gu.dyn_bank.w4_qdata.device == dev
    assert gu.dyn_bank.w4_block_scale.device == dev
    assert gu.dyn_bank.st16_tiles.device.type == "cpu"
    assert dn.dyn_bank.st16_tiles.device.type == "cpu"

    patcher = comfy.model_patcher.ModelPatcher(moe, load_device=dev, offload_device=torch.device("cpu"))
    patcher._move_model_excluding_host_only(dev)
    assert gu.dyn_bank.w4_qdata.device == dev
    assert gu.dyn_bank.st16_tiles.device.type == "cpu"
    assert dn.dyn_bank.st16_tiles.device.type == "cpu"

    # State dict round-trip still includes st16_tiles.
    roundtrip = gu.state_dict()
    assert "st16_tiles" in roundtrip
    assert roundtrip["st16_tiles"].shape == sd["gate_up_proj.st16_tiles"].shape

    # Attaching St16ExpertSlabCache pins the host tiles in place.
    slab = St16ExpertSlabCache(gu, dn, dev, capacity=16, warm_start=True)
    assert slab.gu_host.device.type == "cpu" and slab.gu_host.is_pinned()
    assert slab.dn_host.device.type == "cpu" and slab.dn_host.is_pinned()
    assert slab.gu_slab.device == dev and slab.gu_slab.is_contiguous()
    assert slab.dn_slab.device == dev and slab.dn_slab.is_contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_st16_slab_cache_bitwise_parity_decode_and_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = torch.device("cuda:0")
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg = Qwen4Config(
        vocab_size=512,
        hidden_size=512,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        num_experts=256,
        num_experts_per_tok=8,
        num_hidden_layers=1,
    )
    sd_experts = _make_dyn2tier_state_dict(256, 32, 512, 256, seed=42)

    # Reference: full GPU-resident st16_tiles.
    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "0")
    ref_moe = Qwen4SparseMoe(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    ref_moe.experts.load_state_dict({k: v.clone() for k, v in sd_experts.items()}, strict=False)
    _init_mixed_linear_weights(ref_moe, seed=99, std=0.05)
    ref_moe.to(dev)

    # Test: host-only pinned st16_tiles with a SMALL 12-slot GPU slab cache to exercise heavy evictions AND prefill chunking!
    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "2600")
    slab_moe = Qwen4SparseMoe(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    slab_moe.experts.load_state_dict({k: v.clone() for k, v in sd_experts.items()}, strict=False)
    _init_mixed_linear_weights(slab_moe, seed=99, std=0.05)
    slab_moe.to(dev)
    slab = St16ExpertSlabCache(
        slab_moe.experts.gate_up_proj,
        slab_moe.experts.down_proj,
        dev,
        capacity=12,
        warm_start=True,
    )
    slab_moe._st16_slab_cache = slab

    # 1. M=1 decode over 24 steps (forces repeated hits, misses, and CLOCK evictions).
    g = torch.Generator(device=dev).manual_seed(101)
    with torch.no_grad():
        for _ in range(24):
            x = torch.randn((1, 1, 512), device=dev, dtype=torch.bfloat16, generator=g)
            y_ref = ref_moe(x)
            y_slab = slab_moe(x)
            assert torch.equal(y_slab, y_ref), (
                f"M=1 decode mismatch: max_diff={(y_slab - y_ref).abs().max().item()}"
            )
    assert slab.lookups > 0
    assert slab.misses > 0
    assert slab.evictions > 0

    # 2. M=64 prefill where unique active cold experts >> slab capacity (12) -> exercises exact chunking path!
    with torch.no_grad():
        x_prefill = torch.randn((1, 64, 512), device=dev, dtype=torch.bfloat16, generator=g)
        y_ref_p = ref_moe(x_prefill)
        y_slab_p = slab_moe(x_prefill)
        assert torch.equal(y_slab_p, y_ref_p), (
            f"M=64 chunked prefill mismatch: max_diff={(y_slab_p - y_ref_p).abs().max().item()}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_mode", ["bf16", "int8_sink5"])
def test_split_layer_slab_cuda_graph_parity(monkeypatch: pytest.MonkeyPatch, kv_mode: str) -> None:
    dev = torch.device("cuda:0")
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg_dict = {
        "vocab_size": 512,
        "hidden_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "hc_count": 4,
        "hc_lowrank": 64,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "conv_kernel_size": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "ple_layer_idx": -1,
        "indexer_n_heads": 0,
        "indexer_head_dim": 0,
        "kv_cache_mode": kv_mode,
        "stop_tokens": [0],
    }

    # Build reference full-resident model.
    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "0")
    ref_model = Qwen4(cfg_dict, dtype=torch.bfloat16, device="cpu", operations=ops)
    _init_mixed_linear_weights(ref_model, seed=2026, std=0.02)
    for li, layer in enumerate(ref_model.model.layers):
        sd = _make_dyn2tier_state_dict(256, 32, 512, 256, seed=300 + li)
        layer.mlp.experts.load_state_dict(sd, strict=False)
    ref_model.to(dev)

    # Build slab-cached clone with identical weights and 16 slots/layer.
    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "2600")
    slab_model = Qwen4(cfg_dict, dtype=torch.bfloat16, device="cpu", operations=ops)
    _init_mixed_linear_weights(slab_model, seed=2026, std=0.02)
    for li, layer in enumerate(slab_model.model.layers):
        sd = _make_dyn2tier_state_dict(256, 32, 512, 256, seed=300 + li)
        layer.mlp.experts.load_state_dict(sd, strict=False)
    slab_model.to(dev)
    slab_info = slab_model.model.configure_st16_slab_cache(dev, cache_mib=32, warm_start=True)
    assert slab_info["enabled"] is True
    for layer in slab_model.model.layers:
        assert layer.mlp.experts.gate_up_proj.dyn_bank.st16_tiles.device.type == "cpu"
        assert layer.mlp._st16_slab_cache is not None
        # Force a tight 16-slot slab to exercise evictions inside split-layer CUDA Graphs!
        layer.mlp._st16_slab_cache = St16ExpertSlabCache(
            layer.mlp.experts.gate_up_proj,
            layer.mlp.experts.down_proj,
            dev,
            capacity=16,
            warm_start=True,
        )
    slab_model.model.invalidate_cuda_graphs()

    counters = attach_qwen4_execution_counters(slab_model)
    prompt_ids = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], dtype=torch.long, device=dev)
    with torch.no_grad():
        ref_embeds = ref_model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        slab_embeds = slab_model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        ref_toks = ref_model.generate(
            embeds=ref_embeds,
            do_sample=False,
            max_length=12,
            temperature=0.0,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        slab_toks = slab_model.generate(
            embeds=slab_embeds,
            do_sample=False,
            max_length=12,
            temperature=0.0,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )

    assert slab_toks == ref_toks, f"Token mismatch ({kv_mode}): slab={slab_toks} != ref={ref_toks}"
    assert counters.slab_graph_captures == 1
    assert counters.slab_graph_replays >= 9
    assert counters.st16_slab_lookups > 0
    stats = slab_model.model.get_st16_slab_cache_stats()
    assert stats["layers"] == 2
    assert stats["lookups"] == counters.st16_slab_lookups


def test_madvise_random_and_ple_prefetch_worker():
    import sys
    from comfy.text_encoders.qwen4 import _PlePrefetchWorker, _advise_random_host_tensor

    t = torch.empty((4096,), dtype=torch.uint8, device="cpu")
    ok = _advise_random_host_tensor(t)
    if sys.platform.startswith("linux"):
        assert ok is True
    assert _advise_random_host_tensor(torch.empty((0,), dtype=torch.uint8)) is False

    worker = _PlePrefetchWorker()
    worker.submit(lambda a, b=0: a + b, 19, b=23)
    assert worker.join() == 42

    def _boom():
        raise ValueError("ple_err")

    worker.submit(_boom)
    with pytest.raises(ValueError, match="ple_err"):
        worker.join()


def test_clip_load_sd_assigns_zero_copy_when_host_only_present():
    import comfy.sd

    class _DummyHostSub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._comfy_host_only = True
            self.weight = torch.nn.Parameter(torch.empty((4, 8), dtype=torch.float32), requires_grad=False)

    class _DummyStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shard = _DummyHostSub()
            self.last_can_assign = None

        def load_sd(self, sd):
            self.last_can_assign = getattr(self, "can_assign_sd", False)
            return self.load_state_dict(sd, strict=False, assign=self.last_can_assign)

    class _StaticPatcher:
        def is_dynamic(self):
            return False

    clip = comfy.sd.CLIP(no_init=True)
    clip.cond_stage_model = _DummyStage()
    clip.patcher = _StaticPatcher()

    src_tensor = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    src_ptr = src_tensor.data_ptr()
    clip.load_sd({"shard.weight": src_tensor}, full_model=False)
    assert clip.cond_stage_model.last_can_assign is True
    assert clip.cond_stage_model.shard.weight.data_ptr() == src_ptr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen4_slab_split_graph_async_ple_overlap_parity(monkeypatch):
    """Verify async PLE prefetch worker overlaps with Stage 0 and produces bit-exact tokens vs eager."""
    dev = torch.device("cuda:0")
    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    cfg_dict = {
        "vocab_size": 128,
        "hidden_size": 512,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hc_count": 4,
        "hc_lowrank": 64,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "conv_kernel_size": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "ple_layer_idx": 1,
        "ple_n_heads": 4,
        "ple_head_dim": 16,
        "ngram_size": 3,
        "ple_shard_sizes": [64, 64],
        "ple_fp8": False,
        "indexer_n_heads": 0,
        "indexer_head_dim": 0,
        "kv_cache_mode": "bf16",
        "stop_tokens": [0],
    }

    def _init_ple(m: Qwen4):
        ple_emb = m.model.layers[1].ple.ple_embedding
        ple_emb.layer_multipliers.copy_(torch.tensor([131, 257, 521], dtype=torch.int64))
        ple_emb.ngram_heads_offsets.copy_(torch.tensor([0, 32, 64, 96], dtype=torch.int64))
        ple_emb.ngram_heads_vocab_sizes.copy_(torch.tensor([32, 32, 32, 32], dtype=torch.int64))
        g = torch.Generator().manual_seed(777)
        for s in range(2):
            sh = getattr(ple_emb.ngram_embedding, f"shard_{s}")
            sh.weight.data.copy_((torch.randn(sh.weight.shape, generator=g) * 0.05).to(torch.bfloat16))

    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "0")
    ref_model = Qwen4(cfg_dict, dtype=torch.bfloat16, device="cpu", operations=ops)
    _init_mixed_linear_weights(ref_model, seed=4040, std=0.02)
    _init_ple(ref_model)
    for li, layer in enumerate(ref_model.model.layers):
        layer.mlp.experts.load_state_dict(_make_dyn2tier_state_dict(256, 32, 512, 256, seed=500 + li), strict=False)
    ref_model.to(dev)

    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "2600")
    slab_model = Qwen4(cfg_dict, dtype=torch.bfloat16, device="cpu", operations=ops)
    _init_mixed_linear_weights(slab_model, seed=4040, std=0.02)
    _init_ple(slab_model)
    for li, layer in enumerate(slab_model.model.layers):
        layer.mlp.experts.load_state_dict(_make_dyn2tier_state_dict(256, 32, 512, 256, seed=500 + li), strict=False)
    slab_model.to(dev)
    slab_model.model.configure_st16_slab_cache(dev, cache_mib=32, warm_start=True)
    for layer in slab_model.model.layers:
        layer.mlp._st16_slab_cache = St16ExpertSlabCache(
            layer.mlp.experts.gate_up_proj,
            layer.mlp.experts.down_proj,
            dev,
            capacity=16,
            warm_start=True,
        )
    slab_model.model.invalidate_cuda_graphs()
    slab_model.persist_cuda_graphs = True

    counters = attach_qwen4_execution_counters(slab_model)
    prompt_ids = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], dtype=torch.long, device=dev)
    with torch.no_grad():
        ref_toks = ref_model.generate(
            embeds=ref_model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16),
            initial_input_ids=prompt_ids,
            do_sample=False,
            max_length=12,
            temperature=0.0,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        slab_toks = slab_model.generate(
            embeds=slab_model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16),
            initial_input_ids=prompt_ids,
            do_sample=False,
            max_length=12,
            temperature=0.0,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )

    assert slab_toks == ref_toks, f"Async PLE slab mismatch: {slab_toks} != {ref_toks}"
    assert counters.slab_graph_captures == 1
    assert counters.slab_graph_replays >= 9
    assert slab_model.model._slab_graph is not None
    assert slab_model.model._slab_graph["ple_stage_idx"] == 1
    assert slab_model.model._ple_prefetch_worker is not None
    slab_model.invalidate_cuda_graphs()
