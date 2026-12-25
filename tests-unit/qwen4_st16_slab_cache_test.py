from __future__ import annotations

import mmap
import threading
from concurrent.futures import ThreadPoolExecutor
import weakref
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
from comfy.text_encoders import qwen4
from script_examples import bench_qwen4_interleaved_eviction as bench
from comfy.text_encoders.qwen4_ple_cache import HostPLEStagingCache, advise_random_rows
from qwen4_dflash2_test import _model, PROMPT
from qwen4_cuda_spec_parity_test import _generate, _simulate_capture, _model as _graph_model
from comfy.text_encoders.qwen4 import (
    Qwen4,
    Qwen4Config,
    Qwen4SparseMoe,
    ShardedHostEmbedding,
    PerExpertClockSlabCache,
    _slab_capacities,
    _auto_expert_slabs,
    attach_qwen4_execution_counters,
)


def _init_mixed_linear_weights(module: torch.nn.Module, *, seed: int = 99, std: float = 0.02) -> None:
    g = torch.Generator().manual_seed(seed)
    for name, sub in module.named_modules():
        if hasattr(sub, "in_features") and hasattr(sub, "out_features") and not hasattr(sub, "num_experts"):
            w = torch.randn((sub.out_features, sub.in_features), dtype=torch.bfloat16, generator=g) * std
            sub.weight = torch.nn.Parameter(w, requires_grad=False)
    for name, p in module.named_parameters():
        if p is not None and p.is_floating_point() and not isinstance(p, comfy.ops.QuantizedTensor):
            if "norm" in name or "A_log" in name or "dt_bias" in name:
                p.data.fill_(0.0)
            elif name.endswith("embed_tokens.weight") or "conv1d" in name:
                p.data.copy_(torch.randn(p.shape, dtype=p.dtype, generator=g) * std)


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

    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        comfy.ops.resolve_st16_slab_cache_mib()

    for off_val in ("0", "off", "false", "none"):
        monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", off_val)
        assert comfy.ops.resolve_st16_slab_cache_mib() == 0

    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "not_a_number")
    assert comfy.ops.resolve_st16_slab_cache_mib() == 0


def test_allocate_st16_slab_capacities_proportional() -> None:
    # 40 layers mirroring realistic cold expert counts (112..231) and ~1.0 MiB/expert.
    expert_bytes = 1_007_616
    specs = [(112 + (i * 3), expert_bytes) for i in range(40)]
    caps = _slab_capacities(specs, 2600 << 20)
    assert len(caps) == 40
    total_bytes = sum(c * expert_bytes for c in caps)
    assert total_bytes <= 2600 * 1024 * 1024
    assert total_bytes >= 2598 * 1024 * 1024
    for (num_st, _), c in zip(specs, caps):
        assert 8 <= c <= num_st
    assert caps[-1] > caps[0]

    # Generous budget caches 100% of cold experts without exceeding num_st.
    full_caps = _slab_capacities(specs, 16000 << 20)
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
    assert gu._st16_host_store._comfy_host_only
    assert dn._st16_host_store._comfy_host_only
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

    slab = moe.experts.get_slab(dev)
    assert all(t.is_pinned() for t in slab.host)
    assert all(t.device == dev and t.is_contiguous() for t in slab.slabs)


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

    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "2600")
    slab_moe = Qwen4SparseMoe(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    slab_moe.experts.load_state_dict({k: v.clone() for k, v in sd_experts.items()}, strict=False)
    _init_mixed_linear_weights(slab_moe, seed=99, std=0.05)
    slab_moe.to(dev)
    slab_moe.experts.capacity = 12
    slab = slab_moe.experts.get_slab(dev)

    g = torch.Generator(device=dev).manual_seed(101)
    for _ in range(24):
        x = torch.randn((1, 1, 512), device=dev, dtype=torch.bfloat16, generator=g)
        y_ref = ref_moe(x)
        y_slab = slab_moe(x)
        assert torch.equal(y_slab, y_ref), (
            f"M=1 decode mismatch: max_diff={(y_slab - y_ref).abs().max().item()}"
        )
    assert slab.misses > 0
    assert slab.evictions > 0

    # Prefill needs several batches of 12 experts.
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
    for layer in slab_model.model.layers:
        layer.mlp.experts.capacity = 16
    slab_model.persist_cuda_graphs = True
    counters = attach_qwen4_execution_counters(slab_model)
    prompt_ids = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], dtype=torch.long, device=dev)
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
    assert counters.whole_graph_captures == 0
    assert counters.graph_block_replays > 0
    if comfy.ops.resolve_comfy_kitchen_nvrtc_op("dyn2tier_moe_grouped_dp4a_ws", dev) is not None:
        assert all(entry["post_graph"] is not None for entry in slab_model.model._block_graphs.values())
    else:
        assert all(entry.get("deferred_moe") is not None for entry in slab_model.model._block_graphs.values())
    assert all(layer.mlp.experts.slab.misses for layer in slab_model.model.layers)
    slab_model.invalidate_cuda_graphs()
    assert all(layer.mlp.experts.slab is None for layer in slab_model.model.layers)


def test_madvise_random_and_ple_prefetch_worker(tmp_path, monkeypatch):
    path = tmp_path / "shard"
    path.write_bytes(bytes(4096))
    weight = torch.from_file(str(path), shared=True, size=1024)
    calls = []
    monkeypatch.setattr("ctypes.CDLL", lambda _: type("Lib", (), {"madvise": lambda *a: calls.append(a)}))
    advise_random_rows(weight)
    if hasattr(mmap, "MADV_RANDOM"):
        assert calls and calls[0][0].value == weight.data_ptr() and calls[0][2] == mmap.MADV_RANDOM
    cache = HostPLEStagingCache(1)

    def read(ids, dtype):
        return torch.tensor(ids, dtype=dtype).view(-1, 1)

    def fail():
        raise ValueError("ple_err")

    cache.prefetch_tokens(1, lambda: ([42], []), read, torch.float32)
    rows, _ = cache.lookup(1, fail, read, torch.float32, torch.device("cpu"))
    assert rows.item() == 42
    cache.prefetch_tokens(2, fail, read, torch.float32)
    with pytest.raises(ValueError, match="ple_err"):
        cache.lookup(2, fail, read, torch.float32, torch.device("cpu"))
    cache.close()


@pytest.mark.parametrize("full_model", [False, True])
def test_clip_load_sd_assigns_only_host_embeddings(full_model):
    class Stage(torch.nn.Module):
        def load_sd(self, sd):
            return self.load_state_dict(sd, strict=False, assign=self.can_assign_sd)

    clip = comfy.sd.CLIP(no_init=True)
    clip.patcher = SimpleNamespace(is_dynamic=lambda: False)
    stage = clip.cond_stage_model = Stage()
    stage.ple = ShardedHostEmbedding([4, 4], 8, dtype=torch.float32, ops=comfy.ops.manual_cast)
    stage.weight = torch.nn.Parameter(torch.empty(4, 8, dtype=torch.float64))
    ptr = stage.weight.data_ptr()
    src = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    clip.load_sd({"ple.shard_0.weight": src, "weight": src}, full_model=full_model)
    assert stage.ple.shard_0.weight.data_ptr() == src.data_ptr()
    assert stage.weight.data_ptr() == ptr and stage.weight.device.type == "cpu"
    torch.testing.assert_close(stage.weight, src.double())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen4_slab_split_graph_async_ple_overlap_parity(monkeypatch):
    """Check token parity with PLE staging and split block graphs."""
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
    for layer in slab_model.model.layers:
        layer.mlp.experts.capacity = 16
    slab_model.persist_cuda_graphs = True
    counters = attach_qwen4_execution_counters(slab_model)
    prompt_ids = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], dtype=torch.long, device=dev)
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
    assert counters.whole_graph_captures == 0
    assert counters.graph_block_replays > 0
    slab_model.invalidate_cuda_graphs()


def _moe(st16, capacity, *, hidden=256, num_experts=12, top_k=4, seed=22):
    cfg = Qwen4Config(hidden_size=hidden, moe_intermediate_size=hidden, shared_expert_intermediate_size=hidden,
                      num_hidden_layers=1, num_experts=num_experts, num_experts_per_tok=top_k,
                      expert_slab_max_slots=capacity)
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    moe = Qwen4SparseMoe(cfg, device="cpu", dtype=torch.float32, ops=ops)
    g = torch.Generator().manual_seed(seed)
    for mod in moe.modules():
        if hasattr(mod, "in_features") and not hasattr(mod, "num_experts"):
            mod.weight = torch.nn.Parameter(torch.randn(mod.out_features, mod.in_features, generator=g) * 0.02, requires_grad=False)
    sd = _make_dyn2tier_state_dict(num_experts, 2 if st16 else num_experts, hidden, hidden, seed=seed)
    if st16:
        for key in ("tier_mask", "st16_expert_ids", "w4_expert_ids"):
            sd[key] = sd.pop("gate_up_proj." + key)
            sd.pop("down_proj." + key)
    else:
        sd = {key: value for key, value in sd.items() if ".w4_" in key and not key.endswith("expert_ids")}
        for k, t in sd.items():
            if k.endswith("global_scale"):
                t.mul_(torch.linspace(0.5, 1.5, num_experts))
    moe.experts.load_state_dict(sd)
    return moe


@pytest.mark.parametrize("st16", [True, False])
@pytest.mark.parametrize("m", range(1, 17))
def test_verify_parity(st16, m):
    ref, cached = _moe(st16, None), _moe(st16, 6)
    x = torch.randn(1, m, 256, generator=torch.Generator().manual_seed(m))
    x[:, 1::2] = x[:, :1]
    active = set(cached.gate(x).topk(4).indices.flatten().tolist())
    if st16:
        active -= {0, 1}
    expected = ref(x)
    assert torch.isfinite(expected).all()
    assert torch.equal(cached(x), expected)
    slab = cached.experts.slab
    assert slab.misses == len(active) and slab.hits == 0
    assert slab.evictions == max(0, len(active) - slab.capacity)
    assert torch.equal(cached(x), expected)
    if len(active) <= slab.capacity:
        assert slab.hits == len(active)


@pytest.mark.parametrize("st16", [True, False])
def test_clock_protects_late_hits(st16):
    experts = _moe(st16, 4).experts
    slab = experts.get_slab(torch.device("cpu"))
    assert isinstance(slab, PerExpertClockSlabCache)
    slab.resolve([0, 1, 2, 3])
    slots = slab.resolve([4, 5, 4, 0, 1, 5])
    mapping = {eid: slots[eid] for eid in (4, 5, 0, 1)}
    assert mapping == {4: 2, 5: 3, 0: 0, 1: 1}
    assert (slab.hits, slab.misses, slab.evictions) == (2, 6, 2)
    for eid, slot in mapping.items():
        for src, dst in zip(slab.host, slab.slabs):
            assert torch.equal(src[eid].reshape(-1).view(torch.uint8), dst[slot].reshape(-1).view(torch.uint8))
    assert slab.slab_bytes == experts.slab_spec()[1] * 4


@pytest.mark.parametrize("st16", [True, False])
def test_unload(st16, monkeypatch):
    moe = _moe(st16, 4)
    cpu = torch.device("cpu")
    patcher = comfy.model_patcher.ModelPatcher(moe, load_device=cpu, offload_device=cpu)
    mm = comfy.model_management
    loaded = mm.LoadedModel(patcher)
    loaded.real_model = weakref.ref(moe)
    loaded.model_finalizer = weakref.finalize(moe, lambda: None)
    monkeypatch.setattr(mm, "current_loaded_models", [loaded])
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [cpu])
    for release in (lambda: mm.invalidate_model_cuda_graphs(moe), lambda: patcher.unpatch_model(cpu), mm.unload_all_models):
        slab = moe.experts.get_slab(cpu)
        refs = [weakref.ref(t) for t in slab.slabs]
        release()
        assert moe.experts.slab is None and slab.slab_bytes == 0
        assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("kwargs", [dict(mtp=3), dict(spec_mode="dflash2", dflash2_block_size=6)])
def test_greedy_parity(kwargs):
    model = _model()
    for i, layer in enumerate(model.model.layers):
        layer.mlp = _moe(False, 3, hidden=32, num_experts=8, top_k=2, seed=i)
    model.persist_cuda_graphs = True
    counters = attach_qwen4_execution_counters(model)
    for layer in model.model.layers:
        layer.mlp.experts.capacity = 0
    reference = _generate(model, PROMPT, 12, mtp=False)
    for layer in model.model.layers:
        layer.mlp.experts.capacity = 3
    assert _generate(model, PROMPT, 12, **kwargs) == reference
    assert counters.mtp_steps if "mtp" in kwargs else counters.dflash2_steps
    assert counters.whole_graph_captures == 0
    assert counters.expert_slab_misses > 0 and counters.expert_slab_hits > 0
    if "spec_mode" in kwargs:
        assert all(layer.mlp.experts.slab is None for layer in model.model.layers)
    model.invalidate_cuda_graphs()
    assert all(layer.mlp.experts.slab is None for layer in model.model.layers)


@pytest.mark.parametrize("st16", [False, True])
@pytest.mark.parametrize("m", [1, 4, 6, 8, 16])
def test_grouped_verify(monkeypatch, st16, m):
    # Run the grouped operators' CPU references with the same compact routing as CUDA.
    width = 256 if st16 else 128
    route = comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", "cpu")
    name = "dyn2tier_moe_grouped_dp4a_ws" if st16 else "nvfp4_moe_grouped_dp4a_ws"
    if route is None or comfy.ops.resolve_comfy_kitchen_nvrtc_op(name, "cpu") is None:
        pytest.skip("Requires Qwen4 Comfy Kitchen CPU reference operators")
    ref, cached = [_moe(st16, capacity, hidden=width, num_experts=256, top_k=8) for capacity in (None, 10)]
    g = torch.Generator().manual_seed(m)
    x = torch.randn(m, width, generator=g)
    logits = torch.randn(m, 256, generator=g)
    logits[:, :5] += 20
    logits[1::2] = logits[:1]
    active = set(logits.topk(8).indices.flatten().tolist())
    if st16:
        active -= {0, 1}
    else:
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is x))
    full = ref._forward_routed_device_compact(x, logits, route, None)
    actual = cached._forward_routed_device_compact(x, logits, route, None)
    assert actual[-1] == full[-1] == ("two_tier_grouped" if st16 else "nvfp4_grouped_cuda")
    for a, b in zip(actual[:3], full[:3]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
    assert cached.experts.slab.misses == len(active)


@pytest.mark.parametrize("st16", [True, False])
@pytest.mark.parametrize("m", [1, 6, 8])
def test_post_slab_replay(monkeypatch, st16, m):
    grouped = comfy.ops.resolve_comfy_kitchen_nvrtc_op("nvfp4_moe_grouped_dp4a_ws", "cpu")
    if grouped is None or comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", "cpu") is None:
        pytest.skip("Requires Qwen4 Comfy Kitchen CPU reference operators")
    target = _graph_model().model
    layer = target.layers[0]
    width = 256 if st16 else 128
    mlp = layer.mlp = _moe(st16, 8, hidden=width, num_experts=256, top_k=8)
    if not st16:
        monkeypatch.setattr(mlp, "_nvfp4_grouped_op", lambda flat: grouped)
    slab = mlp.experts.get_slab(torch.device("cpu"))
    buffers = slab.routes.data_ptr(), slab.slot_ids.data_ptr()
    for seed in (1, 2):
        x = torch.randn(1, 1, width, generator=torch.Generator().manual_seed(seed)).expand(1, m, width)
        residual = torch.zeros(1, m, 4, width)
        inject = torch.zeros(1, m, 4)
        hc = layer.mlp_hyper_connection, residual, inject
        expected = mlp(x, hc=hc)
        route, shared = mlp._slab_graph_inputs(x)
        raw = route[2].clone()
        entry = dict(layer_idx=0, updates=[], deferred_moe=(x, inject), buf_out=residual,
                     slab_inputs=(route, shared), graph=SimpleNamespace(replay=lambda: route[2].copy_(raw)),
                     post_graph=SimpleNamespace(replay=lambda: mlp._slab_graph_output(x, route, shared, hc, True)))
        target._replay_block(entry, None, None)
        torch.testing.assert_close(residual, expected)
        residual.zero_()
        target._get_fast_token_plan([entry], None)
        target._fast_token_plan["replays"][0]()
        torch.testing.assert_close(residual, expected)
        assert buffers == (slab.routes.data_ptr(), slab.slot_ids.data_ptr())
    target._block_graphs[0] = entry
    target.invalidate_vbar_cuda_graphs()
    assert not target._block_graphs and slab.slab_bytes == 0


def test_slab_vbar_reserve(monkeypatch):
    model = _graph_model()
    model._auto_slab = True
    for layer in model.model.layers:
        layer.mlp = _moe(False, 6, hidden=128)
    banks = model._slab_banks()
    size = banks[0].slab_spec()[1]
    page = 32 << 20
    limits = []
    vbar = SimpleNamespace(base_addr=0, max_size=4 * page, get_residency=lambda: [1, 0, 0, 0],
                           set_watermark=lambda _: None, set_watermark_limit=limits.append)
    model.model.layers[-1]._v_block = (vbar, page, page)
    model.model.embed_tokens._v_block = (vbar, 2 * page, page)
    monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda dev: 2 * page + 7 * size)
    monkeypatch.setattr(comfy.model_management, "minimum_inference_memory", lambda: 0)
    with pytest.raises(InterruptedError), model._reserve_slab_weights(banks, torch.device("cpu")):
        assert sum(bank.capacity for bank in banks) == 7
        assert limits == [3 * page]
        raise InterruptedError
    assert limits == [3 * page, 0]


def test_split_block_replay(monkeypatch):
    model = _graph_model(dtype=torch.bfloat16)
    target = model.model
    target.graph_block_group_size = 4
    # Exercise both blocks with dense attention when the CPU QSA operators are unavailable.
    if comfy.ops.resolve_comfy_kitchen_nvrtc_op("qwen4_qsa_qknorm_rope_kv_bf16", "cpu") is None:
        target.layers[1].self_attn.indexer = None
    for layer in target.layers:
        layer.mlp = _moe(False, 4, hidden=128).to(dtype=torch.bfloat16)
    device = torch.device("cpu")
    _simulate_capture(monkeypatch, target, 1, 4)
    counters = target.execution_counters
    for expected_captures in (2, 0):
        cache = target._borrow_resident_kv_cache(1, 64, device, torch.bfloat16)
        model.forward_logits(torch.tensor([PROMPT]), cache)
        counters.reset()
        for step in range(3):
            _, _, _, commit = target._run_eager_verify_step(
                [1, 2, 3, 4], cache.caches, cache.extra_caches[0], device, torch.bfloat16, counters=counters)
            commit(1)
        assert counters.graph_block_captures == expected_captures
        assert counters.graph_block_replays == (2 if expected_captures else 6)
        target._clear_tail_graphs()
    assert target.execution_counters.whole_graph_captures == 0
    assert all(entry["deferred_moe"] for entry in target._block_graphs.values())
    for entry in target._block_graphs.values():
        bank = target.layers[entry["layer_idx"]].mlp.experts
        assert entry["routing_refs"][0] is bank._tier_slot_cache[1]
        assert entry["storage_generation"] == ((bank, bank.storage_generation, bank.capacity),)
    target.invalidate_vbar_cuda_graphs()
    assert all(layer.mlp.experts.slab is None for layer in target.layers)


@pytest.mark.parametrize("st16", [False, True])
def test_model_budget_roundtrip_and_dynamic_guard(monkeypatch, st16):
    source = _moe(st16, None).experts
    count, size = source.slab_spec()
    state = {f"model.layers.{i}.mlp.experts.{name}": value
             for i in range(2) for name, value in source.state_dict().items()}
    config = dict(hidden_size=256, vocab_size=64, num_hidden_layers=2, num_experts=12,
                  layer_types=["full_attention"] * 2, moe_intermediate_size=256, num_experts_per_tok=4,
                  head_dim=64, num_attention_heads=4, num_key_value_heads=2, indexer_n_heads=0,
                  expert_slab_budget_bytes=size * 7, expert_slab_max_slots=4)
    ops = comfy.ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    model = Qwen4(config, torch.float32, "cpu", ops=ops)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and not any(".experts." in key for key in missing)
    banks = [layer.mlp.experts for layer in model.model.layers]
    assert sorted(bank.capacity for bank in banks) == [3, 4]
    for bank in banks:
        estimate = comfy.model_management.estimate_dynamic_vram_resident_bytes(bank)
        assert estimate["st16_tile_bytes"] == 0
        assert estimate["host_only_bytes"] == count * size
        assert comfy.model_management.module_size(bank) - comfy.model_management.module_size(bank, exclude_host_only=True) == count * size
    slabs = [bank.get_slab(torch.device("cpu")) for bank in banks]
    assert sum(s.slab_bytes for s in slabs) == size * 7
    with monkeypatch.context() as guard:
        guard.setattr(comfy.memory_management, "aimdo_enabled", True)
        assert model.model._validate_whole_model_graph_eligibility(torch.device("cuda"), torch.bfloat16, [None, None], None, False) is None
    model.invalidate_cuda_graphs()
    assert sum(s.slab_bytes for s in slabs) == 0

    config.pop("expert_slab_budget_bytes")
    config.pop("expert_slab_max_slots")
    auto = Qwen4(config, torch.float32, "cpu", ops=ops)
    auto.load_state_dict(state, strict=False)
    mm = comfy.model_management
    free = mm.module_size(auto) - (count * 2 - 7) * size
    monkeypatch.setattr(mm, "get_free_memory", lambda device: free)
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 0)
    monkeypatch.setattr(mm, "get_total_memory", lambda device: 12 << 30)
    _auto_expert_slabs(auto, None, device=torch.device("cuda"))
    assert sum(layer.mlp.experts.capacity for layer in auto.model.layers) == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA allocator counters")
@pytest.mark.parametrize("st16", [False, True])
def test_cuda_slab_release(st16, monkeypatch):
    device = torch.device("cuda:0")
    cpu = torch.device("cpu")
    moe = _moe(st16, 4)
    patcher = comfy.model_patcher.ModelPatcher(moe, load_device=device, offload_device=cpu)
    mm = comfy.model_management
    loaded = mm.LoadedModel(patcher)
    loaded.real_model = weakref.ref(moe)
    loaded.model_finalizer = weakref.finalize(moe, lambda: None)
    monkeypatch.setattr(mm, "current_loaded_models", [loaded])
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [device])
    baseline = torch.cuda.memory_allocated(device)
    for release in (lambda: mm.invalidate_model_cuda_graphs(moe), lambda: patcher.unpatch_model(cpu), mm.unload_all_models):
        slab = moe.experts.get_slab(device)
        assert all(t.is_pinned() for t in slab.host)
        assert moe.experts.pinned_host_bytes() > 0
        assert slab.routes.is_pinned() and slab.slot_ids.is_pinned()
        slab.resolve([0, 1, 2, 3])
        assert torch.cuda.memory_allocated(device) >= baseline + slab.slab_bytes
        release()
        torch.cuda.synchronize(device)
        assert moe.experts.slab is None and moe.experts.pinned_host_bytes() == 0
        assert torch.cuda.memory_allocated(device) == baseline


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA allocator required"))])
def test_selective_eviction_preserves_routing(device):
    target = _graph_model().model
    target.layers[0].mlp = _moe(True, None)
    target.layers[1].mlp = _moe(False, 4)
    bank = target.layers[0].mlp.experts
    device = torch.device(device)
    table = bank.get_tier_slot(device)
    ref, ptr = weakref.ref(table), table.data_ptr()
    target._block_graphs[0] = dict(routing_refs=(table,), storage_generation=((bank, bank.storage_generation, 0),))
    del table
    target.layers[1].mlp.experts.get_slab(device)
    target.invalidate_vbar_cuda_graphs()
    assert 0 in target._block_graphs and bank._tier_slot_cache[1] is ref()
    assert target.layers[1].mlp.experts.slab is None
    assert torch.empty_like(ref()).data_ptr() != ptr
    assert bank.invalidate_cuda_graphs() == 1 and ref() is not None
    assert target._current_block(0) is None and ref() is None


def test_slab_generation_before_replay():
    target = _graph_model().model
    target.layers[0].mlp = _moe(False, 4)
    bank = target.layers[0].mlp.experts
    device = torch.device("cpu")
    old = bank.get_slab(device)
    generation = bank.storage_generation
    assert generation > 0
    entry = target._block_graphs[0] = dict(group_key=0, layer_idx=0, post_graph=object(),
        graph=SimpleNamespace(replay=lambda: pytest.fail("stale replay")), updates=[],
        storage_generation=((bank, generation, 4),))
    target._get_fast_token_plan([entry], None)
    bank.capacity = 2
    new = bank.get_slab(device)
    assert new.capacity == 2 and old.slab_bytes == 0 and bank.storage_generation > generation
    assert target._fast_token_plan["replays"][0]() is False
    assert not target._block_graphs and target._fast_token_plan is None
    generation = bank.storage_generation
    replacement = bank.get_slab(torch.device("cpu:0"))
    assert replacement is not new and bank.storage_generation > generation
    generation = bank.storage_generation
    assert bank.release_slab_storage() == 1 and bank.storage_generation > generation
    assert bank.invalidate_cuda_graphs() == 0
    bank.get_slab(device)
    assert target.invalidate_cuda_graphs() == 1


def test_slab_route_remap():
    slab = _moe(False, 3).experts.get_slab(torch.device("cpu"))
    ids = torch.tensor([7, 4, 2, 0], dtype=torch.int32)
    offsets = torch.tensor([0, 1, 3, 4, 4], dtype=torch.int32)
    routes, bounds = slab.read_routes(ids, offsets, 1)
    assert list(routes) == [4, 2] and list(bounds) == offsets.tolist()
    slab.remap(ids, routes, 1, None)
    assert ids.tolist() == [7, 0, 1, 0]


def test_clock_frequency_guard():
    slab = _moe(False, 3).experts.get_slab(torch.device("cpu"))
    slab.resolve([0, 1, 2])
    for _ in range(4):
        slab.resolve([0, 0])
    assert slab.referenced == [3, 1, 1]
    sources = slab._src_views[1]
    for eid in (3, 4, 1):
        slab.resolve([eid])
        assert slab.slots[0] == 0
    assert slab._src_views[1] is sources
    assert slab.hits == 4
    with pytest.raises(ValueError, match="capacity"):
        slab.resolve([0, 1, 2, 3])


def test_clock_copy_failure(monkeypatch):
    bank = _moe(True, 2).experts
    slab = bank.get_slab(torch.device("cpu"))
    slab.resolve([0, 1])
    copy = torch.Tensor.copy_
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("projection copy")
        return copy(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_second)
    with pytest.raises(RuntimeError, match="projection copy"):
        slab.resolve([2])
    assert slab.slots == [-1] * len(slab.host[0]) and slab.owners == [-1, -1]
    assert slab.referenced == [0, 0] and slab.hand == 0
    assert slab.resolve([2])[2] == 0


@pytest.mark.parametrize("st16", [True, False])
def test_reclaim_host_pins(monkeypatch, st16):
    bank = _moe(st16, 4).experts
    proj = bank.gate_up_proj
    host = proj.host_expert_tensors(False)
    pinned_storages = weakref.WeakSet()

    def fake_pin(t):
        out = t.clone()
        pinned_storages.add(out.untyped_storage())
        return out

    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t, device=None: t.untyped_storage() in pinned_storages)
    for release in (bank.release_host_pins, lambda: bank.invalidate_cuda_graphs(release_pins=True)):
        pins = proj.host_expert_tensors(True)
        assert pins is proj.host_expert_tensors(True)
        assert bank.pinned_host_bytes() == sum(t.nbytes for t in host)
        refs = [weakref.ref(t) for t in pins]
        del pins
        release()
        assert bank.pinned_host_bytes() == 0 and all(ref() is None for ref in refs)
        assert all(a is b for a, b in zip(host, proj.host_expert_tensors(False)))

    def fail(t):
        raise RuntimeError("pin allocation failed")

    monkeypatch.setattr(torch.Tensor, "pin_memory", fail)
    assert proj.host_expert_tensors(True)[0] is host[0]
    assert bank.pinned_host_bytes() == 0
    assert bank.get_slab(torch.device("cpu")).resolve([1])[1] == 0


@pytest.mark.parametrize("option", ["expert_slab_budget_bytes", "expert_slab_max_slots"])
def test_negative_slab_configuration(option):
    with pytest.raises(ValueError, match="non-negative"):
        Qwen4Config(**{option: -1})


@pytest.mark.parametrize("auto", [True, False])
def test_insufficient_slab_budget(monkeypatch, auto):
    model = _graph_model()
    model._auto_slab = auto
    for layer in model.model.layers:
        layer.mlp = _moe(False, 4)
    banks = model._slab_banks()
    size = banks[0].slab_spec()[1]
    minimum = len(banks) * size
    mm = comfy.model_management
    calls = []
    monkeypatch.setattr(mm, "get_free_memory", lambda dev: minimum - 1)
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 0)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda: calls.append(model.model._graph_generation))
    generation = model.model._graph_generation
    message = f"requested={4 * minimum}, minimum_required={minimum}, available={minimum - 1}"
    with pytest.raises(RuntimeError, match=message), model._reserve_slab_weights(banks, torch.device("cpu")):
        pytest.fail("unreserved allocation")
    assert calls == [generation + 1] and all(bank.slab is None for bank in banks)


def test_explicit_slab_clamp(monkeypatch, caplog):
    model = _graph_model()
    device = torch.device("cpu")
    for layer in model.model.layers:
        layer.mlp = _moe(False, 4)
    banks = model._slab_banks()
    specs = [bank.slab_spec() for bank in banks]
    budget = sum(4 * size for _, size in specs) - 1
    old = banks[0].get_slab(device)
    banks[0].capacity = 5
    generation = banks[0].storage_generation
    monkeypatch.setattr(qwen4, "_slab_available_memory", lambda dev: budget)
    monkeypatch.setattr(comfy.model_management, "soft_empty_cache", lambda: None)
    with model._reserve_slab_weights(banks, device):
        assert [bank.capacity for bank in banks] == _slab_capacities(specs, budget)
        assert banks[0].storage_generation > generation and not old._dst_views
        assert sum(bank.get_slab(device).slab_bytes for bank in banks) <= budget
    assert "Reducing expert slab budget" in caplog.text


@pytest.mark.parametrize("headroom, reserve", [(1024, 1792), (1536, 2048)])
def test_slab_capture_reserve(monkeypatch, headroom, reserve):
    mm = comfy.model_management
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(qwen4, "aimdo_control", SimpleNamespace(lib=True, get_simple_vram_headroom=lambda: headroom << 20))
    monkeypatch.setattr(mm.args, "vram_headroom", 0.25)
    monkeypatch.setattr(mm, "get_free_memory", lambda dev: 20 << 30)
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 0)
    assert qwen4._slab_available_memory(torch.device("cuda")) == (20 << 30) - ((reserve + 256) << 20)


def test_auto_slab_budget_rounding(monkeypatch):
    model = _graph_model()
    model._auto_slab = True
    for layer in model.model.layers:
        layer.mlp = _moe(False, 4)
        monkeypatch.setattr(layer.mlp.experts, "slab_spec", lambda: (256, 1 << 20))
    banks = model._slab_banks()
    for budget in ((150 << 20) - 983040, 150 << 20):
        monkeypatch.setattr(qwen4, "_slab_available_memory", lambda dev: budget)
        with model._reserve_slab_weights(banks, torch.device("cpu")):
            assert [bank.capacity for bank in banks] == [64, 64]


def test_speculative_width_cost_and_hysteresis():
    policy = qwen4._SpeculativeWidthPolicy((8, 4, 6))
    for width, emitted, elapsed in [(8, 6, 12), (4, 3, 3), (6, 4, 5)]:
        for _ in range(8):
            assert policy.choose() == width
            policy.record(width, emitted, elapsed)
    assert policy.choose() == 4
    for _ in range(7):
        policy.record(4, 3, 4.2)
        assert policy.choose() == 4
    policy.record(4, 3, 4.2)
    assert policy.choose() == 4  # Less than 5% improvement at six.
    for _ in range(8):
        policy.record(4, 3, 6)
    assert policy.choose() == 6
    for _ in range(7):
        policy.record(6, 1, 50)
        assert policy.choose() == 6
    policy.record(6, 1, 50)
    assert policy.choose() == 4
    for _ in range(8):
        policy.record(4, 1, 50)
    assert policy.choose(max_width=6) != 8


def test_decode_serializes_invalidation(monkeypatch):
    model = _graph_model()
    entered, resume, attempted = threading.Event(), threading.Event(), threading.Event()

    def logits(*args, **kwargs):
        model.model.invalidate_vbar_cuda_graphs()
        entered.set()
        assert resume.wait(5)
        return torch.arange(16)

    def invalidate():
        attempted.set()
        return model.invalidate_cuda_graphs()

    monkeypatch.setattr(model, "_forward_logits", logits)
    with ThreadPoolExecutor(2) as pool:
        decode = pool.submit(model.decode_slots, None, None, None)
        assert entered.wait(5)
        reset = pool.submit(invalidate)
        assert attempted.wait(5) and not reset.done()
        resume.set()
        assert decode.result() == list(range(16))
        assert reset.result() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [6, 8])
@pytest.mark.parametrize("st16", [True, False])
def test_cuda_same_width_slab_parity(m, st16, monkeypatch):
    monkeypatch.setenv("COMFY_QWEN4_ST16_CACHE_MIB", "0")
    device = torch.device("cuda:0")
    route = comfy.ops.resolve_comfy_kitchen_nvrtc_op("device_route_compact_256", device)
    if route is None:
        pytest.skip("Requires compact routing")
    ref, cached = [_moe(st16, cap, num_experts=256, top_k=8).to(device) for cap in (None, 64)]
    g = torch.Generator(device=device).manual_seed(m)
    x = torch.randn(m, 256, device=device, dtype=torch.bfloat16, generator=g)
    logits = torch.randn(m, 256, device=device, generator=g)
    full = ref._forward_routed_device_compact(x, logits, route, None)
    actual = cached._forward_routed_device_compact(x, logits, route, None)
    assert full[-1] == actual[-1] == ("two_tier_grouped" if st16 else "nvfp4_grouped_cuda")
    assert cached.experts.slab.misses > 0
    for a, b in zip(actual[:3], full[:3]):
        if not torch.equal(a, b):
            idx = tuple((a != b).nonzero()[0].tolist())
            pytest.fail(f"M={m} {full[-1]} first difference at {idx}: slab={a[idx]} full={b[idx]}")


def test_bulk_graph_reset(monkeypatch, caplog):
    target = _graph_model().model
    calls = []

    class Graph:
        def reset(self):
            calls.append("reset")
            if len(calls) == 2:
                raise RuntimeError("reset error")

    for idx in range(4):
        target._block_graphs[idx] = dict(graph=Graph(), post_graph=Graph())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(qwen4.gc, "collect", lambda: calls.append("collect"))
    assert target.invalidate_vbar_cuda_graphs() == 4
    assert calls == ["sync"] + ["reset"] * 8 + ["collect"]
    assert "reset error" in caplog.text


@pytest.mark.parametrize("mib", [256, 384])
@pytest.mark.parametrize("free, expected", [(448, True), (383, False)])
def test_capture_headroom_after_probe(monkeypatch, mib, free, expected):
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(qwen4, "aimdo_control", SimpleNamespace(lib=True, get_total_vram_usage=lambda: 0,
                                                               get_simple_vram_headroom=lambda: 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (free << 20, 8 << 30))
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: None)
    assert qwen4._ensure_aimdo_capture_headroom(torch.device("cuda"), mib << 20) == (expected, True)


def test_failed_slab_replay_retires_layer(monkeypatch):
    target = _graph_model().model
    target.layers[0].mlp = _moe(True, 2)
    bank = target.layers[0].mlp.experts
    slab = bank.get_slab(torch.device("cpu"))
    route = (None, None, None, None, None, None, 0)
    monkeypatch.setattr(slab, "read_routes", lambda *args: ([1], []))

    def fail(*args):
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(slab, "remap", fail)
    for width in (6, 8):
        target._block_graphs[width] = dict(layer_idx=0, graph=SimpleNamespace(replay=lambda: None),
            post_graph=SimpleNamespace(replay=lambda: pytest.fail("partial transfer")), slab_inputs=(route, None),
            storage_generation=((bank, bank.storage_generation, 2),))
    with pytest.raises(RuntimeError, match="transfer failed"):
        target._replay_slab(target._block_graphs[6])
    assert not target._block_graphs and bank.slab is None


def test_benchmark_detects_retained_slab_and_single_byte_growth(monkeypatch):
    device = torch.device("cpu")
    model = _graph_model()
    model.model.layers[0].mlp = _moe(True, 2)
    bank = model.model.layers[0].mlp.experts
    bank.get_slab(device)
    bank.get_tier_slot(device)
    patcher = SimpleNamespace(load_device=device, is_dynamic=lambda: True, loaded_size=lambda: 0)
    clip = SimpleNamespace(patcher=patcher, cond_stage_model=model, tokenize=lambda text: {"qwen4": [[(1,)]]})
    video = SimpleNamespace(**vars(patcher), model=SimpleNamespace(diffusion_model=torch.nn.Identity()),
                            model_size=lambda: 100, unpatch_model=lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, "_load_qwen", lambda *args: (clip, model))
    monkeypatch.setattr(bench, "_load_video", lambda *args: video)
    monkeypatch.setattr(bench, "_run_video_model_step", lambda *args: {})
    monkeypatch.setattr(bench, "_vbar_bytes", lambda p: 100)
    monkeypatch.setattr(bench, "_decode", lambda *args: ([1], dict(whole_graph_captures=0, whole_graph_replays=0,
                        block_captures=1, block_replays=1, eager_fb=0, tok_s=1)))
    for name in ("load_models_gpu", "reset_cast_buffers", "soft_empty_cache", "unload_all_models"):
        monkeypatch.setattr(comfy.model_management, name, lambda *args: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(total_memory=1000))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (500, 1000))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    allocated = iter([10, 10, 11, 0])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: next(allocated))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 100)
    args = SimpleNamespace(cycles=2, modes=["m1"], allow_spilling=False, max_vram_gb=0, strict=True,
                           warmup_tokens=1, steady_tokens=1, video_steps=1, require_eviction=False)
    result = bench._benchmark(args, device)
    assert result["cycles"][1]["coexistence"]
    assert result["after_unload"]["slabs_alive"] == result["after_unload"]["routing_tables_alive"] == 1
    assert len(result["failures"]) == 3 and "changed by 1 bytes" in result["failures"][0]


def test_full_unload_flushes_host_allocator_last(monkeypatch):
    calls = []
    mm = comfy.model_management
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [0, 1])
    monkeypatch.setattr(mm, "free_memory", lambda amount, dev: calls.append(dev))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "accelerator", SimpleNamespace(empty_host_cache=lambda: calls.append("flush")), raising=False)
    mm.unload_all_models()
    assert calls == [0, 1, "flush"]


def test_reserve_slab_weights_preserves_warm_slabs_under_negative_headroom(monkeypatch):
    device = torch.device("cpu")
    slab = SimpleNamespace(device=device, capacity=8)
    bank = SimpleNamespace(capacity=8, slab=slab, tier_slots=None, slab_spec=lambda: (16, 16 << 20))
    invalidated = []
    model = SimpleNamespace(
        _exec_lock=qwen4.threading.RLock(),
        _auto_slab=True,
        get_dynamic_vram__units=lambda: ([], []),
        invalidate_cuda_graphs=lambda: invalidated.append(1),
    )
    monkeypatch.setattr(qwen4, "_slab_available_memory", lambda dev: -(300 << 20))
    with qwen4.Qwen4._reserve_slab_weights(model, [bank], device):
        pass
    assert invalidated == []
    assert bank.capacity == 8
    assert bank.slab is slab
