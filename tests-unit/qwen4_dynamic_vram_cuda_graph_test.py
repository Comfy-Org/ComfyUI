"""Unit and CUDA tests for DynamicVRAM (ModelPatcherDynamic + VBAR) block-level CUDA Graphs in Qwen4.

Covers:
1. Per-block (graph_block_group_size=1, default) and 4-block group (graph_block_group_size=4)
   residency validation, signature tracking, and selective VBAR eviction invalidation (CPU).
2. ModelPatcherDynamic.is_vbar_fully_resident(), partially_unload() selective invalidation,
   unpatch_model(), load(), and load_models_gpu() multi-model invalidation hooks (CPU).
3. Live GPU end-to-end verification under real ModelPatcherDynamic + comfy-aimdo VBAR:
   - Default group_size=1 and optional group_size=4 capture/replay parity vs eager (no whole-model graph).
   - Default persist_cuda_graphs=False scoped release on generate() exit.
   - Partial eviction / constrained-VRAM mixed residency: resident blocks graph-replay while
     evicted blocks cleanly fall back to eager, followed by reload and clean re-capture.
"""

from __future__ import annotations

import ctypes
import importlib
import weakref
from typing import Any

import pytest
import torch
import torch.nn as nn

from comfy.cli_args import args
from script_examples import bench_qwen4_interleaved_eviction as bench

if not torch.cuda.is_available():
    args.cpu = True

import comfy.memory_management as memory_mgmt
import comfy.model_management as mm
import comfy.model_patcher as mp
import comfy.ops as comfy_ops
from comfy.text_encoders import qwen4 as qwen4_mod

try:
    import comfy_aimdo.control as aimdo_control
    import comfy_aimdo.model_vbar as aimdo_vbar
except Exception:
    aimdo_control = None
    aimdo_vbar = None


_VBAR_PAGE_SIZE = 32 << 20


def _make_qwen4_cycle_config(
    *,
    num_hidden_layers: int = 4,
    vocab_size: int = 256,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    head_dim: int = 64,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
) -> dict[str, Any]:
    layer_types = [
        "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
        for i in range(num_hidden_layers)
    ]
    return {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "hc_count": 4,
        "num_hidden_layers": num_hidden_layers,
        "layer_types": layer_types,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "partial_rotary_factor": 0.5,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": head_dim,
        "linear_value_head_dim": head_dim,
        "conv_kernel_size": 4,
        "intermediate_size": intermediate_size,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "indexer_n_heads": 0,
        "indexer_head_dim": 0,
        "ple_layer_idx": -1,
        "lm_head": True,
        "mtp": False,
        "has_vision": False,
    }


def _init_weights(model: nn.Module, *, device: Any, dtype: torch.dtype, seed: int = 42) -> None:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    with torch.no_grad():
        for name, mod in model.named_modules():
            if hasattr(mod, "in_features") and hasattr(mod, "out_features") and (getattr(mod, "weight", None) is None or getattr(mod.weight, "is_meta", False)):
                w = torch.randn((mod.out_features, mod.in_features), generator=gen, dtype=torch.float32) * 0.02
                mod.weight = nn.Parameter(w.to(device=device, dtype=dtype), requires_grad=False)
                if getattr(mod, "comfy_need_lazy_init_bias", False):
                    mod.bias = nn.Parameter(torch.zeros((mod.out_features,), device=device, dtype=dtype), requires_grad=False)
                elif not hasattr(mod, "bias"):
                    mod.bias = None
            elif hasattr(mod, "num_embeddings") and hasattr(mod, "embedding_dim") and (getattr(mod, "weight", None) is None or getattr(mod.weight, "is_meta", False)):
                w = torch.randn((mod.num_embeddings, mod.embedding_dim), generator=gen, dtype=torch.float32) * 0.02
                mod.weight = nn.Parameter(w.to(device=device, dtype=dtype), requires_grad=False)
        for name, p in list(model.named_parameters()):
            if p.is_meta:
                continue
            if "norm" in name or "hc_norm" in name:
                p.fill_(0.0)
            elif "dt_bias" in name or "A_log" in name:
                p.zero_()
            else:
                vals = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.02
                p.copy_(vals.to(device=p.device, dtype=p.dtype))


class _FakeGraph:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def replay(self) -> None:
        assert not self.reset_calls


class _FakeVBAR:
    """In-memory mock of comfy_aimdo.model_vbar.ModelVBAR for CPU unit tests."""

    def __init__(self, num_pages: int, *, base_addr: int = 0x1_0000_0000) -> None:
        self.base_addr = base_addr
        self.nr_pages = num_pages
        self.max_size = num_pages * _VBAR_PAGE_SIZE
        self.offset = num_pages * _VBAR_PAGE_SIZE
        self.reload()

    def reload(self) -> None:
        self._watermark = self.nr_pages
        self._residency = [1] * self.nr_pages  # bit 0 = resident, bit 1 = pinned

    def get_watermark(self) -> int:
        return self._watermark

    def get_residency(self) -> list[int]:
        return list(self._residency)

    def loaded_size(self) -> int:
        return sum(1 for r in self._residency if (r & 1)) * _VBAR_PAGE_SIZE

    def free_memory(self, size_bytes: int) -> int:
        pages_to_free = (int(size_bytes) + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE
        freed = 0
        while pages_to_free > 0 and self._watermark > 0:
            self._watermark -= 1
            if self._residency[self._watermark] & 1:
                self._residency[self._watermark] = 0
                freed += 1
                pages_to_free -= 1
        return freed * _VBAR_PAGE_SIZE


def test_vbar_residency_helpers_and_selective_block_invalidation_cpu() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _make_qwen4_cycle_config(num_hidden_layers=4, vocab_size=64, hidden_size=64, intermediate_size=128)
    model = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", ops=ops)
    _init_weights(model, device="cpu", dtype=torch.float32)

    assert model.model.graph_block_group_size == 1
    assert model.persist_cuda_graphs is False

    vbar = _FakeVBAR(num_pages=4)
    graphs = [_FakeGraph() for _ in range(4)]
    tail_graph = _FakeGraph()
    for i in range(4):
        model.model._block_graphs[i] = {
            "graph": graphs[i],
            "vbar_pages": {id(vbar): (vbar, {i})},
        }
        model.model._block_graph_warmed[i] = ("sig", i)
    model.model._tail_graph = {
        "graph": tail_graph,
        "vbar_pages": {id(vbar): (vbar, {0})},
    }
    model.model._tail_graph_warmed = ("tail",)

    # Partial eviction of top 2 pages (pages 2 and 3) drops ONLY blocks 2 and 3; tail graph on page 0 survives!
    dropped = model.invalidate_vbar_cuda_graphs(vbar, bytes_to_free=2 * _VBAR_PAGE_SIZE)
    assert dropped == 2
    assert graphs[0].reset_calls == 0
    assert graphs[1].reset_calls == 0
    assert graphs[2].reset_calls == 1
    assert graphs[3].reset_calls == 1
    assert tail_graph.reset_calls == 0
    assert model.model._tail_graph is not None
    assert set(model.model._block_graphs.keys()) == {0, 1}
    assert 0 in model.model._block_graph_warmed and 1 in model.model._block_graph_warmed
    assert 2 not in model.model._block_graph_warmed and 3 not in model.model._block_graph_warmed

    # Unmapping pages 1..3 post-eviction drops block 1 while block 0 and tail graph (page 0) survive.
    vbar.free_memory(3 * _VBAR_PAGE_SIZE)
    dropped2 = model.invalidate_vbar_cuda_graphs(vbar)
    assert dropped2 == 1
    assert graphs[0].reset_calls == 0
    assert graphs[1].reset_calls == 1
    assert tail_graph.reset_calls == 0
    assert set(model.model._block_graphs.keys()) == {0}

    # Full invalidation clears remaining block graphs and monolithic tail graph and bumps generation.
    gen_before = model.model._graph_generation
    dropped3 = model.invalidate_cuda_graphs()
    assert dropped3 == 2
    assert graphs[0].reset_calls == 1
    assert tail_graph.reset_calls == 1
    assert len(model.model._block_graphs) == 0
    assert model.model._tail_graph is None
    assert model.model._graph_generation == gen_before + 1


def test_model_patcher_dynamic_residency_and_partial_unload_cpu() -> None:
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _make_qwen4_cycle_config(num_hidden_layers=4, vocab_size=64, hidden_size=64, intermediate_size=128)
    cfg.update(ple_layer_idx=0, ple_n_heads=4, ple_head_dim=8, ple_shard_sizes=[64])
    model = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", ops=ops)
    _init_weights(model, device="cpu", dtype=torch.float32)

    fake_dev = torch.device("cuda:0")
    vbar = _FakeVBAR(num_pages=4)
    model.dynamic_vbars = {fake_dev: vbar}
    model.model_loaded_weight_memory = 0

    # Construct a lightweight ModelPatcherDynamic instance bypassing real CUDA device init.
    patcher = object.__new__(mp.ModelPatcherDynamic)
    patcher.model = model
    patcher.load_device = fake_dev
    patcher.offload_device = torch.device("cpu")
    patcher.backup = {}
    patcher.backup_buffers = {}
    patcher.object_patches_backup = {}

    assert patcher.is_vbar_fully_resident() is True

    graphs = [_FakeGraph() for _ in range(4)]
    for i in range(4):
        model.model._block_graphs[i] = {
            "graph": graphs[i],
            "vbar_pages": {id(vbar): (vbar, {i})},
        }

    ple = model.model.layers[0].ple
    ple.gpu_cache = qwen4_mod.GPUPLECache(4, 64, 4, 8, "cpu", torch.bfloat16)
    # Partial unload evicting 2 pages (64 MiB) invalidates only blocks 2 and 3.
    freed = patcher.partially_unload(torch.device("cpu"), memory_to_free=2 * _VBAR_PAGE_SIZE)
    assert freed == 2 * _VBAR_PAGE_SIZE
    assert ple.gpu_cache is None
    assert patcher.is_vbar_fully_resident() is False
    assert set(model.model._block_graphs.keys()) == {0, 1}
    assert graphs[0].reset_calls == 0 and graphs[1].reset_calls == 0
    assert graphs[2].reset_calls == 1 and graphs[3].reset_calls == 1

    # Full unload (memory_to_free >= loaded_size) invalidates all remaining graphs.
    freed_all = patcher.partially_unload(torch.device("cpu"), memory_to_free=1e32)
    assert freed_all == 2 * _VBAR_PAGE_SIZE
    assert vbar.loaded_size() == 0
    assert len(model.model._block_graphs) == 0
    assert graphs[0].reset_calls == 1 and graphs[1].reset_calls == 1


@pytest.mark.parametrize("partial", [True, False])
def test_eviction_releases_bound_replays_and_updates(partial):
    cfg = _make_qwen4_cycle_config(num_hidden_layers=4, hidden_size=64, intermediate_size=128)
    target = qwen4_mod.Qwen4(cfg, torch.float32, "cpu", ops=comfy_ops.manual_cast).model
    vbar = _FakeVBAR(num_pages=2)
    graph = _FakeGraph()
    graph.cycle = graph.replay
    tensor = torch.empty(1)
    graph_ref, tensor_ref = weakref.ref(graph), weakref.ref(tensor)
    resets = []

    def reset():
        resets.append(True)

    graph.reset = reset
    entry = {"graph": graph, "updates": ((0, graph.replay, tensor),), "vbar_pages": {id(vbar): (vbar, {1})}}
    target._block_graphs[(0, 1)] = entry
    target._get_fast_token_plan([entry], None)
    plan = target._fast_token_plan
    del graph, tensor
    if partial:
        assert target.invalidate_vbar_cuda_graphs(vbar, bytes_to_free=_VBAR_PAGE_SIZE) == 1
    else:
        assert target.invalidate_cuda_graphs() == 1
    assert resets == [True]
    assert target._fast_token_plan is None
    assert not plan
    assert graph_ref() is tensor_ref() is None


def test_token_plan_checks_overlapping_block_and_tail_pages():
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _make_qwen4_cycle_config(num_hidden_layers=4, vocab_size=64, hidden_size=64, intermediate_size=128)
    model = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", ops=ops).model
    vbar = _FakeVBAR(num_pages=4)

    def entry(serials):
        return {"graph": _FakeGraph(), "updates": (), "vbar_pages": {id(vbar): (vbar, set(serials))},
                "vbar_page_serials": {id(vbar): serials}}

    blocks = [entry({1: 5, 2: 6}), entry({2: 6})]
    tail = entry({2: 7, 3: 8})
    span, = model._get_fast_token_plan(blocks, tail)
    replays = model._fast_token_plan["replays"]
    model._get_fast_token_plan(blocks, tail)
    assert replays is model._fast_token_plan["replays"]
    assert replays == tuple(e["graph"].replay for e in [*blocks, tail])
    assert span[1:3] == (1, 4)
    assert set(span[-1]) == {(0, 5), (1, 6), (1, 7), (2, 8)}


def test_vbar_module_residency_checks_signature_and_pin_bits_cpu() -> None:
    lin = comfy_ops.disable_weight_init.Linear(32, 32, bias=False, device="cpu", dtype=torch.float32)
    lin.weight = nn.Parameter(torch.zeros((32, 32), dtype=torch.float32), requires_grad=False)
    lin.comfy_cast_weights = True
    vbar = _FakeVBAR(num_pages=2)
    lin._v = (vbar, vbar.base_addr, 4096)
    sig = (ctypes.c_uint32 * 1)(7)
    lin._v_signature = sig
    lin._v_weight = torch.zeros((32, 32), dtype=torch.float32)
    lin._prefetch = {"signature": sig, "resident": True}

    assert qwen4_mod._is_vbar_module_resident(lin, torch.device("cpu"), require_pinned=True) is True
    assert qwen4_mod._vbar_pages_have_flags(vbar, {0}, 1) is True
    assert qwen4_mod._vbar_pages_have_flags(vbar, {0}, 3) is False  # bit 1 (pinned) not set yet

    vbar._residency[0] = 3  # resident + pinned
    assert qwen4_mod._vbar_pages_have_flags(vbar, {0}, 3) is True

    # Mismatched signature (page evicted & re-mapped with new serial) must reject.
    lin._prefetch["signature"] = (ctypes.c_uint32 * 1)(8)
    assert qwen4_mod._is_vbar_module_resident(lin, torch.device("cpu"), require_pinned=True) is False


def _ensure_real_aimdo_cuda() -> bool:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for live DynamicVRAM GPU test")
    if aimdo_control is None or aimdo_vbar is None:
        pytest.skip("comfy-aimdo required for live DynamicVRAM GPU test")
    prev_enabled = bool(memory_mgmt.aimdo_enabled)
    if aimdo_control.lib is None:
        if not aimdo_control.init():
            pytest.skip("comfy-aimdo native library failed to initialize")
        import comfy_aimdo.host_buffer
        import comfy_aimdo.model_vbar
        import comfy_aimdo.vram_buffer
        importlib.reload(comfy_aimdo.host_buffer)
        importlib.reload(comfy_aimdo.model_vbar)
        importlib.reload(comfy_aimdo.vram_buffer)
        qwen4_mod.comfy_aimdo_vbar = comfy_aimdo.model_vbar
    if not aimdo_control.devctxs:
        assert aimdo_control.init_device(0)
    memory_mgmt.aimdo_enabled = True
    return prev_enabled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live DynamicVRAM GPU test")
def test_live_dynamic_vram_block_graphs_group1_group4_and_eviction() -> None:
    """End-to-end live GPU test on real ModelPatcherDynamic + comfy-aimdo VBAR."""
    prev_aimdo_enabled = _ensure_real_aimdo_cuda()
    try:
        _run_live_dynamic_vram_test_body()
    finally:
        memory_mgmt.aimdo_enabled = prev_aimdo_enabled


def _run_live_dynamic_vram_test_body() -> None:

    device = torch.device("cuda:0")
    cpu = torch.device("cpu")
    mm.unload_all_models()
    mm.soft_empty_cache()

    # Build an 8-layer (2 x [3 GDN + 1 GQA]) synthetic Qwen4 model spanning >= 14 real 32 MiB VBAR pages (~460 MiB)
    # so partial-offload tests have realistic separation above PyTorch/cast-buffer runtime memory.
    cfg = _make_qwen4_cycle_config(
        num_hidden_layers=8,
        vocab_size=2048,
        hidden_size=1536,
        intermediate_size=4096,
        head_dim=128,
        num_attention_heads=12,
        num_key_value_heads=4,
    )
    ops = comfy_ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    model = qwen4_mod.Qwen4(cfg, dtype=torch.bfloat16, device=cpu, ops=ops)
    _init_weights(model, device=cpu, dtype=torch.bfloat16, seed=101)
    counters = qwen4_mod.attach_qwen4_execution_counters(model)

    patcher = mp.ModelPatcherDynamic(model, load_device=device, offload_device=cpu)
    mm.load_models_gpu([patcher])
    vbar = model.dynamic_vbars[device]
    assert vbar is not None
    assert vbar.offset >= 10 * _VBAR_PAGE_SIZE, f"Expected multi-page VBAR, got offset={vbar.offset}"
    assert all(getattr(layer, "_v_block", None) is not None for layer in model.model.layers)

    prompt_ids = torch.tensor([[7, 19, 42, 105]], dtype=torch.long, device=device)

    with torch.inference_mode():
        # 1. Eager DynamicVRAM baseline (enable_block_cuda_graphs=False).
        model.model.enable_block_cuda_graphs = False
        prompt_emb = model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        toks_eager = model.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=8,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert len(toks_eager) == 8
        assert patcher.is_vbar_fully_resident() is True

        # 2. Default per-block CUDA Graphs (group_size=1, persist_cuda_graphs=False) under DynamicVRAM.
        # Verify steady-state token-scoped fast path skips per-block module walks (only warm + capture = 16 calls).
        model.model.enable_block_cuda_graphs = True
        model.model.graph_block_group_size = 1
        model.persist_cuda_graphs = False
        orig_build_sig = model.model._build_block_group_graph_signature_with_pages
        sig_calls = [0]

        def _counting_build_sig(*args, **kwargs):
            sig_calls[0] += 1
            return orig_build_sig(*args, **kwargs)

        model.model._build_block_group_graph_signature_with_pages = _counting_build_sig
        try:
            counters.reset()
            toks_g1 = model.generate(
                embeds=prompt_emb,
                do_sample=False,
                max_length=8,
                stop_tokens=[],
                execution_dtype=torch.bfloat16,
            )
        finally:
            model.model._build_block_group_graph_signature_with_pages = orig_build_sig
        assert toks_g1 == toks_eager, f"group_size=1 parity mismatch: {toks_g1} != {toks_eager}"
        assert counters.whole_graph_captures == 0
        assert counters.whole_graph_replays == 0
        assert counters.graph_block_captures == 8
        assert counters.graph_block_replays == 8 * 5  # steps 3..7 = 5 replay steps * 8 blocks
        assert counters.tail_graph_captures == 1
        assert counters.tail_graph_replays == 5
        assert sig_calls[0] == 8 * 2, f"Expected full signature build only on warm+capture (16), got {sig_calls[0]}"
        # Scoped release: persist_cuda_graphs=False drops all block & tail graphs on exit.
        assert len(model.model._block_graphs) == 0
        assert model.model._tail_graph is None
        assert model.model._fast_token_plan is None

        # 2b. Mixed graphed -> eager -> graphed ping-pong handoff (middle layer 3 forced eager via weight_function).
        model.model.layers[3].self_attn.q_proj.weight_function = [lambda w: w]
        try:
            counters.reset()
            toks_handoff = model.generate(
                embeds=prompt_emb,
                do_sample=False,
                max_length=8,
                stop_tokens=[],
                execution_dtype=torch.bfloat16,
            )
        finally:
            model.model.layers[3].self_attn.q_proj.weight_function = []
        assert toks_handoff == toks_eager, f"Mixed graphed->eager->graphed parity mismatch: {toks_handoff} != {toks_eager}"
        assert counters.graph_block_captures == 7
        assert counters.graph_block_replays == 7 * 5
        assert counters.graph_block_eager_fallbacks == 7  # 7 decode steps on eager layer 3
        assert counters.tail_graph_captures == 1
        assert counters.tail_graph_replays == 5

        # 3. 4-block group CUDA Graph (group_size=4, 1 graph per 3 GDN + 1 GQA cycle => 2 groups) + monolithic tail.
        model.model.graph_block_group_size = 4
        counters.reset()
        toks_g4 = model.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=8,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert toks_g4 == toks_eager, f"group_size=4 parity mismatch: {toks_g4} != {toks_eager}"
        assert counters.whole_graph_captures == 0
        assert counters.whole_graph_replays == 0
        assert counters.graph_block_captures == 2
        assert counters.graph_block_replays == 2 * 5
        assert counters.tail_graph_captures == 1
        assert counters.tail_graph_replays == 5
        assert len(model.model._block_graphs) == 0
        assert model.model._tail_graph is None

        # 4. Partial eviction: persist_cuda_graphs=True, capture all 8 blocks + tail, then evict tail pages.
        model.model.graph_block_group_size = 1
        model.persist_cuda_graphs = True
        counters.reset()
        toks_p = model.generate(
            embeds=prompt_emb,
            do_sample=False,
            max_length=8,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert toks_p == toks_eager
        assert set(model.model._block_graphs.keys()) == set(range(8))
        assert model.model._tail_graph is not None
        loaded_before = vbar.loaded_size()
        assert loaded_before >= 11 * _VBAR_PAGE_SIZE

        # Partially unload top 5 pages (160 MiB): evicted blocks drop graphs, lower blocks + hot tail graph survive!
        freed_partial = patcher.partially_unload(cpu, memory_to_free=5 * _VBAR_PAGE_SIZE)
        assert freed_partial == 5 * _VBAR_PAGE_SIZE
        assert vbar.loaded_size() == loaded_before - 5 * _VBAR_PAGE_SIZE
        assert patcher.is_vbar_fully_resident() is False
        surviving_keys = set(model.model._block_graphs.keys())
        assert 0 < len(surviving_keys) < 8, f"Expected partial survival, got {surviving_keys}"
        assert model.model._tail_graph is not None, "Hot LM-head tail graph on page 0 should survive upper-page eviction"
        assert model.model._fast_token_plan is None, "Selective partially_unload must invalidate cached fast token plan"

        # 5. Constrained VRAM mixed-residency decode:
        # Budget enough VRAM for ~half the VBAR pages + runtime/cast buffers, strictly below full VBAR.
        prev_headroom = aimdo_control.get_simple_vram_headroom()
        try:
            total_mem = torch.cuda.get_device_properties(device).total_memory
            full_vbar_pages = (vbar.offset + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE
            non_vbar_used = max(0, aimdo_control.get_total_vram_usage() - vbar.loaded_size())
            # Keep the VBAR cap strictly below full_vbar_pages (>= 2 pages unmapped so upper
            # blocks cannot fit) while leaving room for cu128 caching-allocator and cast-buffer
            # overhead on large-VRAM GPUs so lower blocks stay resident instead of collapsing to 1 page.
            budget_bytes = max(
                (full_vbar_pages // 2) * _VBAR_PAGE_SIZE + (64 << 20),
                (full_vbar_pages - 2) * _VBAR_PAGE_SIZE,
            )
            aimdo_control.set_simple_vram_headroom(max(0, total_mem - non_vbar_used - budget_bytes))
            counters.reset()
            toks_partial = model.generate(
                embeds=prompt_emb,
                do_sample=False,
                max_length=8,
                stop_tokens=[],
                execution_dtype=torch.bfloat16,
            )
            assert toks_partial == toks_eager, f"Partial-residency parity mismatch: {toks_partial} != {toks_eager}"
            assert 0 < counters.graph_block_captures < 8, (
                f"Expected mixed residency captures (1..7), got {counters.as_dict()}"
            )
            assert counters.graph_block_replays > 0, "Resident lower blocks should still replay CUDA graphs"
            assert counters.tail_graph_replays > 0, "Hot LM-head tail graph on page 0 should replay under partial offload"
            assert counters.graph_block_eager_fallbacks > 0, "Evicted upper blocks should fall back cleanly to eager"
        finally:
            aimdo_control.set_simple_vram_headroom(prev_headroom)

        # 6. Competing model eviction + full unload + clean reload & re-capture!
        competing = nn.Sequential(comfy_ops.disable_weight_init.Linear(2048, 2048, bias=False, device=cpu, dtype=torch.bfloat16))
        competing[0].weight = nn.Parameter(torch.randn(2048, 2048, dtype=torch.bfloat16) * 0.02, requires_grad=False)
        competing_patcher = mp.ModelPatcherDynamic(competing, load_device=device, offload_device=cpu)
        mm.load_models_gpu([competing_patcher])
        patcher.unpatch_model(cpu, unpatch_weights=True)
        assert len(model.model._block_graphs) == 0
        assert model.model._tail_graph is None
        assert vbar.loaded_size() == 0

        # Reload Qwen4 via load_models_gpu, re-warm VBAR (including embed_tokens), re-capture all 8 blocks + tail!
        mm.load_models_gpu([patcher])
        prompt_emb_reloaded = model.model.embed_tokens(prompt_ids, out_dtype=torch.bfloat16)
        counters.reset()
        toks_reloaded = model.generate(
            embeds=prompt_emb_reloaded,
            do_sample=False,
            max_length=8,
            stop_tokens=[],
            execution_dtype=torch.bfloat16,
        )
        assert toks_reloaded == toks_eager
        assert counters.graph_block_captures == 8
        assert counters.graph_block_replays == 8 * 5
        assert counters.tail_graph_captures == 1
        assert counters.tail_graph_replays == 5
        assert patcher.is_vbar_fully_resident() is True

    patcher.unpatch_model(cpu, unpatch_weights=True)
    competing_patcher.unpatch_model(cpu, unpatch_weights=True)
    mm.unload_all_models()
    mm.soft_empty_cache()


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_hc_uses_only_pinned_unpatched_vbar_weights(monkeypatch, rows):
    cfg = qwen4_mod.Qwen4Config(hidden_size=32, hc_lowrank=8)
    hc = qwen4_mod.HyperConnection(cfg, has_inject=True, device="cpu", dtype=torch.bfloat16,
                                   ops=comfy_ops.manual_cast)
    vb = _FakeVBAR(1)
    modules = [hc.hc_norm, hc.input_mix_weight_down, hc.input_mix_weight_up, hc.block_inject_weight]
    for module in modules:
        module._v = (vb, vb.base_addr, 4096)
        module.comfy_cast_weights = True
        module._v_signature = (ctypes.c_uint32 * 1)(9)
        module._prefetch = {"signature": module._v_signature, "resident": True}
        module._v_weight = torch.randn_like(module.weight)
    x = torch.randn(1, rows, cfg.hc_count, cfg.hidden_size, dtype=torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is x))

    def resolve(name, device):
        assert name == "qwen4_hc_pre_mix_bf16"
        return lambda x, *weights, **kwargs: weights

    monkeypatch.setattr(comfy_ops, "resolve_comfy_kitchen_nvrtc_op", resolve)
    assert all(w is m._v_weight for w, m in zip(hc.pre_mix(x), modules, strict=True))
    down = hc.input_mix_weight_down
    down.weight_function = [lambda w: w]
    assert hc._resolve_plain_resident_linear_weight(down, x.device) is None
    down.weight_function = []
    down._prefetch = None
    assert hc._resolve_plain_resident_linear_weight(down, x.device) is None


def test_page_zero_eviction_drops_mtp_and_all_draft_widths():
    ops = comfy_ops.mixed_precision_ops({}, torch.float32, full_precision_mm=True)
    cfg = _make_qwen4_cycle_config(num_hidden_layers=4, vocab_size=64, hidden_size=64, intermediate_size=128)
    model = qwen4_mod.Qwen4(cfg, dtype=torch.float32, device="cpu", ops=ops)
    vbar = _FakeVBAR(num_pages=3)
    graphs = [_FakeGraph() for _ in range(5)]
    entries = [{"graph": graph, "vbar_pages": {id(vbar): (vbar, {0})}} for graph in graphs]
    model._mtp_draft_graph = model._mtp_draft_warmed = entries[0]
    model._mtp_sync_graph = model._mtp_sync_warmed = entries[1]
    for width, entry in zip((4, 6, 8), entries[2:]):
        model.model._select_tail_width(width)
        model.model._tail_graph = entry
    assert model.invalidate_vbar_cuda_graphs(vbar, bytes_to_free=2 * _VBAR_PAGE_SIZE) == 0
    assert all(graph.reset_calls == 0 for graph in graphs)
    vbar.free_memory(3 * _VBAR_PAGE_SIZE)
    assert model.invalidate_vbar_cuda_graphs(vbar) == 5
    assert all(graph.reset_calls == 1 for graph in graphs)
    assert model._mtp_draft_warmed is model._mtp_sync_warmed is model.model._tail_graph is None


def test_eight_layer_groups_drop_only_evicted_pages(monkeypatch):
    cfg = _make_qwen4_cycle_config(num_hidden_layers=16, hidden_size=64, intermediate_size=128)
    model = qwen4_mod.Qwen4(cfg, torch.float32, "cpu", ops=comfy_ops.manual_cast).model
    model.graph_block_group_size = 8
    monkeypatch.setattr(mm.args, "disable_cuda_graphs", False)
    groups = model._decode_layer_groups(fixed_kv=True, batch_size=1, seq_len=8, has_padding_mask=False,
                                         all_intermediate=None, intermediate_output=None, verifying=True)
    assert groups == [tuple(range(8)), tuple(range(8, 16))]
    vbar = _FakeVBAR(num_pages=16)
    graphs = [_FakeGraph(), _FakeGraph()]
    for group, graph in zip(groups, graphs):
        model._block_graphs[group] = {"graph": graph, "vbar_pages": {id(vbar): (vbar, set(group))}}
    assert model.invalidate_vbar_cuda_graphs(vbar, bytes_to_free=_VBAR_PAGE_SIZE) == 1
    assert list(model._block_graphs) == groups[:1]
    assert [graph.reset_calls for graph in graphs] == [0, 1]
    assert model._whole_graph is None and not model._whole_verify_graphs


@pytest.mark.parametrize("live", [False, True], ids=["cpu", "cuda"])
def test_interleaved_video_competitor_multi_cycle_eviction(monkeypatch, live):
    previous = _ensure_real_aimdo_cuda() if live else memory_mgmt.aimdo_enabled
    try:
        with torch.set_grad_enabled(False):
            _interleaved_video_cycles(monkeypatch, live)
    finally:
        mm.unload_all_models()
        memory_mgmt.aimdo_enabled = previous


def _interleaved_video_cycles(monkeypatch, live):
    cpu = torch.device("cpu")
    cuda = torch.device("cuda:0")
    device = cuda if live else cpu
    dtype = torch.bfloat16 if live else torch.float32
    cfg = _make_qwen4_cycle_config(num_hidden_layers=8, hidden_size=1024 if live else 64,
                                   intermediate_size=3072 if live else 128, head_dim=128 if live else 32,
                                   num_attention_heads=8 if live else 2)
    cfg.update(mtp=True, ple_layer_idx=0, ngram_size=3, ple_n_heads=4, ple_head_dim=16,
               ple_shard_sizes=[64], ple_conv_kernel_size=3)
    model = qwen4_mod.Qwen4(cfg, dtype=dtype, device=cpu,
                            ops=comfy_ops.mixed_precision_ops({}, dtype, full_precision_mm=True))
    _init_weights(model, device=cpu, dtype=dtype)
    model.model.graph_block_group_size = 4
    model.persist_cuda_graphs = True
    ple = model.model.layers[0].ple
    ple.ple_embedding.ngram_heads_vocab_sizes.fill_(16)
    ple.ple_embedding.ngram_heads_offsets.copy_(torch.arange(4) * 16)
    ple.ple_embedding.layer_multipliers.copy_(torch.tensor([1315423911, 2654435761, 40503]))
    counters = qwen4_mod.attach_qwen4_execution_counters(model)
    prompt = torch.tensor([[7, 19, 42, 105]], device=device)
    video = bench._synthetic_video(0.25 if live else 0.01, device)
    if not live:
        monkeypatch.setattr(mp.ModelPatcherDynamic, "register_load_device", lambda self, device: None)
        monkeypatch.setattr(mp.ModelPatcherDynamic, "partially_unload_ram", lambda self, amount: 0)
    patcher = mp.ModelPatcherDynamic(model, load_device=cuda, offload_device=cpu)
    if not live:
        model.dynamic_vbars[cuda] = _FakeVBAR(4)
    baseline = {}
    try:
        for cycle in range(3):
            if live:
                mm.load_models_gpu([patcher])
            vbar = model.dynamic_vbars[cuda]
            if not live and cycle:
                vbar.reload()
            for mode in ("m1", "mtp3"):
                counters.reset()
                tokens = bench._generate(model, prompt, mode, 12, dtype)
                assert len(tokens) == 12
                assert tokens == baseline.setdefault(mode, tokens)
                assert counters.whole_graph_captures == counters.whole_graph_replays == 0
                assert ple.gpu_cache is None
                if mode == "mtp3":
                    assert counters.mtp_steps > 0
                if live and mode == "m1":
                    assert counters.graph_block_captures > 0
                    assert counters.graph_block_replays > 0
            if cycle == 2:
                break
            if not live:
                for start in (0, 4):
                    group = tuple(range(start, start + 4))
                    pages = {start // 2, start // 2 + 1}
                    if group not in model.model._block_graphs:
                        model.model._block_graphs[group] = {"graph": _FakeGraph(), "vbar_pages": {id(vbar): (vbar, pages)}}
            before = vbar.loaded_size()
            assert before >= 2 * _VBAR_PAGE_SIZE
            result = bench._run_video_model_step(video, steps=1)
            assert result["video_path"] == "full_apply_model"
            assert ple.gpu_cache is None
            if live:
                assert bench._vbar_bytes(video) > 0
            # Force the same pressure on cards with enough space for both models.
            target = before // 2 if cycle == 0 else 0
            if vbar.loaded_size() > target:
                patcher.partially_unload(cpu, vbar.loaded_size() - target)
            if cycle == 0:
                assert 0 < vbar.loaded_size() < before
                if not live:
                    assert list(model.model._block_graphs) == [tuple(range(4))]
            else:
                assert vbar.loaded_size() == 0
                assert not model.model._block_graphs
            video.unpatch_model(cpu, unpatch_weights=True)
    finally:
        model.invalidate_cuda_graphs()
        patcher.unpatch_model(cpu, unpatch_weights=True)
    assert patcher.loaded_size() == 0
    assert ple.gpu_cache is None


def test_commit_buffer_tree_alloc_and_copy():
    src = (
        torch.arange(6, dtype=torch.float32).view(2, 3),
        torch.ones(2, 2, dtype=torch.float32),
        [torch.full((3,), 1.5), torch.full((3,), -2.0)],
        torch.tensor([0.25, 0.75]),
    )
    dst = qwen4_mod._alloc_commit_buffers(src)
    assert dst[0].data_ptr() != src[0].data_ptr()
    assert dst[2][0].data_ptr() != src[2][0].data_ptr()
    qwen4_mod._copy_commit_buffers(dst, src)
    assert torch.equal(dst[0], src[0])
    assert torch.equal(dst[1], src[1])
    assert all(torch.equal(a, b) for a, b in zip(dst[2], src[2], strict=True))
    assert torch.equal(dst[3], src[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for capture stream reuse check")
def test_capture_stream_reused_across_graph_invalidation():
    cfg = _make_qwen4_cycle_config(num_hidden_layers=2, hidden_size=64, intermediate_size=128)
    target = qwen4_mod.Qwen4(cfg, torch.bfloat16, "cpu", ops=comfy_ops.manual_cast).model
    dev = torch.device("cuda:0")
    s1 = target._get_graph_capture_stream(dev)
    target.invalidate_cuda_graphs()
    assert len(target._graph_capture_streams) == 0
    alloc_before = torch.cuda.memory_allocated(dev)
    s2 = target._get_graph_capture_stream(dev)
    alloc_after = torch.cuda.memory_allocated(dev)
    assert s2 is s1
    assert alloc_after == alloc_before
    target.invalidate_cuda_graphs()
    assert len(target._graph_capture_streams) == 0
