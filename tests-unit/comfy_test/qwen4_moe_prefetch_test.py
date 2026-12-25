"""CPU unit tests for unified MoE CLOCK-slab (E=256/k=8 & E=512/k=10, asym_w4a8_int8)
and bounded-phase MoE L2 prefetch (Phase A spine, barrier, Phase B slab, Phase C prefetch_once)."""
from types import SimpleNamespace
import importlib.util
import json
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_prefetch as mp  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.text_encoders.qwen4 as qwen4  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402


def _make_asym_w4a8_moe_state(num_experts: int, out_features: int, in_features: int, *, convrot_groupsize: int = 256):
    """Build a valid asym_w4a8_int8 3D expert state dict matching Flash-Next checkpoint layout."""
    torch.manual_seed(1234 + num_experts + out_features)
    flat_w = torch.randn(num_experts * out_features, in_features, dtype=torch.bfloat16) * 0.1
    qt = QuantizedTensor.from_float(flat_w, "AsymW4A8Int8Layout", convrot_groupsize=convrot_groupsize)
    qdata = qt._qdata.view(num_experts, out_features, -1).contiguous()
    s_rel = qt._params.scale.view(num_experts, out_features, -1).contiguous()
    s_channel = qt._params.s_channel.view(num_experts, out_features).contiguous()
    codebook = qt._params.codebook.contiguous()
    conf = {
        "format": "asym_w4a8_int8",
        "group_size": qt._params.group_size,
        "convrot_groupsize": qt._params.convrot_groupsize,
        "num_experts": num_experts,
    }
    return {
        "weight": qdata,
        "weight_s_rel": s_rel,
        "weight_s_channel": s_channel,
        "weight_codebook": codebook,
        "comfy_quant": torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8),
    }


def test_qwen4_suffix_draft_removed():
    assert importlib.util.find_spec("comfy.text_encoders.qwen4_suffix_draft") is None
    assert not hasattr(qwen4, "Qwen4SuffixDrafter")


@pytest.mark.parametrize("num_experts,top_k,capacity", [(256, 8, 16), (512, 10, 24)])
def test_clock_slab_and_general_routing_for_qwen4_256_and_flash_next_512(num_experts, top_k, capacity):
    """PerExpertClockSlabCache + device_route_compact_general handle both E=256/k=8 and E=512/k=10."""
    host_a = torch.arange(num_experts * 4, dtype=torch.int32).view(num_experts, 4)
    host_b = torch.arange(num_experts * 2, dtype=torch.float32).view(num_experts, 2)
    slab = qwen4.PerExpertClockSlabCache((host_a, host_b), torch.device("cpu"), capacity)
    assert slab.num_experts == num_experts
    assert slab.routes.shape[0] == 2 * num_experts + 1
    assert slab.slot_ids.shape[0] == num_experts

    counters = qwen4.Qwen4ExecutionCounters()
    eids = list(range(num_experts - top_k, num_experts))
    slots = slab.resolve(eids, counters)
    assert counters.expert_slab_misses == top_k
    assert counters.expert_slab_hits == 0
    for eid in eids:
        slot = slots[eid]
        assert 0 <= slot < capacity
        assert torch.equal(slab.slabs[0][slot], host_a[eid])
        assert torch.equal(slab.slabs[1][slot], host_b[eid])

    # Second resolve hits 100% resident slots.
    slab.resolve(eids, counters)
    assert counters.expert_slab_hits == top_k

    # General compact routing handles both E=256/k=8 and E=512/k=10.
    m = 3
    logits = torch.randn(m, num_experts)
    topk_vals, topk_idx = torch.topk(logits, k=top_k, dim=-1)
    tier_slot = torch.arange(num_experts, dtype=torch.int32)
    weights, offsets, expert_ids, gather_tok, tok_row = qwen4.device_route_compact_general(
        topk_vals, topk_idx.to(torch.int32), tier_slot, num_experts, min(num_experts, m * top_k), 0,
    )
    assert weights.shape == (m, top_k)
    assert tok_row.shape == (m, top_k)
    assert int(offsets[-1].item()) == m * top_k
    assert gather_tok.shape == (m * top_k,)


def test_flash_next_e512_top10_asym_w4a8_clock_slab_parity(monkeypatch):
    """Flash-Next geometry (E=512, top_k=10, asym_w4a8_int8 with convrot_groupsize=256/64) loads into
    PerExpertClockSlabCache and matches eager MoEExperts.expert_linear."""
    num_experts, top_k, hidden, inter = 512, 10, 256, 64
    cfg = qwen4.Qwen4Config(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        num_hidden_layers=2,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_idx=-1,
        expert_slab_max_slots=32,
        layer_types=["linear_attention", "full_attention"],
    )
    ops = comfy.ops.mixed_precision_ops()
    moe = qwen4.Qwen4SparseMoe(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    gu_sd = _make_asym_w4a8_moe_state(num_experts, 2 * inter, hidden, convrot_groupsize=256)
    dn_sd = _make_asym_w4a8_moe_state(num_experts, hidden, inter, convrot_groupsize=64)
    sd = {f"gate_up_proj.{k}": v for k, v in gu_sd.items()}
    sd.update({f"down_proj.{k}": v for k, v in dn_sd.items()})
    moe.experts.load_state_dict(sd, strict=False)

    assert moe.experts.gate_up_proj.is_grouped_int8_bank()
    assert moe.experts.down_proj.is_grouped_int8_bank()
    assert moe.experts.capacity == 32
    assert moe.experts.gate_up_proj._comfy_host_only is True
    assert moe.experts.get_tier_slot(torch.device("cpu")).shape == (num_experts,)
    count, size = moe.experts.slab_spec()
    assert count == num_experts and size > 0

    counters = qwen4.Qwen4ExecutionCounters()
    moe._exec_counters = counters
    x = torch.randn(2, hidden, dtype=torch.bfloat16)
    logits = torch.randn(2, num_experts, dtype=torch.bfloat16)
    probs = torch.softmax(logits.float(), dim=-1)
    topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x.dtype)

    out_slab = moe._eager_slab(x, topk_idx, topk_w)
    out_ref = moe.experts(x, topk_idx, topk_w)
    assert torch.allclose(out_slab, out_ref, atol=1e-2, rtol=1e-2)
    assert counters.expert_slab_misses > 0
    assert moe.experts.slab is not None and moe.experts.slab.num_experts == num_experts

    # Slab reset & release_slab_storage MUST retire in-flight prefetch ring!
    retires = []
    monkeypatch.setattr(mp, "invalidate_prefetch_ring", lambda dev=None, retire=True: retires.append((str(dev), retire)))
    moe.experts.slab.reset()
    assert len(retires) == 1 and retires[0][1] is True
    assert all(s == -1 for s in moe.experts.slab.slots)
    assert moe.experts.release_slab_storage() == 1
    assert len(retires) == 2 and retires[1][1] is True
    assert moe.experts.slab is None

    # _auto_expert_slabs() auto-enables CLOCK slabs for grouped-int8 (asym_w4a8_int8)
    # when total model bytes exceed available VRAM without requiring manual expert_slab_* options!
    moe_auto = qwen4.Qwen4SparseMoe(
        qwen4.Qwen4Config(
            hidden_size=hidden, moe_intermediate_size=inter, shared_expert_intermediate_size=inter,
            num_hidden_layers=1, num_experts=num_experts, num_experts_per_tok=top_k,
            hc_count=4, hc_lowrank=16, ple_layer_idx=-1, layer_types=["linear_attention"],
        ),
        device="cpu", dtype=torch.bfloat16, ops=ops,
    )
    moe_auto.experts.load_state_dict(sd, strict=False)
    assert moe_auto.experts.capacity == 0 and moe_auto.experts.gate_up_proj._comfy_host_only is False
    fake_transformer = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=moe_auto)]))
    _, expert_size = moe_auto.experts.slab_spec()
    monkeypatch.setattr(qwen4, "_slab_available_memory", lambda dev: expert_size * 16)
    monkeypatch.setattr(qwen4.comfy.model_management, "module_size", lambda m, exclude_host_only=False: num_experts * expert_size)
    qwen4._auto_expert_slabs(fake_transformer, None, device=torch.device("cpu"))
    assert moe_auto.experts.capacity == 16
    assert moe_auto.experts.gate_up_proj._comfy_host_only is True

    # _auto_expert_slabs() also auto-converts & enables CLOCK slabs for raw ComfyUI NVFP4
    # expert checkpoints (quant_format=="nvfp4" before nvfp4_bank is populated)!
    converted = []
    fake_gu = SimpleNamespace(
        dyn_bank=None, nvfp4_bank=None, quant_format="nvfp4",
        weight=torch.zeros((16, 8, 8), dtype=torch.uint8),
        _nvfp4_block_scale=torch.zeros((16, 8, 1), dtype=torch.uint8),
        _nvfp4_global_scale=torch.ones((16,), dtype=torch.float32),
        is_grouped_int8_bank=lambda: False,
        convert_to_nvfp4_linear_bank=lambda device="cpu": converted.append(("gu", device)),
        keep_experts_on_host=lambda: converted.append("gu_host"),
    )
    fake_dn = SimpleNamespace(
        dyn_bank=None, nvfp4_bank=None, quant_format="nvfp4",
        weight=torch.zeros((16, 8, 8), dtype=torch.uint8),
        _nvfp4_block_scale=torch.zeros((16, 8, 1), dtype=torch.uint8),
        _nvfp4_global_scale=torch.ones((16,), dtype=torch.float32),
        is_grouped_int8_bank=lambda: False,
        convert_to_nvfp4_linear_bank=lambda device="cpu": converted.append(("dn", device)),
        keep_experts_on_host=lambda: converted.append("dn_host"),
    )
    fake_nvfp4_experts = SimpleNamespace(
        tier_slots=None, capacity=0, num_experts=16,
        gate_up_proj=fake_gu, down_proj=fake_dn,
        slab_spec=lambda: (16, 1024),
        enable_slab=lambda slots: setattr(fake_nvfp4_experts, "capacity", slots),
    )
    fake_nvfp4_tf = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(experts=fake_nvfp4_experts))]))
    monkeypatch.setattr(qwen4, "_slab_available_memory", lambda dev: 1024 * 6)
    monkeypatch.setattr(qwen4.comfy.model_management, "module_size", lambda m, exclude_host_only=False: 1024 * 16)
    qwen4._auto_expert_slabs(fake_nvfp4_tf, None, device=torch.device("cpu"))
    assert converted == [("gu", "cpu"), ("dn", "cpu")]
    assert fake_nvfp4_experts.capacity == 6


def test_bounded_phase_moe_prefetch_modes_barrier_and_invalidation(monkeypatch):
    """Bounded-phase MoE: COMFY_MOE_PREFETCH_MODE (off/tail/spine_tail), Phase A spine
    excludes routed experts, prefetch_ring_end barrier before Phase B slab, Phase C prefetch_once
    targets next block's resident spine only, and invalidation boundaries retire the ring."""
    cfg = qwen4.Qwen4Config(
        hidden_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=16,
        num_experts_per_tok=4,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_idx=-1,
        layer_types=["linear_attention", "full_attention"],
    )
    ops = comfy.ops.mixed_precision_ops()
    model = qwen4.Qwen4Transformer(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "in_features") and hasattr(mod, "out_features") and getattr(mod, "weight", None) is None:
                if hasattr(mod, "num_experts"):
                    mod.weight = torch.nn.Parameter(torch.zeros(mod.num_experts, mod.out_features, mod.in_features, dtype=torch.bfloat16), requires_grad=False)
                else:
                    mod.weight = torch.nn.Parameter(torch.zeros(mod.out_features, mod.in_features, dtype=torch.bfloat16), requires_grad=False)
            if hasattr(mod, "comfy_cast_weights"):
                mod.comfy_cast_weights = False
    counters = qwen4.attach_qwen4_execution_counters(model)

    # Mark routed experts host-only AND mark one spine module paged-out (_v with _v_signature=None).
    model.layers[0].mlp.experts._comfy_host_only = True
    model.layers[1].mlp.experts._comfy_host_only = True
    paged_mod = model.layers[1].self_attn.o_proj
    paged_mod._v = "vbar_slot"
    paged_mod._v_weight = paged_mod.weight.data
    paged_mod._v_signature = None  # Paged out!

    spine0 = model.layers[0].spine_prefetch_modules()
    assert model.layers[0].mlp.experts not in spine0
    assert model.layers[0].mlp.gate in spine0
    assert model.layers[0].mlp.shared_expert in spine0

    # collect_resident_module_regions excludes paged-out (_v_signature=None) and host-only weights.
    regs1 = mp.collect_resident_module_regions(model.layers[1].spine_prefetch_modules(), torch.device("cpu"))
    paged_ptr = paged_mod.weight.data_ptr()
    expert_ptr = model.layers[1].mlp.experts.gate_up_proj.weight.data_ptr()
    addrs1 = {a for a, _, _ in regs1}
    assert paged_ptr not in addrs1
    assert expert_ptr not in addrs1
    assert len(regs1) > 0

    # Default COMFY_MOE_PREFETCH_MODE is "off" (opt-in "tail" / "spine_tail"); invalid env raises ValueError.
    monkeypatch.delenv("COMFY_MOE_PREFETCH_MODE", raising=False)
    assert qwen4.resolve_moe_prefetch_mode() == "off"
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "bad_mode")
    with pytest.raises(ValueError, match="COMFY_MOE_PREFETCH_MODE"):
        qwen4.resolve_moe_prefetch_mode()

    # Trace exact Phase A -> graph -> barrier(real prefetch_ring_end!) -> Phase B (slab/post_graph) -> Phase C (prefetch_once)!
    # Do NOT mock prefetch_ring_end — verify REAL prefetch_ring_end retires standalone one-shots even when ACTIVE_PREFETCH_RING is None!
    trace = []
    monkeypatch.setattr(mp, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(mp, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(mp.ck, "prefetch_ring_once", lambda desc, count, max_b, chunk_b, dev: trace.append(("prefetch_once", int(count), int(max_b))), raising=False)
    monkeypatch.setattr(mp.ck, "disable_prefetch_ring", lambda dev, sync=False: trace.append(("disable", str(dev), sync)), raising=False)
    monkeypatch.setattr(mp.ck, "retire_prefetch_ring", lambda dev, sync=True: trace.append(("retire", str(dev), sync)), raising=False)
    monkeypatch.setattr(mp, "prefetch_ring_lookahead", lambda dev: (44 << 20, 10 << 20))

    fake_slab = SimpleNamespace(
        capacity=8,
        device=torch.device("cpu"),
        _dst_views=[],
        _src_views=[],
        read_routes=lambda ids, offsets, hot: (trace.append("slab_read_routes") or [0, 1], None),
        remap=lambda ids, routes, hot, c: trace.append("slab_remap"),
    )
    model.layers[0].mlp.experts.slab = fake_slab
    entry = {
        "layer_idx": 0,
        "group_key": 0,
        "buf_out": torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16),
        "graph": SimpleNamespace(replay=lambda: trace.append("spine_graph_replay")),
        "post_graph": SimpleNamespace(replay=lambda: trace.append("post_graph_replay")),
        "slab_inputs": ((None, None, None, None, None, None, 0), None),
        "storage_generation": (),
        "routing_refs": (),
        "updates": (),
    }
    monkeypatch.setattr(model, "_storage_current", lambda e: True)

    # 1. spine_tail mode: Phase A -> spine_graph -> REAL barrier disable(sync=False) -> Phase B (slab_read_routes, slab_remap) -> Phase C (BEFORE post_graph!) -> post_graph!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "spine_tail")
    trace.clear()
    counters.reset()
    model._replay_slab(entry)
    assert trace[0][0] == "prefetch_once"  # Phase A
    assert trace[1] == "spine_graph_replay"
    assert trace[2] == ("disable", "cpu", False)  # REAL prefetch_ring_end barrier BEFORE routed experts!
    assert trace[3] == "slab_read_routes"
    assert trace[4] == "slab_remap"
    # Phase C launches directly from pre-staged immutable disjoint slice BEFORE post_graph.replay()!
    assert trace[5][0] == "prefetch_once"  # Phase C (next block spine, overlaps post_graph)
    assert trace[6] == "post_graph_replay"
    assert torch.device("cpu") in mp.ACTIVE_ONESHOT_DEVICES
    assert counters.moe_prefetch_spine_launches == 1
    assert counters.moe_prefetch_tail_launches == 1

    # Submit one-shot -> async prefetch_ring_end(dev) -> global invalidate(device=None, retire=True)
    # MUST keep dev tracked across async end() until host-synchronized retire=True completes,
    # while suppressing redundant back-to-back async prefetch_ring_end() calls!
    assert mp.prefetch_ring_end(torch.device("cpu")) is True
    assert mp.prefetch_ring_end(torch.device("cpu")) is False
    assert torch.device("cpu") in mp.ACTIVE_ONESHOT_DEVICES
    trace.clear()
    mp.invalidate_prefetch_ring(device=None, retire=True)
    assert ("disable", "cpu", True) in trace
    assert torch.device("cpu") not in mp.ACTIVE_ONESHOT_DEVICES

    # 2. tail mode: launches Phase A on layer 0 ONLY (skips Phase A on layer > 0) and runs Phase C before post_graph!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "tail")
    trace.clear()
    counters.reset()
    model._replay_slab(entry)
    assert trace[0][0] == "prefetch_once"  # Phase A on layer 0 only
    assert trace[1] == "spine_graph_replay"
    assert trace[2] == ("disable", "cpu", False)
    assert trace[3] == "slab_read_routes"
    assert trace[4] == "slab_remap"
    assert trace[5][0] == "prefetch_once"  # Phase C before post_graph
    assert trace[6] == "post_graph_replay"
    assert counters.moe_prefetch_spine_launches == 1
    assert counters.moe_prefetch_tail_launches == 1
    mp.invalidate_prefetch_ring(device=None, retire=True)

    # 3. off mode: zero prefetch_once launches!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "off")
    trace.clear()
    counters.reset()
    model._replay_slab(entry)
    assert not any(isinstance(t, tuple) and t[0] == "prefetch_once" for t in trace)
    assert counters.moe_prefetch_spine_launches == 0
    assert counters.moe_prefetch_tail_launches == 0

    # 4. COMFY_PREFETCH_RING_LOOKAHEAD_MIB="0" disables MoE prefetch_once instead of passing max_bytes=0 (unlimited).
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "spine_tail")
    monkeypatch.setenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", "0")
    trace.clear()
    counters.reset()
    model._replay_slab(entry)
    assert not any(isinstance(t, tuple) and t[0] == "prefetch_once" for t in trace)
    assert counters.moe_prefetch_spine_launches == 0 and counters.moe_prefetch_tail_launches == 0
    monkeypatch.delenv("COMFY_PREFETCH_RING_LOOKAHEAD_MIB", raising=False)

    # 5. Invalidation boundaries retire the ring!
    retires = []
    monkeypatch.setattr(mp, "invalidate_prefetch_ring", lambda dev=None, retire=True: retires.append(retire))
    model._block_graphs[0] = {"graph": SimpleNamespace(reset=lambda: None)}
    model._invalidate_block_graph(0)
    model.invalidate_vbar_cuda_graphs()
    model.invalidate_cuda_graphs()
    assert len(retires) >= 3 and all(retires)

    # 6. Combined observability snapshot includes Qwen4 counters + graph_stats + prefetch_ring_stats.
    snap = counters.snapshot_with_prefetch(include_kitchen=False)
    assert set(snap.keys()) == {"qwen4", "moe_prefetch_mode", "graph_stats", "prefetch_ring_stats"}
    assert "oneshots" in snap["prefetch_ring_stats"]
    assert "streaming_vbars_suppressed" in snap["qwen4"]


def test_moe_prefetch_hardening_regressions(monkeypatch):
    """Prefetch ring & MoE hardening regressions: double-buffered one-shot retire-before-overwrite, VBAR
    page-flag & CombinedLinear residency validation, lock hierarchy (_exec_lock before
    PREFETCH_RING_LOCK), capture check before availability probe, mixed-tier CLOCK-slab sizing."""
    import contextlib
    import threading
    import comfy.model_patcher as mp_mod

    # --- Double-buffered oneshot_dev[0/1] + retire BEFORE overwriting inactive buffer ---
    dev = torch.device("cuda", 0)
    ev_log = []

    class FakeEv:
        def __init__(self, idx):
            self.idx = idx

        def synchronize(self):
            ev_log.append(("ev_sync", self.idx))

        def record(self, stream):
            ev_log.append(("ev_record", self.idx))

    fake_pool = {
        "oneshot_dev": [torch.zeros((8, 3), dtype=torch.int64), torch.zeros((8, 3), dtype=torch.int64)],
        "oneshot_host": torch.zeros((2, 8, 3), dtype=torch.int64),
        "oneshot_copied": [FakeEv(0), FakeEv(1)],
        "oneshot_parity": 0,
        "capacity": 8,
    }
    monkeypatch.setattr(mp, "_PREFETCH_RING_POOLS", {dev: fake_pool})
    monkeypatch.setattr(mp, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(mp, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mp.torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(mp.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mp.torch.cuda, "current_stream", lambda d=None: SimpleNamespace(cuda_stream=1))
    monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(mp.ck, "retire_prefetch_ring", lambda d, sync=True: ev_log.append(("retire", sync)), raising=False)
    monkeypatch.setattr(mp.ck, "disable_prefetch_ring", lambda d, sync=False: ev_log.append(("disable", str(d), sync)), raising=False)
    monkeypatch.setattr(
        mp.ck, "prefetch_ring_once",
        lambda desc, count, max_b, chunk_b, d: ev_log.append(("once", desc.data_ptr(), int(count))),
        raising=False,
    )

    ptr0 = fake_pool["oneshot_dev"][0].data_ptr()
    ptr1 = fake_pool["oneshot_dev"][1].data_ptr()
    assert mp.prefetch_once_regions([(0x10000, 256, 1)], dev, max_bytes=1024) is True
    assert ev_log[-1] == ("once", ptr1, 1)
    assert dev in mp.ACTIVE_ONESHOT_DEVICES

    # Second consecutive layer MUST retire prior issuer BEFORE copying into inactive buffer ptr0!
    ev_log.clear()
    assert mp.prefetch_once_regions([(0x20000, 512, 1)], dev, max_bytes=1024) is True
    retire_i = ev_log.index(("retire", False))
    record_i = ev_log.index(("ev_record", 0))
    once_i = next(i for i, e in enumerate(ev_log) if e[0] == "once")
    assert retire_i < record_i < once_i
    assert ev_log[once_i] == ("once", ptr0, 1)
    assert fake_pool["oneshot_dev"][1][0, 0].item() == 0x10000  # buffer 1 untouched!
    assert fake_pool["oneshot_dev"][0][0, 0].item() == 0x20000  # buffer 0 updated!
    mp.ACTIVE_ONESHOT_DEVICES.clear()

    # --- Capture check on target device runs BEFORE prefetch_ring_is_available probe ---
    probe_called = []
    monkeypatch.setattr(mp.torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: probe_called.append(d) or True, raising=False)
    assert mp.prefetch_once_regions([(0x10000, 256, 1)], dev, max_bytes=1024) is False
    assert mp.prefetch_once_modules([], dev, max_bytes=1024) is False
    assert probe_called == []

    # --- VBAR page-flag residency check rejects evicted pages even if _v_signature is non-None ---
    fake_vbar = SimpleNamespace(base_addr=0x1000000, get_residency=lambda: [0, 1], loaded_size=lambda: 32 << 20)
    evicted_mod = torch.nn.Linear(16, 16, bias=False)
    evicted_mod._v = (fake_vbar, 0x1000000, 4096)  # page 0 -> residency=0 (evicted!)
    evicted_mod._v_weight = evicted_mod.weight.data
    evicted_mod._v_signature = "stale_sig"
    resident_mod = torch.nn.Linear(16, 16, bias=False)
    resident_mod._v = (fake_vbar, 0x1000000 + (32 << 20), 4096)  # page 1 -> residency=1 (resident!)
    resident_mod._v_weight = resident_mod.weight.data
    resident_mod._v_signature = "live_sig"
    regs = mp.collect_resident_module_regions([evicted_mod, resident_mod], torch.device("cpu"))
    addrs = {a for a, _, _ in regs}
    assert evicted_mod.weight.data_ptr() not in addrs
    assert resident_mod.weight.data_ptr() in addrs

    # CombinedLinear with one evicted member is also rejected.
    comb = comfy.ops.CombinedLinear([evicted_mod, resident_mod])
    comb._v_weight = torch.zeros(32, 16)
    regs_comb = mp.collect_resident_module_regions([comb], torch.device("cpu"))
    assert comb._v_weight.data_ptr() not in {a for a, _, _ in regs_comb}

    # --- Mixed-tier Dyn2TierExpertBank (255 hot + 1 cold, multi-token) route/slot staging ---
    cold_host = (torch.zeros((1, 4), dtype=torch.int32),)
    slab = qwen4.PerExpertClockSlabCache(cold_host, torch.device("cpu"), 1, total_experts=256)
    assert slab.cold_experts == 1 and slab.num_experts == 256
    assert slab.routes.shape[0] == 513 and slab.slot_ids.shape[0] == 256
    # Simulate 255 hot + 1 cold with 8 hot groups + 1 cold group (total 9 groups, 10 offsets).
    ids = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 0], dtype=torch.int32)
    offsets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.int32)
    routes, bounds = slab.read_routes(ids, offsets, hot=8)
    assert list(routes) == [0]
    slab.remap(ids, routes, 8, None)
    assert int(ids[8].item()) == 0

    # --- Strict single lock order (_exec_lock BEFORE PREFETCH_RING_LOCK) in partially_unload ---
    lock_order = []

    class TrackingLock:
        def __init__(self, name):
            self.name = name
            self._lock = threading.RLock()

        def __enter__(self):
            self._lock.acquire()
            lock_order.append(("acquire", self.name))

        def __exit__(self, *a):
            lock_order.append(("release", self.name))
            self._lock.release()

    exec_lock = TrackingLock("exec_lock")
    ring_lock = TrackingLock("ring_lock")
    monkeypatch.setattr(mp, "PREFETCH_RING_LOCK", ring_lock)
    monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: False, raising=False)

    class FakeQwen4Model:
        _exec_lock = exec_lock

        def invalidate_vbar_cuda_graphs(self, vbar, bytes_to_free=0):
            with self._exec_lock:
                mp.invalidate_prefetch_ring(retire=True)
            return 1

    fake_vbar2 = SimpleNamespace(loaded_size=lambda: 8192, free_memory=lambda n: n)
    patcher = object.__new__(mp_mod.ModelPatcherDynamic)
    patcher.load_device = dev
    patcher.model = FakeQwen4Model()
    patcher._vbar_get = lambda create=False: fake_vbar2
    patcher.restore_loaded_backups = lambda: 0
    assert patcher.partially_unload(None, 4096) == 4096
    # First acquired lock MUST be exec_lock, strictly BEFORE ring_lock!
    assert lock_order[0] == ("acquire", "exec_lock")
    first_ring = next(i for i, e in enumerate(lock_order) if e == ("acquire", "ring_lock"))
    first_exec_rel = next(i for i, e in enumerate(lock_order) if e == ("release", "exec_lock"))
    assert 0 < first_ring < first_exec_rel


def test_staged_prefetch_once_table_disjoint_and_invalidation(monkeypatch):
    """Pre-staged immutable per-block descriptor table packs all blocks into disjoint
    device slices ONCE per stable generation -> ZERO H2D copies, ZERO Event.synchronize(), ZERO
    residency walks, and ZERO per-layer retire across steady-state decode steps; immediately
    invalidates and rebuilds (flipping double-buffer parity) on GRAPH_MUTATION_GENERATION bump,
    and blocks launches inside graph_capture_scope(dev)."""
    import contextlib

    dev = torch.device("cuda", 0)
    ev_log = []
    launches = []

    class FakeEv:
        def __init__(self, idx):
            self.idx = idx

        def synchronize(self):
            ev_log.append(("ev_sync", self.idx))

        def record(self, stream):
            ev_log.append(("ev_record", self.idx))

    staged_dev = [torch.zeros((32, 3), dtype=torch.int64), torch.zeros((32, 3), dtype=torch.int64)]
    fake_pool = {
        "staged_dev": staged_dev,
        "staged_host": torch.zeros((2, 32, 3), dtype=torch.int64),
        "staged_copied": [FakeEv(0), FakeEv(1)],
        "staged_parity": 0,
        "capacity": 32,
    }

    monkeypatch.setattr(mp, "_PREFETCH_RING_POOLS", {dev: fake_pool})
    monkeypatch.setattr(mp, "_STAGED_ONESHOT_POOL_OWNER", {})
    monkeypatch.setattr(mp, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(mp, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp, "ACTIVE_GRAPH_CAPTURE_DEVICES", {})
    monkeypatch.setattr(mp.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mp.torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(mp.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mp.torch.cuda, "current_stream", lambda d=None: SimpleNamespace(cuda_stream=1))
    monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(mp.ck, "retire_prefetch_ring", lambda d, sync=True: ev_log.append(("retire", sync)), raising=False)
    monkeypatch.setattr(mp.ck, "disable_prefetch_ring", lambda d, sync=False: ev_log.append(("disable", str(d), sync)), raising=False)
    monkeypatch.setattr(
        mp.ck,
        "prefetch_ring_once",
        lambda desc, count, max_b, chunk_b, d: launches.append((desc.data_ptr(), int(count), int(max_b))),
        raising=False,
    )

    # Synthetic 3-block model with distinct resident regions per block.
    walk_calls = []
    block_regions = [
        [(0x10000, 256, 1), (0x11000, 512, 1)],
        [(0x20000, 1024, 1)],
        [(0x30000, 2048, 1), (0x31000, 256, 1), (0x32000, 128, 1)],
    ]
    monkeypatch.setattr(
        mp,
        "collect_resident_module_regions",
        lambda mods, d, seq_len=1: walk_calls.append(mods[0]) or list(block_regions[mods[0]]),
    )

    builds_before = mp.PREFETCH_RING_STATS["oneshot_table_builds"]
    table = mp.build_prefetch_once_table([[0], [1], [2]], dev, seq_len=1, max_bytes=44 << 20, lookahead_env="")
    assert table is not None
    assert table.region_count == 6
    assert mp.PREFETCH_RING_STATS["oneshot_table_builds"] == builds_before + 1
    assert len(walk_calls) == 3  # walked ONCE at build time
    assert fake_pool["staged_parity"] == 1  # ONE single H2D copy into parity=1
    assert ev_log == [("ev_sync", 1), ("ev_record", 1)]

    # Verify disjoint non-overlapping slices inside staged_dev[1].
    ptrs = [s[0].data_ptr() for s in table.slices]
    counts = [s[1] for s in table.slices]
    assert counts == [2, 1, 3]
    stride_bytes = 3 * 8
    assert ptrs[1] - ptrs[0] == 2 * stride_bytes
    assert ptrs[2] - ptrs[1] == 1 * stride_bytes

    # Steady-state multi-token decode: 10 tokens × 3 blocks = 30 launches with ZERO walks, ZERO copies,
    # ZERO Event.synchronize(), and ZERO per-layer retire!
    ev_log.clear()
    walk_calls.clear()
    for _ in range(10):
        for blk in range(3):
            assert mp.launch_prefetch_once_block(table, blk) is True
    assert len(launches) == 30
    assert walk_calls == []
    assert ev_log == []
    assert fake_pool["staged_parity"] == 1
    assert mp.PREFETCH_RING_STATS["oneshot_table_builds"] == builds_before + 1
    assert launches[0][0] == ptrs[0] and launches[1][0] == ptrs[1] and launches[2][0] == ptrs[2]

    # Capture window blocks launches (returns False) WITHOUT bumping PREFETCH_RING_GENERATION,
    # so the pre-staged table stays valid after capture exits when no VBAR mutation occurred!
    gen_before_cap = mp.PREFETCH_RING_GENERATION
    with mp.graph_capture_scope(dev):
        assert mp.launch_prefetch_once_block(table, 0) is False
    assert mp.PREFETCH_RING_GENERATION == gen_before_cap
    assert mp.launch_prefetch_once_block(table, 0) is True

    # GRAPH_MUTATION_GENERATION bump immediately invalidates table (returns None), and rebuild
    # flips double-buffer parity (1 -> 0) and stages cleanly!
    with mp.prefetch_ring_mutation_scope(dev, retire=True):
        pass
    assert mp.launch_prefetch_once_block(table, 1) is None

    table2 = mp.build_prefetch_once_table([[0], [1], [2]], dev, seq_len=1, max_bytes=44 << 20, lookahead_env="")
    assert table2 is not None
    assert table2.slices[0][0].data_ptr() == staged_dev[0].data_ptr()
    assert mp.launch_prefetch_once_block(table2, 1) is True

    # Multi-block capture+replay keeps tbl_builds == 1: capture-turn _replay_block(..., allow_prefetch=False)
    # skips building during capture; steady-state multi-block replay builds ONCE across all blocks & steps!
    cfg = qwen4.Qwen4Config(
        hidden_size=64, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        num_experts=4, num_experts_per_tok=2, hc_count=4, hc_lowrank=16, ple_layer_idx=-1,
        layer_types=["full_attention", "full_attention", "full_attention"],
    )
    m = qwen4.Qwen4Transformer(cfg, device="cpu", dtype=torch.bfloat16, ops=comfy.ops.mixed_precision_ops())
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "tail")
    monkeypatch.setattr(mp, "prefetch_ring_lookahead", lambda d: (80 << 20, 8 << 20))
    monkeypatch.setattr(mp, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp, "_ISSUER_USED_DEVICES", set())
    monkeypatch.setattr(m, "_storage_current", lambda e: True)
    monkeypatch.setattr(
        mp,
        "collect_resident_module_regions",
        lambda mods, d, seq_len=1: [(0x10000, 256, 1)],
    )
    builds_start = mp.PREFETCH_RING_STATS["oneshot_table_builds"]
    entries = [
        {
            "layer_idx": i,
            "group_key": i,
            "buf_out": torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16),
            "graph": SimpleNamespace(replay=lambda: None),
            "updates": (),
        }
        for i in range(3)
    ]
    # Token 1: 3 block captures + capture-turn replays (allow_prefetch=False) -> 0 table builds!
    for e in entries:
        with mp.graph_capture_scope(torch.device("cpu")):
            pass
        assert m._replay_block(e, [], [], allow_prefetch=False) is True
    assert mp.PREFETCH_RING_STATS["oneshot_table_builds"] == builds_start

    # Tokens 2..4: steady-state replays across all 3 blocks -> exactly ONE table build total!
    for _ in range(3):
        for e in entries:
            assert m._replay_block(e, [], [], allow_prefetch=True) is True
    assert mp.PREFETCH_RING_STATS["oneshot_table_builds"] == builds_start + 1

    # Cross-stream completion dependency: build on stream A, first launch on stream B MUST call
    # stream_B.wait_event(table._h2d_done_event) strictly BEFORE native prefetch_once, and
    # subsequent launches on stream B skip redundant wait_event calls.
    cross_events = []

    class FakeStream:
        def __init__(self, sid):
            self.cuda_stream = sid

        def wait_event(self, ev):
            cross_events.append(("wait_event", self.cuda_stream, ev))

    stream_a = FakeStream(101)
    stream_b = FakeStream(202)
    cur_stream = [stream_a]
    monkeypatch.setattr(mp.torch.cuda, "current_stream", lambda d=None: cur_stream[0])
    monkeypatch.setattr(
        mp.ck,
        "prefetch_ring_once",
        lambda desc, count, max_b, chunk_b, d: cross_events.append(("once", cur_stream[0].cuda_stream)),
        raising=False,
    )
    tbl_cross = mp.build_prefetch_once_table([[0], [1]], dev, seq_len=1, max_bytes=44 << 20, lookahead_env="")
    assert tbl_cross is not None and tbl_cross._h2d_done_event is not None
    # Same stream A -> zero wait_event.
    assert mp.launch_prefetch_once_block(tbl_cross, 0) is True
    assert cross_events == [("once", 101)]
    # Switch to stream B -> wait_event on exact _h2d_done_event strictly BEFORE native prefetch_once!
    cross_events.clear()
    cur_stream[0] = stream_b
    assert mp.launch_prefetch_once_block(tbl_cross, 1) is True
    assert cross_events[0][0] == "wait_event" and cross_events[0][1] == 202
    assert cross_events[0][2] is tbl_cross._h2d_done_event
    assert cross_events[0][2].idx == fake_pool["staged_parity"]
    assert cross_events[1] == ("once", 202)
    # Second launch on stream B -> already waited, zero extra wait_event!
    cross_events.clear()
    assert mp.launch_prefetch_once_block(tbl_cross, 0) is True
    assert cross_events == [("once", 202)]

    # Fault-injection: when mocked native prefetch_once raises on first launch (after kernel launch
    # might have started), dev is ALREADY tracked in ACTIVE_ONESHOT_DEVICES and _ISSUER_USED_DEVICES
    # so _stop_prefetch_ring(device=dev, retire=True) ALWAYS invokes native retirement!
    for label in ("staged", "direct"):
        retire_calls = []
        monkeypatch.setattr(mp, "ACTIVE_ONESHOT_DEVICES", set())
        monkeypatch.setattr(mp, "_ENDED_ONESHOT_DEVICES", set())
        monkeypatch.setattr(mp, "_ISSUER_USED_DEVICES", set())
        monkeypatch.setattr(
            mp.ck, "disable_prefetch_ring",
            lambda d, sync=False: retire_calls.append(("disable", str(d), sync)),
            raising=False,
        )
        monkeypatch.setattr(
            mp.ck, "retire_prefetch_ring",
            lambda d, sync=True: retire_calls.append(("retire", str(d), sync)),
            raising=False,
        )

        def _boom(*a):
            raise RuntimeError("partial_launch_failure")

        monkeypatch.setattr(mp.ck, "prefetch_ring_once", _boom, raising=False)
        if label == "staged":
            tbl_fail = mp.build_prefetch_once_table([[0]], dev, seq_len=1, max_bytes=44 << 20, lookahead_env="")
            assert tbl_fail is not None
            with pytest.raises(RuntimeError, match="partial_launch_failure"):
                mp.launch_prefetch_once_block(tbl_fail, 0)
        else:
            fake_pool["oneshot_dev"] = [torch.zeros((32, 3), dtype=torch.int64), torch.zeros((32, 3), dtype=torch.int64)]
            fake_pool["oneshot_host"] = torch.zeros((2, 32, 3), dtype=torch.int64)
            fake_pool["oneshot_copied"] = [FakeEv(0), FakeEv(1)]
            fake_pool["oneshot_parity"] = 0
            with pytest.raises(RuntimeError, match="partial_launch_failure"):
                mp.prefetch_once_modules([[0]], dev, max_bytes=44 << 20)
        assert dev in mp.ACTIVE_ONESHOT_DEVICES
        assert dev in mp._ISSUER_USED_DEVICES
        mp._stop_prefetch_ring(device=dev, retire=True)
        assert retire_calls == [("disable", "cuda:0", True)]
        assert dev not in mp.ACTIVE_ONESHOT_DEVICES
        assert dev not in mp._ISSUER_USED_DEVICES

    # Capture-turn replay rejection: if _replay_block(..., allow_prefetch=False) returns False right
    # after CUDA graph capture, _run_block_group_with_cuda_graph invalidates group_key, does NOT
    # increment graph_block_captures, increments graph_block_eager_fallbacks, and returns None.
    class _FakeBlock(torch.nn.Module):
        layer_type = "linear_attention"
        has_ple = False

        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()

        def forward(self, hc, **kw):
            return hc, None

    m_cap = qwen4.Qwen4Transformer(cfg, device="cpu", dtype=torch.bfloat16, ops=comfy.ops.mixed_precision_ops())
    m_cap.layers[0] = _FakeBlock()
    cap_counters = qwen4.Qwen4ExecutionCounters()
    shared = {
        "static_hc": [
            torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16),
            torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16),
        ],
        "static_freqs": None,
        "taps": {},
        "commit_buffers": {},
        "decode": {},
        "positions": None,
        "arange": {},
        "ple": None,
        "padded": None,
    }
    full_sig = ("sig", 0, "sk", ())
    m_cap._block_graph_warmed[(0,)] = full_sig
    cap_stream = SimpleNamespace(wait_stream=lambda s: None)
    monkeypatch.setattr(m_cap, "_get_graph_capture_stream", lambda d: cap_stream)
    monkeypatch.setattr(m_cap, "_get_graph_pool", lambda d: None)
    monkeypatch.setattr(m_cap, "_group_kv_fast_key", lambda *a: None)
    monkeypatch.setattr(qwen4, "_ensure_aimdo_capture_headroom", lambda d, b: (True, False))
    monkeypatch.setattr(qwen4.torch.cuda, "current_stream", lambda d=None: SimpleNamespace(wait_stream=lambda s: None))
    class _FakeGraph:
        def reset(self):
            pass

    monkeypatch.setattr(qwen4.torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(qwen4.torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(qwen4.torch.cuda, "graph", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(m_cap, "_replay_block", lambda *a, **kw: False)
    inv_keys = []
    orig_inv = m_cap._invalidate_block_graph
    monkeypatch.setattr(m_cap, "_invalidate_block_graph", lambda gk, **kw: inv_keys.append(gk) or orig_inv(gk, **kw))
    out = m_cap._run_block_group_with_cuda_graph(
        (0,), (0,), shared["static_hc"][0], [None], "sig", {}, cap_counters,
        g_idx=0, shared_key="sk", shared=shared, ple_state=None, gdn_commits=None,
    )
    assert out is None
    assert inv_keys == [(0,)]
    assert (0,) not in m_cap._block_graphs
    assert cap_counters.graph_block_captures == 0
    assert cap_counters.graph_block_eager_fallbacks == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_staged_prefetch_once_table_live_cuda_cross_stream(monkeypatch):
    """Live CUDA delayed-copy cross-stream test for StagedPrefetchOnceTable.

    Queues a real bounded GPU compute workload followed by async H2D descriptor staging on
    `copy_stream`, then immediately launches blocks 0 and 1 on a distinct `consumer_stream`
    without host-synchronizing `copy_stream` first. Verifies real `torch.cuda.Event`
    ordering (`_h2d_done_event`), `_waited_stream_ids` deduplication, exact descriptor
    visibility on `consumer_stream`, and clean `prefetch_ring_end` / `invalidate_prefetch_ring`
    retirement.
    """
    dev = torch.device("cuda", 0)
    had_pool = dev in mp._PREFETCH_RING_POOLS
    prev_owner = mp._STAGED_ONESHOT_POOL_OWNER.get(dev)
    real_kitchen = mp._prefetch_ring_is_available(dev)
    real_once = mp._resolve_prefetch_once_fn() if real_kitchen else None
    ring_mod = getattr(mp.ck, "prefetch_ring", None)
    self_credit = int(ring_mod.SELF_CREDIT) if ring_mod is not None else 1

    observed = []
    snap_bufs = []

    def _checked_prefetch_once(desc, count, max_bytes, chunk_bytes, target_dev):
        assert desc.is_cuda and desc.device == dev
        assert desc.dtype == torch.uint64
        assert int(count) == desc.shape[0]
        idx = len(observed)
        # Copy staged descriptor rows strictly on `consumer_stream` (ordered ONLY by `_h2d_done_event`).
        snap_bufs[idx].copy_(desc.view(torch.int64), non_blocking=True)
        observed.append((
            torch.cuda.current_stream(dev).cuda_stream,
            int(count),
            int(max_bytes),
            int(chunk_bytes),
        ))
        if real_once is not None:
            real_once(desc, count, max_bytes, chunk_bytes, target_dev)

    if not real_kitchen:
        monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(mp.ck, "prefetch_ring_once", _checked_prefetch_once, raising=False)

    table = None
    try:
        with torch.cuda.device(dev):
            mp.invalidate_prefetch_ring(dev, retire=True)
            pool = mp._ensure_prefetch_ring_pool(dev)
            assert pool is not None and "staged_dev" in pool

            # Pre-zero staging and snapshot buffers so any missing cross-stream wait observes zeros.
            for buf in pool["staged_dev"]:
                buf.zero_()
            snap_bufs.extend([
                torch.zeros((2, 3), dtype=torch.int64, device=dev),
                torch.zeros((1, 3), dtype=torch.int64, device=dev),
            ])

            # Real resident CUDA tensors (16-byte aligned pointers and sizes).
            t0 = torch.randn((64, 64), dtype=torch.float16, device=dev)
            t1 = torch.randn((32, 64), dtype=torch.float16, device=dev)
            t2 = torch.randn((128, 64), dtype=torch.float16, device=dev)
            expected_blk0 = [
                [int(t0.data_ptr()), int(t0.nbytes), self_credit],
                [int(t1.data_ptr()), int(t1.nbytes), self_credit],
            ]
            expected_blk1 = [
                [int(t2.data_ptr()), int(t2.nbytes), self_credit],
            ]

            # Warm up bounded GPU delay buffers ahead of time so cuBLAS init stays outside the race.
            delay_a = torch.randn((1024, 1024), dtype=torch.float32, device=dev)
            delay_b = torch.randn((1024, 1024), dtype=torch.float32, device=dev)
            delay_out = torch.empty((1024, 1024), dtype=torch.float32, device=dev)
            torch.matmul(delay_a, delay_b, out=delay_out)

            copy_stream = torch.cuda.Stream(device=dev)
            consumer_stream = torch.cuda.Stream(device=dev)
            default_sid = torch.cuda.default_stream(dev).cuda_stream
            assert len({default_sid, copy_stream.cuda_stream, consumer_stream.cuda_stream}) == 3
            torch.cuda.synchronize(dev)

            # Delay `copy_stream` on the GPU, then enqueue async H2D staging + event record.
            with torch.cuda.stream(copy_stream):
                for _ in range(16):
                    torch.matmul(delay_a, delay_b, out=delay_out)
                table = mp.build_prefetch_once_table(
                    [[t0, t1], [t2]],
                    dev,
                    seq_len=1,
                    max_bytes=1 << 20,
                    lookahead_env="",
                )

            assert table is not None
            assert table._h2d_done_event is not None
            assert isinstance(table._h2d_done_event, torch.cuda.Event)
            assert copy_stream.cuda_stream in table._waited_stream_ids
            assert consumer_stream.cuda_stream not in table._waited_stream_ids

            # Launch immediately on `consumer_stream` WITHOUT host-synchronizing `copy_stream`.
            with torch.cuda.stream(consumer_stream):
                assert mp.launch_prefetch_once_block(table, 0) is True
                assert consumer_stream.cuda_stream in table._waited_stream_ids
                waited_after_first = set(table._waited_stream_ids)

                assert mp.launch_prefetch_once_block(table, 1) is True
                assert table._waited_stream_ids == waited_after_first
                assert dev in mp.ACTIVE_ONESHOT_DEVICES

                assert mp.prefetch_ring_end(dev) is True
                assert mp.prefetch_ring_end(dev) is False
                assert dev in mp.ACTIVE_ONESHOT_DEVICES

            torch.cuda.synchronize(dev)

            assert observed == [
                (consumer_stream.cuda_stream, 2, 1 << 20, mp.PREFETCH_RING_CHUNK),
                (consumer_stream.cuda_stream, 1, 1 << 20, mp.PREFETCH_RING_CHUNK),
            ]
            assert snap_bufs[0].cpu().tolist() == expected_blk0
            assert snap_bufs[1].cpu().tolist() == expected_blk1

            mp.invalidate_prefetch_ring(dev, retire=True)
            torch.cuda.synchronize(dev)
            assert dev not in mp.ACTIVE_ONESHOT_DEVICES
            assert dev not in mp._ENDED_ONESHOT_DEVICES
            assert dev not in mp._ISSUER_USED_DEVICES
            assert mp.launch_prefetch_once_block(table, 0) is None
    finally:
        try:
            mp.invalidate_prefetch_ring(dev, retire=True)
        finally:
            torch.cuda.synchronize(dev)
            if prev_owner is None:
                if mp._STAGED_ONESHOT_POOL_OWNER.get(dev) is table:
                    mp._STAGED_ONESHOT_POOL_OWNER.pop(dev, None)
            else:
                mp._STAGED_ONESHOT_POOL_OWNER[dev] = prev_owner
            if not had_pool:
                mp._PREFETCH_RING_POOLS.pop(dev, None)


def _init_small_qwen4_model(
    num_layers: int = 6,
    *,
    ple_layer_idx: int = -1,
    layer_types: list[str] | None = None,
    w8a8_dense: bool = False,
) -> qwen4.Qwen4Transformer:
    """Build a small CPU Qwen4Transformer with optional PLE and Group-32 INT8 dense projections."""
    if layer_types is None:
        layer_types = ["linear_attention" if i % 2 == 0 else "full_attention" for i in range(num_layers)]
    cfg = qwen4.Qwen4Config(
        hidden_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_compress_ratio=4,
        indexer_budget=64,
        num_experts=8,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_idx=ple_layer_idx,
        ple_n_heads=2,
        ple_head_dim=16,
        ple_shard_sizes=[32],
        vocab_size=128,
        layer_types=layer_types,
    )
    ops = comfy.ops.mixed_precision_ops()
    model = qwen4.Qwen4Transformer(cfg, device="cpu", dtype=torch.bfloat16, ops=ops)
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "in_features") and hasattr(mod, "out_features") and getattr(mod, "weight", None) is None:
                if hasattr(mod, "num_experts"):
                    mod.weight = torch.nn.Parameter(
                        torch.zeros(mod.num_experts, mod.out_features, mod.in_features, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                else:
                    mod.weight = torch.nn.Parameter(
                        torch.zeros(mod.out_features, mod.in_features, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
            if hasattr(mod, "comfy_cast_weights"):
                mod.comfy_cast_weights = False
        if w8a8_dense:
            for layer in model.layers:
                dense_mods = []
                if layer.layer_type == "linear_attention":
                    dense_mods.extend((layer.linear_attn.in_proj_qkv, layer.linear_attn.in_proj_z, layer.linear_attn.out_proj))
                else:
                    dense_mods.extend((layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj))
                dense_mods.extend((
                    layer.mlp.shared_expert.gate_proj,
                    layer.mlp.shared_expert.up_proj,
                    layer.mlp.shared_expert.down_proj,
                ))
                for mod in dense_mods:
                    adp = comfy.ops.Dp4aInt8LinearAdapter.from_float_weight(mod.weight.data, group_size=32)
                    mod.set_g32_adapter(adp)
            if hasattr(model, "lm_head"):
                adp = comfy.ops.Dp4aInt8LinearAdapter.from_float_weight(model.lm_head.weight.data, group_size=32)
                model.lm_head.set_g32_adapter(adp)
    return model


def test_slab_and_grouped_layer_phase_c_ordering_multipass_and_g4_block_groups(monkeypatch):
    """Slab/group regressions:
    1) `_replay_slab` runs Phase C (`prefetch_once(i+1)`) strictly AFTER `slab.remap` and BEFORE `post_graph.replay()`.
    2) Multi-pass fallback (`len(routes) > slab.capacity`) keeps Phase C AFTER `_slab_graph_output(resolved=False)`.
    3) `tail` mode launches Phase A on layer 0 ONLY (skips Phase A on layers 1..N-1) and drops unconditional
       per-layer `prefetch_ring_end` on non-slab fast entries.
    4) `g=4` block groups store `layer_indices` and prefetch `layer_indices[-1] + 1` (4, not 1)."""
    import contextlib

    model = _init_small_qwen4_model(num_layers=6)
    trace = []
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "tail")
    monkeypatch.setattr(model, "_storage_current", lambda e: True)
    monkeypatch.setattr(
        model,
        "_moe_prefetch_spine_once",
        lambda idx, dev, seq_len, *, phase: (
            (False if (phase == "spine" and idx != 0) else (trace.append(("prefetch_once", idx, phase)) or True))
            if 0 <= idx < len(model.layers)
            else False
        ),
    )
    monkeypatch.setattr(mp, "prefetch_ring_end", lambda dev: trace.append(("ring_end", str(dev))) or True)

    def _make_slab_entry(layer_idx, routes):
        slab = SimpleNamespace(
            capacity=4,
            device=torch.device("cpu"),
            read_routes=lambda ids, offsets, hot: (trace.append(("read_routes", layer_idx)) or routes, None),
            remap=lambda ids, r, hot, c: trace.append(("remap", layer_idx)),
        )
        model.layers[layer_idx].mlp.experts.slab = slab
        return {
            "layer_idx": layer_idx,
            "layer_indices": (layer_idx,),
            "group_key": layer_idx,
            "buf_out": torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16),
            "graph": SimpleNamespace(replay=lambda: trace.append(("pre_graph", layer_idx))),
            "post_graph": SimpleNamespace(replay=lambda: trace.append(("post_graph", layer_idx))),
            "slab_inputs": ((None, None, None, None, None, None, 0), None),
            "deferred_moe": (torch.zeros(1, 1, 64, dtype=torch.bfloat16), torch.zeros(1, 1, 4, dtype=torch.bfloat16)),
            "storage_generation": (),
            "routing_refs": (),
            "updates": (),
        }

    # Layer 0: Phase A -> pre_graph -> ring_end -> read_routes -> remap -> Phase C(1) -> post_graph.
    trace.clear()
    model._replay_slab(_make_slab_entry(0, [0, 1]))
    assert trace == [
        ("prefetch_once", 0, "spine"),
        ("pre_graph", 0),
        ("ring_end", "cpu"),
        ("read_routes", 0),
        ("remap", 0),
        ("prefetch_once", 1, "tail"),
        ("post_graph", 0),
    ]

    # Layer 1 (real _moe_prefetch_spine_once in `tail` mode): skips Phase A, runs pre_graph -> ring_end -> read_routes -> remap -> Phase C(2) -> post_graph!
    monkeypatch.undo()
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "tail")
    monkeypatch.setattr(model, "_storage_current", lambda e: True)
    monkeypatch.setattr(mp, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(mp, "ACTIVE_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp, "_ENDED_ONESHOT_DEVICES", set())
    monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(mp, "prefetch_ring_lookahead", lambda d: (80 << 20, 8 << 20))
    launched_blocks = []
    orig_launch = mp.launch_prefetch_once_block

    def _track_launch(tbl, blk_idx):
        res = orig_launch(tbl, blk_idx)
        if res is True:
            launched_blocks.append(blk_idx)
            trace.append(("prefetch_once", blk_idx))
        return res

    monkeypatch.setattr(mp, "launch_prefetch_once_block", _track_launch)
    monkeypatch.setattr(mp.ck, "prefetch_ring_once", lambda *a: None, raising=False)
    monkeypatch.setattr(mp.ck, "disable_prefetch_ring", lambda d, sync=False: trace.append(("disable", sync)), raising=False)
    trace.clear()
    model._replay_slab(_make_slab_entry(1, [0, 1]))
    assert trace == [
        ("pre_graph", 1),
        ("read_routes", 1),
        ("remap", 1),
        ("prefetch_once", 2),
        ("post_graph", 1),
    ]
    assert launched_blocks == [2]  # No Phase A on layer 1!
    mp.invalidate_prefetch_ring(device=None, retire=True)

    # Multi-pass fallback (`len(routes) > slab.capacity`): Phase C stays AFTER `_slab_graph_output(resolved=False)`.
    trace.clear()
    launched_blocks.clear()
    monkeypatch.setattr(
        model.layers[2].mlp,
        "_slab_graph_output",
        lambda x, route, shared, hc, *, resolved: trace.append(("multipass_out", resolved)),
    )
    model._replay_slab(_make_slab_entry(2, [0, 1, 2, 3, 4]))  # 5 > capacity 4
    assert trace == [
        ("pre_graph", 2),
        ("read_routes", 2),
        ("multipass_out", False),
        ("prefetch_once", 3),
    ]
    mp.invalidate_prefetch_ring(device=None, retire=True)

    # g=4 block group: `_replay_fast_entry` & `_replay_block` use `layer_indices[-1] + 1 == 4` (NOT 1)
    # and issue ZERO per-layer `prefetch_ring_end` calls on non-slab fast entries!
    ring_end_calls = []
    monkeypatch.setattr(mp, "prefetch_ring_end", lambda d: ring_end_calls.append(str(d)) or True)
    trace.clear()
    launched_blocks.clear()
    g4_entry = {
        "layer_idx": 0,
        "layer_indices": (0, 1, 2, 3),
        "group_key": (0, 1, 2, 3),
        "buf_out": torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16),
        "graph": SimpleNamespace(replay=lambda: trace.append("g4_graph_replay")),
        "updates": (),
    }
    model._replay_fast_entry(g4_entry)
    assert trace == [("prefetch_once", 0), "g4_graph_replay", ("prefetch_once", 4)]
    assert launched_blocks == [0, 4]
    assert ring_end_calls == []  # Zero per-layer prefetch_ring_end on non-slab fast entry!

    trace.clear()
    launched_blocks.clear()
    assert model._replay_block(g4_entry, [], [], allow_prefetch=True) is True
    assert trace == [("prefetch_once", 0), "g4_graph_replay", ("prefetch_once", 4)]
    assert launched_blocks == [0, 4]
    assert ring_end_calls == []
    mp.invalidate_prefetch_ring(device=None, retire=True)

    # Verify `_run_block_group_with_cuda_graph` stores `"layer_indices": (0, 1, 2, 3)` on the captured entry.
    class _StubBlock(torch.nn.Module):
        layer_type = "linear_attention"
        has_ple = False

        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()

        def forward(self, hc, **kw):
            return hc, None

    m_cap = _init_small_qwen4_model(num_layers=4)
    for i in range(4):
        m_cap.layers[i] = _StubBlock()
    shared = {
        "static_hc": [torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16), torch.zeros(1, 1, 4, 64, dtype=torch.bfloat16)],
        "static_freqs": None,
        "taps": {},
        "commit_buffers": {},
        "decode": {},
        "positions": None,
        "arange": {},
        "ple": None,
        "padded": None,
    }
    grp = (0, 1, 2, 3)
    m_cap._block_graph_warmed[grp] = ("sig", 0, "sk", ())
    monkeypatch.setattr(m_cap, "_get_graph_capture_stream", lambda d: SimpleNamespace(wait_stream=lambda s: None))
    monkeypatch.setattr(m_cap, "_get_graph_pool", lambda d: None)
    monkeypatch.setattr(m_cap, "_group_kv_fast_key", lambda *a: None)
    monkeypatch.setattr(qwen4, "_ensure_aimdo_capture_headroom", lambda d, b: (True, False))
    monkeypatch.setattr(qwen4.torch.cuda, "current_stream", lambda d=None: SimpleNamespace(wait_stream=lambda s: None))
    monkeypatch.setattr(qwen4.torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None, reset=lambda: None))
    monkeypatch.setattr(qwen4.torch.cuda, "graph", lambda *a, **kw: contextlib.nullcontext())
    out = m_cap._run_block_group_with_cuda_graph(
        grp, grp, shared["static_hc"][0], [None] * 4, "sig", {}, None,
        g_idx=0, shared_key="sk", shared=shared, ple_state=None, gdn_commits=None,
    )
    assert out is not None
    assert m_cap._block_graphs[grp]["layer_indices"] == (0, 1, 2, 3)


def test_qwen4_block_prefetch_reads_order_and_hooked_byte_parity():
    """`Qwen4TransformerBlock.prefetch_reads` emits exact decode read order, strictly excludes
    `mlp.experts`, scales (`w_amax_f16`), and tiny norms, and matches hooked NVRTC kernel weight bytes 1:1."""
    model = _init_small_qwen4_model(
        num_layers=3,
        ple_layer_idx=2,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        w8a8_dense=True,
    )
    dev = torch.device("cpu")
    pos = torch.zeros((8,), dtype=torch.int64)
    seqlen = torch.ones((1,), dtype=torch.int32)
    tracker = {"step": -1, "tree": None}

    def _make_gdn_kv():
        conv = torch.zeros((1, 128, 3), dtype=torch.bfloat16)
        rec = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
        return qwen4.Qwen4LinearKV(conv, rec, 4, pos, seqlen)

    kv0 = _make_gdn_kv()
    kv1 = qwen4.QSAKVCache.create(1, 1, 64, 32, 16, 4, dev, torch.bfloat16, (pos, seqlen, tracker))
    kv1.index = 4
    kv2 = _make_gdn_kv()

    # Layer 2 (PLE + GDN): exact decode order & 1:1 hooked bytes (flags == 0).
    l2 = model.layers[2]
    regs2, kv_rows2, _, credits2 = mp._prefetch_ring_plan([l2], [kv2], seq_len=1, device=dev)
    expected_l2 = [
        (l2.ple.key_proj.weight.data_ptr(), l2.ple.key_proj.weight.nbytes, 0),
        (l2.ple.value_proj.weight.data_ptr(), l2.ple.value_proj.weight.nbytes, 0),
        (l2.attn_hyper_connection.input_mix_weight_down.weight.data_ptr(), l2.attn_hyper_connection.input_mix_weight_down.weight.nbytes, 0),
        (l2.attn_hyper_connection.block_inject_weight.weight.data_ptr(), l2.attn_hyper_connection.block_inject_weight.weight.nbytes, 0),
        (l2.attn_hyper_connection.input_mix_weight_up.weight.data_ptr(), l2.attn_hyper_connection.input_mix_weight_up.weight.nbytes, 0),
        (l2.linear_attn.in_proj_qkv._dp4a_adapter.qweight.data_ptr(), l2.linear_attn.in_proj_qkv._dp4a_adapter.qweight.nbytes, 0),
        (l2.linear_attn.in_proj_z._dp4a_adapter.qweight.data_ptr(), l2.linear_attn.in_proj_z._dp4a_adapter.qweight.nbytes, 0),
        (l2.linear_attn.in_proj_b.weight.data_ptr(), l2.linear_attn.in_proj_b.weight.nbytes, 0),
        (l2.linear_attn.in_proj_a.weight.data_ptr(), l2.linear_attn.in_proj_a.weight.nbytes, 0),
        (kv2.recurrent_state.data_ptr(), kv2.recurrent_state.nbytes, 0),
        (l2.linear_attn.out_proj._dp4a_adapter.qweight.data_ptr(), l2.linear_attn.out_proj._dp4a_adapter.qweight.nbytes, 0),
        (l2.mlp_hyper_connection.input_mix_weight_down.weight.data_ptr(), l2.mlp_hyper_connection.input_mix_weight_down.weight.nbytes, 0),
        (l2.mlp_hyper_connection.block_inject_weight.weight.data_ptr(), l2.mlp_hyper_connection.block_inject_weight.weight.nbytes, 0),
        (l2.mlp_hyper_connection.input_mix_weight_up.weight.data_ptr(), l2.mlp_hyper_connection.input_mix_weight_up.weight.nbytes, 0),
        (l2.mlp.shared_expert.gate_proj._dp4a_adapter.qweight.data_ptr(), l2.mlp.shared_expert.gate_proj._dp4a_adapter.qweight.nbytes, 0),
        (l2.mlp.shared_expert.up_proj._dp4a_adapter.qweight.data_ptr(), l2.mlp.shared_expert.up_proj._dp4a_adapter.qweight.nbytes, 0),
        (l2.mlp.shared_expert.down_proj._dp4a_adapter.qweight.data_ptr(), l2.mlp.shared_expert.down_proj._dp4a_adapter.qweight.nbytes, 0),
        (l2.mlp.shared_expert_gate.weight.data_ptr(), l2.mlp.shared_expert_gate.weight.nbytes, 0),
        (l2.mlp.gate.weight.data_ptr(), l2.mlp.gate.weight.nbytes, 0),
    ]
    assert regs2 == expected_l2
    assert kv_rows2 == []
    assert credits2 == mp.ck.prefetch_ring.CREDIT_DELTA

    # Strictly excludes mlp.experts, uncredited w_amax_f16 scales, and tiny norms!
    addrs2 = {a for a, _, _ in regs2}
    assert l2.mlp.experts.gate_up_proj.weight.data_ptr() not in addrs2
    assert l2.mlp.experts.down_proj.weight.data_ptr() not in addrs2
    assert l2.linear_attn.in_proj_qkv._dp4a_adapter.w_amax_f16.data_ptr() not in addrs2
    assert l2.attn_hyper_connection.hc_norm.weight.data_ptr() not in addrs2
    assert l2.linear_attn.conv1d.weight.data_ptr() not in addrs2
    assert l2.ple.norm_key.weight.data_ptr() not in addrs2

    # Layer 1 (Full/QSA): exact decode order & 1:1 hooked bytes, excludes mlp.experts & norms.
    l1 = model.layers[1]
    regs1, _, _, credits1 = mp._prefetch_ring_plan([l1], [kv1], seq_len=1, device=dev)
    expected_l1 = [
        (l1.attn_hyper_connection.input_mix_weight_down.weight.data_ptr(), l1.attn_hyper_connection.input_mix_weight_down.weight.nbytes, 0),
        (l1.attn_hyper_connection.block_inject_weight.weight.data_ptr(), l1.attn_hyper_connection.block_inject_weight.weight.nbytes, 0),
        (l1.attn_hyper_connection.input_mix_weight_up.weight.data_ptr(), l1.attn_hyper_connection.input_mix_weight_up.weight.nbytes, 0),
        (l1.self_attn.q_proj._dp4a_adapter.qweight.data_ptr(), l1.self_attn.q_proj._dp4a_adapter.qweight.nbytes, 0),
        (l1.self_attn.k_proj._dp4a_adapter.qweight.data_ptr(), l1.self_attn.k_proj._dp4a_adapter.qweight.nbytes, 0),
        (l1.self_attn.v_proj._dp4a_adapter.qweight.data_ptr(), l1.self_attn.v_proj._dp4a_adapter.qweight.nbytes, 0),
        (l1.self_attn.indexer.index_qk_proj.weight.data_ptr(), l1.self_attn.indexer.index_qk_proj.weight.nbytes, 0),
        (l1.self_attn.o_proj._dp4a_adapter.qweight.data_ptr(), l1.self_attn.o_proj._dp4a_adapter.qweight.nbytes, 0),
        (l1.mlp_hyper_connection.input_mix_weight_down.weight.data_ptr(), l1.mlp_hyper_connection.input_mix_weight_down.weight.nbytes, 0),
        (l1.mlp_hyper_connection.block_inject_weight.weight.data_ptr(), l1.mlp_hyper_connection.block_inject_weight.weight.nbytes, 0),
        (l1.mlp_hyper_connection.input_mix_weight_up.weight.data_ptr(), l1.mlp_hyper_connection.input_mix_weight_up.weight.nbytes, 0),
        (l1.mlp.shared_expert.gate_proj._dp4a_adapter.qweight.data_ptr(), l1.mlp.shared_expert.gate_proj._dp4a_adapter.qweight.nbytes, 0),
        (l1.mlp.shared_expert.up_proj._dp4a_adapter.qweight.data_ptr(), l1.mlp.shared_expert.up_proj._dp4a_adapter.qweight.nbytes, 0),
        (l1.mlp.shared_expert.down_proj._dp4a_adapter.qweight.data_ptr(), l1.mlp.shared_expert.down_proj._dp4a_adapter.qweight.nbytes, 0),
        (l1.mlp.shared_expert_gate.weight.data_ptr(), l1.mlp.shared_expert_gate.weight.nbytes, 0),
        (l1.mlp.gate.weight.data_ptr(), l1.mlp.gate.weight.nbytes, 0),
    ]
    assert regs1 == expected_l1
    assert credits1 == 0
    addrs1 = {a for a, _, _ in regs1}
    assert l1.mlp.experts.gate_up_proj.weight.data_ptr() not in addrs1
    assert l1.self_attn.q_norm.weight.data_ptr() not in addrs1

    # Speculative verify (`seq_len == 4`): omits GDN recurrent_state (`credits == 0`) so ring never stalls.
    regs2_verify, _, _, credits2_verify = mp._prefetch_ring_plan([l2], [kv2], seq_len=4, device=dev)
    assert credits2_verify == 0
    assert kv2.recurrent_state.data_ptr() not in {a for a, _, _ in regs2_verify}

    # Ring target with tail appends `hyper_connection_mixer` + dense `lm_head` (`qweight` bytes only).
    ring_layers, ring_caches = model._get_ring_targets([kv0, kv1, kv2], include_tail=True)
    regs_all, _, _, credits_all = mp._prefetch_ring_plan(ring_layers, ring_caches, seq_len=1, device=dev)
    assert credits_all == mp.ck.prefetch_ring.CREDIT_DELTA
    assert regs_all[-1] == (model.lm_head._dp4a_adapter.qweight.data_ptr(), model.lm_head._dp4a_adapter.qweight.nbytes, 0)


def test_continuous_ring_mode_whole_graph_and_fast_token_plan(monkeypatch):
    """`COMFY_MOE_PREFETCH_MODE="ring"` is accepted (`off` stays default), initializes ring
    availability before capture, wraps `_whole_graph` & non-slab `_fast_token_plan` strictly inside
    VBAR pin scope, cleans up on exception, and stays zero-overhead when `mode != "ring"`."""
    import contextlib

    # 1. Mode parsing: "off" is default, "ring" is accepted.
    monkeypatch.delenv("COMFY_MOE_PREFETCH_MODE", raising=False)
    assert qwen4.resolve_moe_prefetch_mode() == "off"
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "ring")
    assert qwen4.resolve_moe_prefetch_mode() == "ring"

    model = _init_small_qwen4_model(num_layers=2, w8a8_dense=True)
    events = []
    monkeypatch.setattr(
        mp,
        "_prefetch_ring_is_available",
        lambda d=None: events.append(("is_available", str(d))) or True,
    )
    monkeypatch.setattr(
        mp,
        "prefetch_ring_begin",
        lambda layers, dev, seq_len, caches, *, require_malloc_graph=True: events.append(
            ("ring_begin", len(layers), str(dev), int(seq_len), bool(require_malloc_graph))
        ),
    )
    monkeypatch.setattr(
        mp,
        "prefetch_ring_end",
        lambda dev: events.append(("ring_end", str(dev))) or True,
    )

    # 2. `_run_whole_model_graph_step`: pre-capture `prefetch_ring_is_available`, replay wrapping, exception cleanup, & off no-op.
    rope_table = torch.zeros((8, 2, 16), dtype=torch.bfloat16)
    monkeypatch.setattr(model, "_get_rope_cos_sin_table", lambda dev, n: rope_table)
    sig = ("test_sig",)
    full_sig = (sig, int(rope_table.data_ptr()), int(rope_table.shape[0]))

    # 2a. Pre-capture init ordering: `prefetch_ring_is_available(dev)` runs BEFORE `graph_capture_scope(dev)`.
    model._whole_graph_warmed = {
        "sig": full_sig,
        "host_meta_i32": torch.zeros((8,), dtype=torch.int32),
        "static_meta_gpu": torch.zeros((8,), dtype=torch.int32),
        "static_ple_emb": None,
        "static_logits": torch.zeros((1, 128), dtype=torch.bfloat16),
        "static_next_tok": torch.zeros((1, 1), dtype=torch.long),
        "static_kv_arange": None,
    }
    monkeypatch.setattr(model, "_get_graph_capture_stream", lambda d: SimpleNamespace(wait_stream=lambda s: None))
    monkeypatch.setattr(qwen4.torch.cuda, "current_stream", lambda d=None: SimpleNamespace(wait_stream=lambda s: None))
    monkeypatch.setattr(qwen4.torch.cuda, "synchronize", lambda d=None: None)
    monkeypatch.setattr(qwen4.torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: events.append("capture_replay"), reset=lambda: None))
    monkeypatch.setattr(qwen4.torch.cuda, "graph", lambda *a, **kw: contextlib.nullcontext())

    @contextlib.contextmanager
    def _track_cap_scope(d):
        events.append(("capture_scope_enter", str(d)))
        yield
        events.append(("capture_scope_exit", str(d)))

    monkeypatch.setattr(mp, "graph_capture_scope", _track_cap_scope)
    monkeypatch.setattr(model, "_whole_graph_forward_body", lambda *a, **kw: torch.zeros((1, 1, 4, 64), dtype=torch.bfloat16))
    events.clear()
    model._run_whole_model_graph_step(sig, 1, 1, 2, 1, [None, None], None, torch.bfloat16, 8, None)
    assert events.index(("is_available", "cpu")) < events.index(("capture_scope_enter", "cpu"))

    # 2b. Steady-state replay in `ring` mode: `ring_begin(require_malloc_graph=False) -> replay -> ring_end`.
    model._whole_graph["graph"] = SimpleNamespace(replay=lambda: events.append("whole_replay"))
    events.clear()
    model._run_whole_model_graph_step(sig, 1, 2, 3, 2, [None, None], None, torch.bfloat16, 8, None)
    assert events == [
        ("ring_begin", 3, "cpu", 1, False),
        "whole_replay",
        ("ring_end", "cpu"),
    ]

    # 2c. Exception during `_whole_graph` replay STILL calls `prefetch_ring_end`!
    def _boom_replay():
        events.append("whole_replay_boom")
        raise RuntimeError("whole_graph_error")

    model._whole_graph["graph"] = SimpleNamespace(replay=_boom_replay)
    events.clear()
    with pytest.raises(RuntimeError, match="whole_graph_error"):
        model._run_whole_model_graph_step(sig, 1, 3, 4, 3, [None, None], None, torch.bfloat16, 8, None)
    assert events == [
        ("ring_begin", 3, "cpu", 1, False),
        "whole_replay_boom",
        ("ring_end", "cpu"),
    ]

    # 2d. `off` mode: ZERO ring calls on `_whole_graph`!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "off")
    model._whole_graph["graph"] = SimpleNamespace(replay=lambda: events.append("whole_replay_off"))
    events.clear()
    model._run_whole_model_graph_step(sig, 1, 4, 5, 4, [None, None], None, torch.bfloat16, 8, None)
    assert events == ["whole_replay_off"]

    # 2e. `_run_whole_verify_graph_step`: wraps eligible verify (`draft_tail=None`) in `ring` mode, skips when `draft_tail` is set!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "ring")
    verify_m = 4
    v_cache_key = (verify_m, ())
    v_full_sig = (sig, verify_m, (), id(None), int(rope_table.data_ptr()), int(rope_table.shape[0]))
    v_meta_len = ((7 * verify_m + 7) // 8) * 8
    model._whole_verify_graphs[v_cache_key] = {
        "sig": v_full_sig,
        "host_meta_i32": torch.zeros((v_meta_len,), dtype=torch.int32),
        "static_meta_gpu": torch.zeros((v_meta_len,), dtype=torch.int32),
        "static_ple_emb": None,
        "static_ple_padded": None,
        "static_logits": torch.zeros((verify_m, 128), dtype=torch.bfloat16),
        "static_next_tok": torch.zeros((verify_m,), dtype=torch.long),
        "static_last_hc": torch.zeros((1, verify_m, 4, 64), dtype=torch.bfloat16),
        "static_last_out": torch.zeros((1, verify_m, 64), dtype=torch.bfloat16),
        "static_tap_outs": {},
        "static_kv_arange": None,
        "commit_graphs": None,
        "graph": SimpleNamespace(replay=lambda: events.append("verify_replay")),
    }
    events.clear()
    model._run_whole_verify_graph_step(sig, [1, 2, 3, 4], 4, 4, [None, None], None, torch.bfloat16, 8, None)
    assert events == [
        ("ring_begin", 3, "cpu", verify_m, False),
        "verify_replay",
        ("ring_end", "cpu"),
    ]
    # With draft_tail set, skips continuous ring to avoid uncredited drafter over-crediting.
    draft_tail = lambda *a: None  # noqa: E731
    v_full_sig_dt = (sig, verify_m, (), id(draft_tail), int(rope_table.data_ptr()), int(rope_table.shape[0]))
    model._whole_verify_graphs[v_cache_key]["sig"] = v_full_sig_dt
    events.clear()
    model._run_whole_verify_graph_step(
        sig, [1, 2, 3, 4], 4, 4, [None, None], None, torch.bfloat16, 8, None, draft_tail=draft_tail,
    )
    assert events == ["verify_replay"]

    # 3. `_fast_token_plan` (`_execute_fast_token_plan`): wraps strictly INSIDE VBAR pin scope!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "ring")
    fake_vbar = SimpleNamespace(
        base_addr=0x1000000,
        fault=lambda alloc, size: (events.append(("vbar_fault", alloc, size)) or [7]),
        unpin=lambda alloc, size: events.append(("vbar_unpin", alloc, size)),
    )
    pos = torch.zeros((8,), dtype=torch.int64)
    seqlen = torch.ones((1,), dtype=torch.int32)
    tracker = {"step": -1, "tree": None}
    kv0 = qwen4.Qwen4LinearKV(
        torch.zeros((1, 128, 3), dtype=torch.bfloat16),
        torch.zeros((1, 2, 16, 16), dtype=torch.float32),
        4, pos, seqlen,
    )
    kv1 = qwen4.QSAKVCache.create(1, 1, 64, 32, 16, 4, torch.device("cpu"), torch.bfloat16, (pos, seqlen, tracker))
    kv1.index = 4
    past_kvs = [kv0, kv1]
    res_hc = torch.zeros((1, 1, 4, 64), dtype=torch.bfloat16)
    shared_buf = {
        "static_hc": [torch.zeros((1, 1, 4, 64), dtype=torch.bfloat16), torch.zeros((1, 1, 4, 64), dtype=torch.bfloat16)],
    }
    fast_entries = [
        {
            "layer_idx": 0,
            "layer_indices": (0,),
            "buf_out": res_hc,
            "graph": SimpleNamespace(replay=lambda: events.append("fast_replay_0")),
            "updates": (),
            "vbar_pages": {id(fake_vbar): (fake_vbar, {0})},
            "vbar_page_serials": {id(fake_vbar): {0: 7}},
        },
        {
            "layer_idx": 1,
            "layer_indices": (1,),
            "buf_out": res_hc,
            "graph": SimpleNamespace(replay=lambda: events.append("fast_replay_1")),
            "updates": (),
            "vbar_pages": {id(fake_vbar): (fake_vbar, {0})},
            "vbar_page_serials": {id(fake_vbar): {0: 7}},
        },
    ]

    # 3a. Non-slab `mode == "ring"`: vbar_fault -> ring_begin -> replays -> ring_end -> vbar_unpin!
    events.clear()
    fast_done, stale = model._execute_fast_token_plan(
        fast_entries, None, res_hc, shared_buf, past_kvs, past_kvs, [], None,
        seq_len=1, verifying=False, counters=None,
    )
    assert fast_done is True and stale is None
    assert events == [
        ("vbar_fault", 0x1000000, 32 << 20),
        ("ring_begin", 2, "cpu", 1, False),
        "fast_replay_0",
        "fast_replay_1",
        ("ring_end", "cpu"),
        ("vbar_unpin", 0x1000000, 32 << 20),
    ]

    # 3b. Exception during `_fast_token_plan` replay STILL calls `prefetch_ring_end` STRICTLY BEFORE `vbar_unpin`!
    def _boom_fast():
        events.append("fast_replay_1_boom")
        raise RuntimeError("fast_plan_boom")

    fast_entries[1]["graph"] = SimpleNamespace(replay=_boom_fast)
    model._clear_fast_token_plan()
    events.clear()
    with pytest.raises(RuntimeError, match="fast_plan_boom"):
        model._execute_fast_token_plan(
            fast_entries, None, res_hc, shared_buf, past_kvs, past_kvs, [], None,
            seq_len=1, verifying=False, counters=None,
        )
    assert events == [
        ("vbar_fault", 0x1000000, 32 << 20),
        ("ring_begin", 2, "cpu", 1, False),
        "fast_replay_0",
        "fast_replay_1_boom",
        ("ring_end", "cpu"),
        ("vbar_unpin", 0x1000000, 32 << 20),
    ]

    # 3c. `mode == "off"`: ZERO ring calls on `_fast_token_plan`!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "off")
    fast_entries[1]["graph"] = SimpleNamespace(replay=lambda: events.append("fast_replay_1_off"))
    model._clear_fast_token_plan()
    events.clear()
    fast_done, stale = model._execute_fast_token_plan(
        fast_entries, None, res_hc, shared_buf, past_kvs, past_kvs, [], None,
        seq_len=1, verifying=False, counters=None,
    )
    assert fast_done is True and stale is None
    assert events == [
        ("vbar_fault", 0x1000000, 32 << 20),
        "fast_replay_0",
        "fast_replay_1_off",
        ("vbar_unpin", 0x1000000, 32 << 20),
    ]

    # 3d. Slabbed `_fast_token_plan` (`post_graph is not None`): skips continuous ring even in `mode == "ring"`!
    monkeypatch.setenv("COMFY_MOE_PREFETCH_MODE", "ring")
    slab_fast_entries = [
        {**fast_entries[0], "post_graph": SimpleNamespace(replay=lambda: events.append("slab_post_0"))},
    ]
    monkeypatch.setattr(model, "_replay_slab", lambda e: events.append("replay_slab_0"))
    model._clear_fast_token_plan()
    events.clear()
    fast_done, stale = model._execute_fast_token_plan(
        slab_fast_entries, None, res_hc, shared_buf, past_kvs, past_kvs, [], None,
        seq_len=1, verifying=False, counters=None,
    )
    assert fast_done is True and stale is None
    assert events == [
        ("vbar_fault", 0x1000000, 32 << 20),
        "replay_slab_0",
        ("vbar_unpin", 0x1000000, 32 << 20),
    ]


def test_static_cache_sigs_skip_ungrouped_kv_cache_and_keep_delta_cache(monkeypatch):
    """Ungrouped QSAKVCache (inheriting prefetch_credit='kv' from FixedKVCache) excluded from
    kv_groups must NOT enter _static_cache_sigs even when row_bytes grows across steps (and even
    when another layer sets CREDIT_KV in `credits`), while a credited non-KV cache (CREDIT_DELTA)
    stays tracked and still invalidates the ring when its state changes."""
    import threading
    import weakref

    dev = torch.device("cpu")
    allocation = SimpleNamespace(_comfy_active=True, pause=lambda **kw: None, resume=lambda **kw: None)
    monkeypatch.setattr(mp, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(mp.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(mp.ck, "prefetch_ring", SimpleNamespace(CREDIT_KV=1, CREDIT_DELTA=2, SELF_CREDIT=1), raising=False)
    monkeypatch.setattr(mp.ck, "prefetch_ring_is_available", lambda d=None: True, raising=False)
    monkeypatch.setattr(mp.ck, "configure_prefetch_ring", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(mp.ck, "start_prefetch_ring", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(mp.ck, "disable_prefetch_ring", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(mp.ck, "retire_prefetch_ring", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(mp, "prefetch_ring_lookahead", lambda d: (60 << 20, 16 << 20))
    monkeypatch.setattr(mp, "ACTIVE_PREFETCH_RING", None)
    monkeypatch.setattr(mp, "ACTIVE_PREFETCH_RING_OWNER", None)
    monkeypatch.setattr(mp, "ACTIVE_PREFETCH_RING_STREAM", None)
    monkeypatch.setattr(mp, "PREFETCH_RING_MODULES", weakref.WeakSet())
    mp.reset_prefetch_ring_stats()

    class _CreditedDeltaKV(qwen4.Qwen4LinearKV):
        prefetch_credit = "delta"

        def prefetch_region_state(self, seq_len, device=None):
            if seq_len != 1:
                return ()
            state = self.value
            return (state.data_ptr(), 0, 1, state.numel() * state.element_size(), state.stride(), (state.shape, state.dtype))

        def prefetch_regions(self, seq_len, device=None):
            if seq_len != 1:
                return []
            state = self.value
            return [(state.data_ptr(), state.numel() * state.element_size())]

    pos = torch.zeros((8,), dtype=torch.int64)
    seqlen = torch.ones((1,), dtype=torch.int32)
    tracker = {"step": -1, "tree": None}
    gdn_kv = _CreditedDeltaKV(
        torch.zeros((1, 128, 3), dtype=torch.bfloat16),
        torch.zeros((1, 2, 16, 16), dtype=torch.float32),
        4, pos, seqlen,
    )
    qsa_kv = qwen4.QSAKVCache.create(1, 1, 64, 32, 16, 4, dev, torch.bfloat16, (pos, seqlen, tracker))
    qsa_kv.index = 4
    grouped_kv = qwen4.QSAKVCache.create(1, 1, 64, 32, 16, 4, dev, torch.bfloat16, (pos, seqlen, tracker))
    grouped_kv.index = 4

    class _DeltaLayer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return [cache]

    class _UngroupedQSALayer(torch.nn.Module):
        def prefetch_reads(self, cache):
            return []

    try:
        # Case 1: ungrouped QSAKVCache + credited Qwen4LinearKV (credits == CREDIT_DELTA only).
        layers = torch.nn.ModuleList([_DeltaLayer(), _UngroupedQSALayer()])
        caches = [gdn_kv, qsa_kv]

        mp.prefetch_ring_begin(layers, dev, 1, caches)
        mp.prefetch_ring_begin(layers, dev, 1, caches)
        ring = mp.ACTIVE_PREFETCH_RING
        assert ring is not None
        assert mp.PREFETCH_RING_STATS["builds"] == 1
        assert mp.PREFETCH_RING_STATS["invalidations"] == 0
        sig_indices = [idx for idx, _ in ring._static_cache_sigs]
        assert sig_indices == [0]

        prev_st = qsa_kv.prefetch_region_state(1, dev)
        for next_idx in (5, 6, 7, 8):
            qsa_kv.index = next_idx
            cur_st = qsa_kv.prefetch_region_state(1, dev)
            assert cur_st[3] > prev_st[3]  # row_bytes genuinely grows each step
            prev_st = cur_st
            mp.prefetch_ring_begin(layers, dev, 1, caches)
            assert mp.ACTIVE_PREFETCH_RING is ring
            assert mp.PREFETCH_RING_STATS["builds"] == 1
            assert mp.PREFETCH_RING_STATS["invalidations"] == 0

        # Case 2: genuine non-KV static cache (CREDIT_DELTA) state change MUST invalidate ring.
        gdn_kv.value = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
        mp.prefetch_ring_begin(layers, dev, 1, caches)
        assert mp.PREFETCH_RING_STATS["invalidations"] == 1
        assert mp.ACTIVE_PREFETCH_RING is None

        # Case 3: even when another layer puts CREDIT_KV into `credits`, ungrouped QSAKVCache stays out.
        mp.reset_prefetch_ring_stats()
        qsa_kv.index = 4
        layers_mixed = torch.nn.ModuleList([_DeltaLayer(), _UngroupedQSALayer(), _DeltaLayer()])
        caches_mixed = [gdn_kv, qsa_kv, grouped_kv]
        mp.prefetch_ring_begin(layers_mixed, dev, 1, caches_mixed)
        mp.prefetch_ring_begin(layers_mixed, dev, 1, caches_mixed)
        ring_mixed = mp.ACTIVE_PREFETCH_RING
        assert ring_mixed is not None
        assert ring_mixed.credits == (mp.ck.prefetch_ring.CREDIT_DELTA | mp.ck.prefetch_ring.CREDIT_KV)
        assert [idx for idx, _ in ring_mixed._static_cache_sigs] == [0]
        assert [idx for idx, _ in ring_mixed.kv_groups] == [2]
        for next_idx in (5, 6, 7):
            qsa_kv.index = next_idx
            mp.prefetch_ring_begin(layers_mixed, dev, 1, caches_mixed)
            assert mp.ACTIVE_PREFETCH_RING is ring_mixed
            assert mp.PREFETCH_RING_STATS["builds"] == 1
            assert mp.PREFETCH_RING_STATS["invalidations"] == 0
    finally:
        mp._stop_prefetch_ring(retire=True)
