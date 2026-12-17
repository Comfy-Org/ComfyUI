"""Qwen4 greedy verification on resident CUDA graphs and CPU writable caches."""

import contextlib
import gc
import importlib
import json
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.memory_management
import comfy.model_management
import comfy.model_patcher as mp
import comfy.ops as ops
import comfy_aimdo.control as aimdo
from comfy.model_state import ModelState
from comfy.text_encoders import qwen4
from comfy.text_encoders.qwen4_suffix_draft import Qwen4SuffixDrafter


K = 3
LINE = list(b"x+=1\n")
PROMPT = LINE * 3
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and Qwen4 Comfy Kitchen kernels")


def _quantize(model, device):
    projection = model.model.layers[0].linear_attn.out_proj
    adapter = ops.W8A8G32LinearAdapter.from_float_weight(projection.weight.detach().cpu(), group_size=32)
    config = json.dumps(dict(format="w8a8_g32", group_size=32, scale_is_amax=True))
    projection.load_state_dict({
        "weight": adapter.qweight.to(device),
        "weight_scale": adapter.w_amax_f16.to(device),
        "comfy_quant": torch.tensor(list(config.encode()), dtype=torch.uint8),
    })
    for block in [*model.model.layers, *model.mtp.layers]:
        experts = block.mlp.experts
        for proj, n, k in [(experts.gate_up_proj, 256, 128), (experts.down_proj, 128, 128)]:
            proj.load_state_dict({
                "w4_qdata": torch.randint(256, (256, n, k // 2), dtype=torch.uint8, device=device),
                "w4_block_scale": torch.ones((256, n, k // 16), dtype=torch.float8_e4m3fn, device=device),
                "w4_global_scale": torch.full((256,), 0.007, device=device),
            })


def _model(device="cpu", *, mode="bf16", quantized=False, mtp=True, budget=64, cycle=True, dtype=None):
    torch.manual_seed(341)
    device = torch.device(device)
    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cfg = dict(
        vocab_size=256, hidden_size=128, hc_count=4, hc_lowrank=32, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
        num_key_value_heads=2, head_dim=256, partial_rotary_factor=0.25, mrope_section=[11, 11, 10],
        indexer_n_heads=2, indexer_head_dim=64, indexer_compress_ratio=4, indexer_budget=budget,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128 if device.type == "cuda" else 32, linear_value_head_dim=32,
        conv_kernel_size=4, intermediate_size=256, num_experts=256 if quantized else 0,
        num_experts_per_tok=8, moe_intermediate_size=128, shared_expert_intermediate_size=128,
        ple_layer_idx=0, ngram_size=3, ple_n_heads=4, ple_head_dim=16, ple_conv_kernel_size=3,
        ple_shard_sizes=[32, 32], kv_cache_mode=mode, mtp=mtp, stop_tokens=[],
    )
    model = qwen4.Qwen4(cfg, dtype=dtype, device=device, ops=ops.mixed_precision_ops({}, dtype, full_precision_mm=True))
    with torch.no_grad():
        for mod in model.modules():
            if hasattr(mod, "in_features") and hasattr(mod, "out_features") and not hasattr(mod, "weight"):
                mod.weight = torch.nn.Parameter(torch.empty(mod.out_features, mod.in_features, device=device, dtype=dtype))
        for p in model.parameters():
            p.normal_(0.0, 0.02)
        ple = model.model.layers[0].ple.ple_embedding
        ple.layer_multipliers.copy_(torch.tensor([1315423911, 2654435761, 40503]))
        ple.ngram_heads_offsets.copy_(torch.arange(4) * 16)
        ple.ngram_heads_vocab_sizes.fill_(16)
        if cycle:
            # Separate greedy maxima for a short repeating code edit. All attention,
            # recurrent, PLE and MLP weights remain dense and nonzero.
            for i, token in enumerate(LINE):
                model.model.embed_tokens.weight[token, i] = 3
                model.model.lm_head.weight[LINE[(i + 1) % len(LINE)], i] = 2
        if quantized:
            _quantize(model, device)
    model.persist_cuda_graphs = True
    model.model.enable_block_cuda_graphs = True
    model.model.enable_whole_model_cuda_graph = True
    qwen4.attach_qwen4_execution_counters(model)
    return model


def _measured(baseline="decode", **kwargs):
    # Reproduce an already calibrated controller independently of host timing.
    suffix = Qwen4SuffixDrafter(k=K, **kwargs)
    suffix.record(baseline, 1, 3.0)
    suffix.record("suffix", K + 1, 4.0)
    return suffix


@torch.inference_mode()
def _generate(model, prompt=PROMPT, length=17, *, mtp=False, state=None, device=None, **kwargs):
    ids = torch.tensor([prompt], device=device or model.model.embed_tokens.weight.device)
    embeds = model.model.embed_tokens(ids, out_dtype=model.dtype)
    return model.generate(embeds, do_sample=False, max_length=length, initial_input_ids=ids,
                          execution_dtype=model.dtype, mtp=mtp, model_state=state, **kwargs)


def _snapshot(model, state):
    if state is None:
        _, cache = next(iter(model.model._resident_kv_pool.values()))
    else:
        cache = state.patcher.model
    gdn, qsa = cache.caches
    ple, = cache.extra_caches
    n = gdn.index
    assert n == qsa.index == ple.index
    device = model.model.embed_tokens.weight.device
    with gdn.cast(device), qsa.cast(device), ple.cast(device):
        rows = dict(recurrent=gdn.recurrent_state, conv=gdn.conv_state, ple=ple.conv_state,
                    key=qsa.key[:, :, :n], value=qsa.value[:, :, :n], raw=qsa.k_raw[:, :n],
                    positions=qsa.pos_raw[..., :n], pools=qsa.k_pool[:, :n // qsa.compress_ratio])
        if qsa.k_sink is not None:
            assert qsa.k_sink.shape[2] == 5 and qsa.key.dtype == torch.int8
            rows.update(key=qsa.key[:, :, :n - 5], value=qsa.value[:, :, :n - 5],
                        k_sink=qsa.k_sink, v_sink=qsa.v_sink, k_scale=qsa.k_scale[:, :, :n - 5],
                        v_scale=qsa.v_scale[:, :, :n - 5])
        elif model.model.config.kv_cache_mode != "bf16":
            assert qsa.key.shape[2] == 5 and qsa.tail.dtype == torch.int8
            rows.update(tail=qsa.tail[..., :n - 5, :], scales=qsa.scales[..., :n - 5, :])
        result = {key: tensor.detach().to(device="cpu", copy=True) for key, tensor in rows.items()}
    assert result["recurrent"].count_nonzero() and result["ple"].count_nonzero()
    return n, list(ple.token_history), result


def _equal_state(ref, got):
    assert got[:2] == ref[:2]
    assert got[2].keys() == ref[2].keys()
    for key, expected in ref[2].items():
        actual = got[2][key]
        if expected.dtype == torch.bfloat16:
            # BF16 M=1 GEMV vs M>1 GEMM in cuBLAS can differ by 1-2 ULPs on projections.
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2, msg=lambda msg: f"{key} {msg}")
        elif expected.dtype == torch.int8:
            # 1-ULP BF16 projection rounding on a quantization boundary shifts int8 by at most 1 LSB.
            torch.testing.assert_close(actual, expected, rtol=0, atol=1, msg=lambda msg: f"{key} {msg}")
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4, msg=lambda msg: f"{key} {msg}")


def _rollback(model, prefix, cuda):
    # The most recent matching context ends just before a deliberately wrong token.
    # Stop on the correction to inspect the committed state before another write.
    context = LINE[-3:] + LINE[:1]
    prompt = context + LINE[1:1 + prefix] + [200] + LINE
    stop = [LINE[1 + prefix]]
    reference = None if cuda else ModelState()
    candidate = None if cuda else ModelState()
    expected = _generate(model, prompt, stop_tokens=stop, state=reference)
    assert expected == LINE[:prefix + 2]
    ref = _snapshot(model, reference)
    counters = model.model.execution_counters
    counters.reset()
    got = _generate(model, prompt, stop_tokens=stop, state=candidate,
                    suffix=_measured(min_match_len=4, max_match_len=4))
    assert got == expected
    assert counters.suffix_steps == 1 and counters.suffix_accepted_tokens == prefix
    assert ref[0] == len(prompt) + prefix + 1
    assert ref[1] == (prompt + expected[:-1])[-2:]
    _equal_state(ref, _snapshot(model, candidate))
    if cuda:
        assert counters.whole_graph_replays == 1
        entry = model.model._whole_verify_graphs[K + 1, ()]
        assert len(entry["commit_graphs"]) == K + 1


@pytest.mark.parametrize("mode", ["bf16", "int8_sink5"])
@pytest.mark.parametrize("prefix", range(K))
def test_cpu_rollback_prefix(mode, prefix):
    _rollback(_model(mode=mode), prefix, False)


@pytest.mark.parametrize("mode", ["int8_sink5", "int8_sink5_g64"])
def test_cpu_bf16_sink_accepted_prefix(mode):
    _rollback(_model(mode=mode, dtype=torch.bfloat16), 1, False)


def test_cpu_quantized_greedy_parity():
    model = _model(quantized=True)
    ref = _generate(model, length=9)
    assert _generate(model, length=9, mtp=K) == ref
    assert _generate(model, length=9, suffix=_measured()) == ref
    assert model.model.execution_counters.suffix_accepted_tokens == 2 * K


def test_cpu_int8_sink_and_graph_row_overwrite():
    model = _model(mode="int8_sink5")
    cache = model.create_cache(max_seq_len=12)["caches"][1]
    rows = torch.randn(2, 1, 2, 9, 256)
    for start, end in [(0, 3), (3, 7), (7, 9)]:
        cache.append(*rows[..., start:end, :])
        cache.advance(end - start)
    keys, values = cache.materialize(12)
    torch.testing.assert_close(torch.stack((keys, values))[..., :5, :], rows[..., :5, :], rtol=0, atol=0)
    expected = cache.tail.clone(), cache.scales.clone()
    for pos in (5, 8):
        cache.tail[..., pos - 5, :].zero_()
        cache.scales[..., pos - 5, :].zero_()
        keys[:, :, pos], values[:, :, pos] = rows[..., pos, :]
        cache.quantize_graph_row(keys, values, torch.tensor([pos], dtype=torch.int32))
    torch.testing.assert_close((cache.tail, cache.scales), expected, rtol=0, atol=0)
    torch.testing.assert_close((keys, values), cache.materialize(12), rtol=0, atol=0)


@CUDA
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "w8a8_g32_nvfp4"])
def test_cuda_greedy_graph_parity(quantized):
    model = _model("cuda:0", quantized=quantized)
    counters = model.model.execution_counters
    ref = _generate(model)
    assert ref == (LINE * 4)[:17]
    assert counters.whole_graph_captures and counters.whole_graph_replays
    counters.reset()
    assert _generate(model, mtp=K) == ref
    assert counters.mtp_steps and counters.mtp_draft_graph_captures and counters.mtp_draft_graph_replays
    assert (K + 1, ()) in model.model._whole_verify_graphs
    assert counters.gdn_fused_decode_cuda_calls > 0
    if quantized:
        assert counters.w8a8_g32_cuda_calls and counters.nvfp4_moe_grouped_cuda_calls
        assert counters.nvfp4_moe_eager_fallback_calls == 0
    counters.reset()
    assert _generate(model, suffix=_measured()) == ref
    assert counters.suffix_accepted_tokens == 12
    assert counters.whole_graph_replays == counters.suffix_steps == 4
    model.invalidate_cuda_graphs()


@CUDA
@pytest.mark.parametrize("mode", ["bf16", "int8_sink5"])
@pytest.mark.parametrize("prefix", range(K))
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "w8a8_g32_nvfp4"])
def test_cuda_rollback_prefix(mode, prefix, quantized):
    model = _model("cuda:0", mode=mode, quantized=quantized)
    _generate(model)
    _generate(model, mtp=K)
    _rollback(model, prefix, True)
    model.invalidate_cuda_graphs()


def _turns(model):
    ref, spec = ModelState(), ModelState()
    for prompt in (LINE * 2, [91, 92] + LINE, LINE * 4):
        ids = ref.metadata.get("pending", []) + prompt
        expected = _generate(model, ids, 9, state=ref)
        assert _generate(model, ids, 9, suffix=_measured(), state=spec) == expected
        assert ref.metadata["position"] == spec.metadata["position"]
        assert ref.metadata["pending"] == spec.metadata["pending"]
        _equal_state(_snapshot(model, ref), _snapshot(model, spec))
    assert model.model.execution_counters.suffix_steps >= 3


def test_cpu_multiturn_sparse_qsa():
    _turns(_model(budget=16))


@CUDA
def test_cuda_multiturn_sparse_qsa():
    model = _model("cuda:0", budget=16)
    _turns(model)
    model.invalidate_cuda_graphs()


@CUDA
def test_cuda_changing_prompt_dense_to_sparse():
    model = _model("cuda:0", budget=24, cycle=False)
    counters = model.model.execution_counters
    for length in (7, 15, 23, 28, 9):
        prompt = list(range(2, length + 2))
        ref = _generate(model, prompt, 24)
        counters.reset()
        assert _generate(model, prompt, 24, mtp=K) == ref
        assert counters.mtp_steps and counters.mtp_rollbacks
        if length < 15:
            assert counters.whole_graph_replays
        assert counters.qsa_layers_executed > 1
    model.invalidate_cuda_graphs()


@CUDA
def test_cuda_graph_unload_compete_reload():
    device = torch.device("cuda:0")
    cpu = torch.device("cpu")
    model = _model(device)
    counters = model.model.execution_counters
    patcher = mp.ModelPatcher(model, load_device=device, offload_device=cpu)
    ref = _generate(model)
    assert _generate(model, mtp=K) == ref
    assert model.invalidate_cuda_graphs() >= 3
    assert model.invalidate_cuda_graphs() == 0
    patcher.unpatch_model(cpu)
    gc.collect()
    torch.cuda.synchronize()
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    unloaded = torch.cuda.memory_allocated(device)
    for shift in (1, 2):
        competitor = torch.full((16 * 1024 * 1024,), 73, dtype=torch.uint8, device=device)
        patcher.load(device_to=device, full_load=True)
        counters.reset()
        prompt = PROMPT[shift:] + LINE[:shift]
        expected = (LINE * 4)[shift:shift + len(ref)]
        assert _generate(model, prompt) == expected
        assert _generate(model, prompt, mtp=K) == expected
        assert _generate(model, prompt, suffix=_measured()) == expected
        assert counters.whole_graph_captures >= 2 and counters.whole_graph_replays
        assert counters.mtp_draft_graph_captures and counters.mtp_draft_graph_replays
        patcher.partially_unload(cpu, memory_to_free=patcher.model_size())
        assert not model.model._whole_verify_graphs and not model.model._resident_kv_pool
        assert model._mtp_draft_graph is None and not model._mtp_kv_pool
        patcher.unpatch_model(cpu)
        assert model.model.embed_tokens.weight.device == cpu
        assert (competitor == 73).all()
        del competitor
        gc.collect()
        torch.cuda.synchronize()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        assert torch.cuda.memory_allocated(device) == unloaded


@CUDA
def test_cuda_dynamic_vram_reload(monkeypatch):
    device = torch.device("cuda:0")
    cpu = torch.device("cpu")
    model = _model(device)
    ref = _generate(model)
    assert _generate(model, mtp=K) == ref
    assert model.model._whole_verify_graphs
    model.to(cpu)
    assert not model.model._whole_verify_graphs
    if aimdo.lib is None:
        assert aimdo.init()
        import comfy_aimdo.host_buffer
        import comfy_aimdo.model_vbar
        import comfy_aimdo.vram_buffer
        importlib.reload(comfy_aimdo.host_buffer)
        importlib.reload(comfy_aimdo.model_vbar)
        importlib.reload(comfy_aimdo.vram_buffer)
        qwen4.comfy_aimdo_vbar = comfy_aimdo.model_vbar
    if not aimdo.devctxs:
        assert aimdo.init_device(device.index)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    patcher = mp.ModelPatcherDynamic(model, load_device=device, offload_device=cpu)
    try:
        for shift in (0, 1):
            competitor = torch.full((16 * 1024 * 1024,), 31, device=device, dtype=torch.uint8)
            patcher.load(device_to=device)
            assert hasattr(model.model.embed_tokens, "_v")
            prompt = PROMPT[shift:] + LINE[:shift]
            expected = (LINE * 4)[shift:shift + len(ref)]
            assert _generate(model, prompt, device=device) == expected
            assert _generate(model, prompt, device=device, suffix=_measured()) == expected
            counters = model.model.execution_counters
            counters.reset()
            assert _generate(model, prompt, device=device, mtp=K) == expected
            assert counters.mtp_draft_graph_captures and counters.mtp_draft_graph_replays
            assert counters.graph_block_replays and not counters.whole_graph_captures
            assert not model.model._whole_verify_graphs and model.model._whole_graph is None
            assert not model.model._resident_kv_pool
            comfy.model_management.reset_cast_buffers()
            patcher.partially_unload(cpu, memory_to_free=1 << 40)
            assert patcher.loaded_size() == 0
            assert not model.model._whole_verify_graphs and not model._mtp_kv_pool
            assert (competitor == 31).all()
            del competitor
    finally:
        patcher.detach()


def test_suffix_precheck_before_dflash2():
    class Draft:
        config = SimpleNamespace(target_layer_ids=(0,), sliding_window=64)

        def tap_buffers(self, length, device, dtype):
            return {0: torch.empty((1, length, 128), device=device, dtype=dtype)}

        def new_cache(self, device, dtype):
            return []

        def append_context(self, cache, taps, start):
            assert len(cache) == start and taps[0].isfinite().all()
            cache.extend(taps[0][0].unbind())

        def draft(self, anchor, width, cache, start, target):
            assert start == len(cache)
            calls.append(start)
            return anchor.expand(1, width - 1)

    calls = []
    model = _model(mtp=False)
    prompt = LINE[-3:] + LINE[:1] + [201] + LINE
    ref = _generate(model, prompt)
    assert _generate(model, prompt, suffix=_measured("dflash2", max_match_len=4), dflash2=Draft()) == ref
    assert calls[0] == len(prompt) + 1
    assert model.model.execution_counters.suffix_steps > 0


def test_writable_cache_fast_key_uses_materialized_storage_and_ple():
    model = _model()
    cache = model.init_kv_cache(1, 64, torch.device("cpu"), torch.bfloat16)
    cache.to_empty(device="cpu")
    ple = cache.extra_caches[0]
    key = model.model._group_kv_fast_key
    ptrs, limit = key((0, 1), cache.caches, ple)
    assert limit == 64
    assert set(ptrs) == {p.data_ptr() for p in cache.parameters()}
    assert key((0,), cache.caches) is None
    ww = ple.storage["conv_state"]
    ww.comfy_cast_weights = True
    ww._v_weight = torch.empty_like(ww.weight)
    assert key((0,), cache.caches, ple) is None
    ww._v_signature = (1,)
    assert ww._v_weight.data_ptr() in key((0,), cache.caches, ple)[0]


def test_short_decode_uses_dense_cache_after_long_request(monkeypatch):
    model = _model(budget=64)
    capacities = []
    init = model.init_kv_cache

    def record(batch, cap, *args):
        capacities.append(cap)
        return init(batch, cap, *args)

    monkeypatch.setattr(model, "init_kv_cache", record)
    _generate(model, prompt=LINE * 14, length=3)
    _generate(model, length=3)
    assert capacities == [4096, 64]
    assert model.cache_capacity(32, {"capacity": 4096}) == 4096
    borrow = model.model._borrow_resident_kv_cache
    long = borrow(1, 4096, torch.device("cpu"), torch.bfloat16)
    short = borrow(1, 64, torch.device("cpu"), torch.bfloat16)
    assert short is not long and short.caches[1].capacity == 64


@pytest.mark.parametrize("batch", [4, 8, 16])
def test_slot_metadata_staged_once_with_independent_lengths(batch):
    model = _model()
    target = model.model
    x = torch.zeros(batch, 1, 4, 128)
    freqs = (torch.ones(batch, 1, 32),)
    lengths = torch.arange(batch, dtype=torch.int32) + 1
    ple = torch.randn(batch, 1, 64)
    ids = torch.arange(batch, dtype=torch.long).view(-1, 1)
    tokens, staged_lengths = model._stage_slot_inputs(ids, lengths, x.device)
    assert torch.equal(tokens, ids) and torch.equal(staged_lengths, lengths)
    assert tokens.untyped_storage().data_ptr() == staged_lengths.untyped_storage().data_ptr()

    def stage():
        decode = dict(graph_kv_pos=lengths - 1, graph_kv_seqlen=lengths,
                      graph_rope_pos=(lengths - 1)[:, None].expand(-1, 3).contiguous())
        return target._get_decode_graph_buffers(x, freqs, decode, ple, None, {}, False)[1]

    shared = stage()
    lengths.add_(2)
    ple.add_(1)
    assert stage() is shared
    assert torch.equal(shared["decode"]["graph_kv_pos"], lengths - 1)
    assert torch.equal(shared["decode"]["graph_kv_seqlen"], lengths)
    assert torch.equal(shared["decode"]["graph_rope_pos"][:, 2], lengths - 1)
    assert torch.equal(shared["ple"], ple)


def test_g32_head_requires_explicit_screening(monkeypatch):
    model = _model(dtype=torch.bfloat16)
    head = model.model.lm_head
    adapter = ops.W8A8G32LinearAdapter.from_float_weight(head.weight.detach(), group_size=32)
    config = json.dumps(dict(format="w8a8_g32", group_size=32, scale_is_amax=True))
    head.load_state_dict({
        "weight": adapter.qweight, "weight_scale": adapter.w_amax_f16,
        "comfy_quant": torch.tensor(list(config.encode()), dtype=torch.uint8),
    })
    assert head.weight.dtype == torch.int8
    expected = _generate(model, temperature=0)
    assert _generate(model, mtp=3, temperature=0) == expected
    assert model.model._screened_head is None

    # Only the policy sees simulated CUDA metadata. No backend is initialized.
    device = SimpleNamespace(type="cuda")
    weight = SimpleNamespace(device=device, dtype=torch.int8, is_contiguous=lambda: True,
                             is_inference=lambda: False, _version=0, data_ptr=lambda: 1)
    fake = torch.nn.Module()
    fake.weight, fake.bias, fake._dp4a_w_amax = weight, None, weight
    model.model.lm_head = fake
    monkeypatch.setattr(ops, "resolve_comfy_kitchen_nvrtc_op", lambda name, dev: lambda *args: args)
    monkeypatch.setattr(ops, "is_g32_prequant_eligible", lambda mod, dev: mod is fake)
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_bf16_reduced_precision_reduction=False))
    model._configure_screening(device, torch.bfloat16, True)
    assert model.model._screened_head is None
    model._configure_screening(device, torch.bfloat16, True, allow_quantized=True)
    assert model.model._screened_head is not None


def _simulate_capture(monkeypatch, target, batch, width):
    stream = SimpleNamespace(wait_stream=lambda other: None)
    calls = []
    monkeypatch.setattr(target, "_get_graph_capture_stream", lambda dev: stream)
    monkeypatch.setattr(target, "_get_graph_pool", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: calls.append(1)))
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t.shape == (batch, width, 4, 128)))
    return calls


@pytest.mark.parametrize("width", range(2, 9))
def test_verify_block_plan_with_ple_qsa_and_next_block_tap(monkeypatch, width):
    # Execute capture bodies on CPU. Replay records launches only.
    model = _model(dtype=torch.bfloat16)
    target = model.model
    cache = model.create_cache(max_seq_len=64)
    kv, ple = cache["caches"], cache["ple_state"]
    model.forward_logits(torch.tensor([PROMPT]), cache)
    calls = _simulate_capture(monkeypatch, target, 1, width)
    seen = []
    draft_tail = None
    if width in (4, 6, 8):
        def record(cache, model, proposals, ids, predictions, taps, start, **kwargs):
            seen.append((ids, predictions, taps[0], start))

        draft = torch.nn.Module()
        draft.verify_tail = record
        draft_tail = qwen4._DFlash2Tail(draft, torch.empty(0), target, torch.empty(1, width - 1), ())
    tokens = list(range(1, width + 1))
    taps = {0: torch.empty(1, width, 128, dtype=torch.bfloat16)}
    counters = target.execution_counters
    for step in range(3):
        before = ple.index
        logits, ids, _, commit = target._run_eager_verify_step(
            tokens, kv, ple, torch.device("cpu"), torch.bfloat16, tap_outs=taps, counters=counters,
            draft_tail=draft_tail,
        )
        assert ids.shape == (width,) and torch.equal(ids, logits.argmax(-1))
        assert ple.index == before and all(c.index == before for c in kv)
        if step < 2:
            commit(1)
            assert ple.index == before + 1 and ple.token_history[-1] == tokens[0]
        else:
            assert target._fast_token_plan is not None
            assert target._last_decode_tail_ctx[2]["taps"][0] is taps[0]
    assert len(calls) == 6
    assert counters.graph_block_captures == counters.graph_block_replays == 2
    assert counters.tail_graph_captures == counters.tail_graph_replays == 1
    assert counters.graph_block_eager_fallbacks == 0
    assert not target._whole_verify_graphs

    if draft_tail is not None:
        assert len(seen) == 2  # Warmup and capture, no Python call during replay.
        ids, predictions, tap, start = seen[-1]
        shared = target._last_decode_tail_ctx[2]
        assert ids is shared["ids"] and tap is shared["taps"][0]
        assert start.data_ptr() == shared["positions"].data_ptr()
        assert predictions.data_ptr() == target._tail_graph["static_next_tok"].data_ptr()


@pytest.mark.parametrize("batch", [1, 4, 8, 16])
def test_token_replay_skips_block_prefetch(monkeypatch, batch):
    model = _model(dtype=torch.bfloat16)
    target = model.model
    cache = model.create_cache(batch_size=batch, max_seq_len=64)
    model.forward_logits(torch.tensor([PROMPT] * batch), cache)
    calls = _simulate_capture(monkeypatch, target, batch, 1)
    for step in range(3):
        if step == 2:
            def unexpected_queue(*args, **kwargs):
                pytest.fail("Block replay should reuse the token plan")
            monkeypatch.setattr(qwen4.comfy.model_prefetch, "prefetch_queue_pop", unexpected_queue)
        lengths = len(PROMPT) + step + 1 - torch.arange(batch).remainder(2)
        model.forward_logits(torch.full((batch, 1), step + 1), cache, seq_lens=lengths if batch > 1 else None)
    assert target._fast_token_plan is not None and len(calls) == 4
    shared = target._last_decode_tail_ctx[2]
    assert torch.equal(shared["decode"]["graph_kv_seqlen"], lengths)
    assert cache["ple_state"].index == len(PROMPT) + 3
    assert all(c.index == len(PROMPT) + 3 for c in cache["caches"])


@pytest.mark.parametrize("depth", [1, 3, 7])
def test_mtp_chain_uses_one_graph_and_device_tokens(monkeypatch, depth):
    model = _model(dtype=torch.bfloat16)
    dev = torch.device("cpu")
    kv = model._borrow_mtp_kv_cache(64, dev, model.dtype)
    hidden = torch.zeros(1, 1, 4, 128, dtype=model.dtype)
    calls = _simulate_capture(monkeypatch, model.model, 1, 1)
    positions = []

    def step(token, state, pos, length, rope, arange, table, kv, dtype, logits, output, next_state):
        positions.append((int(pos), int(length), int(rope[0])))
        if output is not None:
            output.copy_(token + 1)
            next_state.copy_(state + 1)

    monkeypatch.setattr(model, "_mtp_draft_graph_body", step)
    for i in range(3):
        _, ids, out = model._run_mtp_graph(((), {}), torch.tensor([5]), hidden, 9, kv, depth, None)
        assert ids.tolist() == list(range(5, 6 + depth))
        assert torch.equal(out, hidden + depth)
    assert positions == [(i, i + 1, 9 + i % depth) for i in range(2 * depth)]
    assert len(calls) == 2 and kv.index == 3 * depth
    model._run_mtp_graph(((), {}), ids[-1:], hidden, 12, kv, 0, None)
    assert kv.index == 3 * depth + 1
    model.invalidate_vbar_cuda_graphs()
    assert model._mtp_draft_graph is model._mtp_sync_warmed is None


def test_dflash_widths_reuse_block_and_tail_graphs(monkeypatch):
    model = _model(dtype=torch.bfloat16)
    target = model.model
    cache = model.create_cache(max_seq_len=128)
    model.forward_logits(torch.tensor([PROMPT]), cache)
    draft = torch.nn.Module()
    draft.verify_tail = lambda *args, **kwargs: None
    tails = {w: qwen4._DFlash2Tail(draft, torch.empty(0), target, torch.empty(1, w - 1), ()) for w in (4, 6, 8)}
    for width in (8, 6, 4, 6, 8, 4, 8, 6, 4):
        _simulate_capture(monkeypatch, target, 1, width)
        tokens = torch.arange(width)
        _, _, _, commit = target._run_eager_verify_step(
            tokens.tolist(), cache["caches"], cache["ple_state"], tokens.device, model.dtype,
            tap_outs={0: torch.empty(1, width, 128, dtype=model.dtype)}, draft_tail=tails[width],
            device_tokens=tokens, counters=target.execution_counters,
        )
        commit(1)
    counters = target.execution_counters
    assert counters.tail_graph_captures == counters.tail_graph_replays == 3
    assert counters.graph_block_captures == counters.graph_block_replays == 6
    assert counters.graph_block_eager_fallbacks == 0
    assert target.invalidate_cuda_graphs() == 9
    assert not target._other_tails


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@torch.inference_mode()
def test_slot_graph_body_and_metadata(monkeypatch, batch):
    model = _model(dtype=torch.bfloat16)
    target = model.model
    device = torch.device("cpu")
    cache, reference = [model.create_cache(batch, 64) for _ in range(2)]
    for state in (cache, reference):
        model.forward_logits(torch.tensor([PROMPT] * batch), state)
    kv, ple = cache["caches"], cache["ple_state"]
    calls = _simulate_capture(monkeypatch, target, batch, 1)
    for step in range(3):
        ids = torch.arange(batch)[:, None] + step + 7
        lengths = len(PROMPT) + step + 1 - torch.arange(batch) % 4
        model._stage_slot_inputs(ids, lengths, device)
        if not step:
            buffers = target._slot_buffers
            buffers.update(warmed=False, table=target._get_rope_cos_sin_table(device, 64))
        assert target._slot_buffers is buffers
        assert torch.equal(buffers["meta"], torch.stack((ids[:, 0], lengths, lengths - 1, torch.arange(batch))))
        logits, tokens = model._run_slot_graph(kv, ple, ids.tolist())
        if step < 2:
            target.enable_block_cuda_graphs = False
            expected, _ = model.forward_logits(ids, reference, seq_lens=lengths)
            target.enable_block_cuda_graphs = True
            torch.testing.assert_close(logits, expected, rtol=0, atol=0)
            assert torch.equal(tokens, expected.argmax(-1))
            assert ple.token_history == reference["ple_state"].token_history
    assert all(c.index == len(PROMPT) + 3 for c in [*kv, ple])
    assert len(calls) == 2
    assert target.execution_counters.whole_graph_captures == target.execution_counters.whole_graph_replays == 1
    model.invalidate_vbar_cuda_graphs()
    assert target._slot_buffers is None


def test_slot_graph_excludes_dynamic_weights(monkeypatch):
    model = _model(dtype=torch.bfloat16)
    cache = model.create_cache(2, 64)
    model.forward_logits(torch.tensor([PROMPT] * 2), cache)
    kv, ple = cache["caches"], cache["ple_state"]
    device = torch.device("cpu")
    model._stage_slot_inputs(torch.ones(2, 1, dtype=torch.long), torch.tensor([16, 15]), device)
    monkeypatch.setattr(model.model, "_validate_whole_model_graph_eligibility", lambda *args: (0, 0, 0, 0, 64))
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    assert model._resident_slots(device, kv, ple)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
    assert not model._resident_slots(device, kv, ple)
    monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", False)
    model.model.layers[0]._v_block = object()
    assert not model._resident_slots(device, kv, ple)


@CUDA
@pytest.mark.parametrize("batch", [2, 4, 8, 16])
@torch.inference_mode()
def test_cuda_resident_slot_graph_readback(batch):
    model = _model("cuda:0")
    target = model.model
    cache, reference = [model.create_cache(batch, 64) for _ in range(2)]
    for state in (cache, reference):
        model.forward_logits(torch.tensor([PROMPT] * batch, device="cuda:0"), state)
    for i in range(5):
        tokens = (torch.arange(batch) + 7 + i)[:, None]
        lengths = len(PROMPT) + i + 1 - torch.arange(batch) % 4
        target.enable_block_cuda_graphs = False
        expected, _ = model.forward_logits(tokens, reference, seq_lens=lengths)
        target.enable_block_cuda_graphs = True
        assert model.decode_slots(tokens, cache, lengths) == expected[:, 0].argmax(-1).tolist()
    assert target.execution_counters.whole_graph_captures == 1
    assert target.execution_counters.whole_graph_replays == 3
    assert not target._block_graphs
    assert model.invalidate_cuda_graphs() == 1
    assert target._slot_buffers is None


def test_prefix_graphs_follow_verify_buffers_and_writable_state(monkeypatch):
    model = _model(dtype=torch.bfloat16)
    target = model.model
    cache = model.create_cache(1, 64)
    kv = cache["caches"][0]
    device = torch.device("cpu")
    launches = _simulate_capture(monkeypatch, target, 1, 4)
    captured = []
    commits = [(kv, lambda conv, recurrent, inputs, count: captured.append(count), ())]
    for width in (4, 6):
        shared = {"padded": None, "positions": torch.empty(width)}
        target._decode_graph_buffers[width] = shared
        target._block_graphs[width] = {"shared_key": width}
        target._commit_block_prefix(shared, commits, None, 1, device)
        target._commit_block_prefix(shared, commits, None, width, device)
    assert captured == list(range(1, 5)) + list(range(1, 7))
    assert len(launches) == 4
    target._invalidate_block_graph(4)
    assert "commit_graphs" not in target._decode_graph_buffers[4]
    assert len(shared["commit_graphs"]) == 6
    kv.key = kv.key.clone()
    target._commit_block_prefix(shared, commits, None, 2, device)
    assert len(captured) == 16
    assert len(launches) == 5


@torch.inference_mode()
def test_mtp_chain_matches_individual_draft_steps(monkeypatch):
    model = _model(dtype=torch.bfloat16)
    device = torch.device("cpu")
    hidden = torch.randn(1, 1, 4, 128, dtype=model.dtype)
    token = torch.tensor([[17]])
    kv = model._borrow_mtp_kv_cache(64, device, model.dtype)
    _, ids, state = model._run_mtp_graph(((), {}), token, hidden, 0, kv, 3, None)
    expected_ids = [17]
    init = model.mtp.layers[0].self_attn.init_kv_cache
    eager = init(1, 64, device, model.dtype, {}, storage_device=device)
    reference = init(1, 64, device, model.dtype, {}, storage_device=device)
    eager_state = expected_state = hidden
    table = model.model._get_rope_cos_sin_table(device, 64)
    for step in range(3):
        pos = torch.tensor([step], dtype=torch.int32)
        output = torch.empty_like(token)
        next_state = torch.empty_like(hidden)
        model._mtp_draft_graph_body(
            token, expected_state, pos, pos + 1, pos.expand(3), None, table, reference, model.dtype,
            hidden.new_empty((1, model.model.vocab_size)), output, next_state,
        )
        _, token, eager_state = model._run_eager_mtp_draft_step(token, eager_state, step, eager, device, model.dtype)
        assert torch.equal(token, output)
        expected_ids.append(int(token))
        expected_state = next_state
    assert ids.tolist() == expected_ids
    assert torch.equal(state, expected_state)
    assert torch.equal(kv.key[:, :, :3], reference.key[:, :, :3])


    monkeypatch.setattr(model, "_mtp_tail", lambda *args: contextlib.nullcontext(((), {})))
    target = torch.randn(1, 4, 4, 128, dtype=model.dtype)
    predictions = torch.tensor([5, 6, 7, 8])
    saved_key = reference.key[:, :, :3].clone()
    saved_value = reference.value[:, :, :3].clone()
    for count in (1, 2, 3, 4):
        reference.key[:, :, :3].copy_(saved_key)
        reference.value[:, :, :3].copy_(saved_value)
        model._clear_mtp_graphs()
        kv.key[:, :, :3].copy_(reference.key[:, :, :3])
        kv.value[:, :, :3].copy_(reference.value[:, :, :3])
        got = model._draft_after_verify(ids, predictions, target, torch.tensor([count]), kv, 0, 0, None)
        model._clear_mtp_graphs()
        if count == 4:
            reference.index = 3
            model._run_mtp_graph(((), {}), ids[-1:], target[:, 2:3], 3, reference, 0, None)
        reference.index = count
        _, expected, _ = model._run_mtp_graph(
            ((), {}), predictions[count - 1:count], target[:, count - 1:count], count, reference, 3, None,
        )
        assert torch.equal(got, expected)
        assert torch.equal(kv.key[:, :, :count + 3], reference.key[:, :, :count + 3])


def test_packed_verification_readback(monkeypatch):
    host = torch.empty(16, dtype=torch.long)
    copies = []
    waits = []
    copy = torch.Tensor.copy_

    def record(dst, src, non_blocking):
        copies.append((dst.data_ptr(), non_blocking))
        return copy(dst, src)

    monkeypatch.setattr(torch.Tensor, "copy_", record)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: waits.append(1)))
    tokens, proposals = qwen4._read_speculation(host, torch.tensor([3]), torch.arange(8), torch.arange(7)[None])
    assert tokens == [0, 1, 2] and proposals == list(range(7))
    assert copies == [(host.data_ptr(), True)] and waits == [1]
