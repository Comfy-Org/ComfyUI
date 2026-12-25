"""CPU checks for Qwen4 DFlash2 context, proposals, verification and eviction."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import safetensors.torch
import torch

from comfy.cli_args import args

args.cpu = True

import comfy.model_management
import comfy.model_patcher
import comfy.model_state
import comfy.ops
from comfy.text_encoders.qwen4 import Qwen4, _DFlash2Tail, attach_qwen4_execution_counters
from comfy.text_encoders.qwen4_dflash2 import DFlash2Config, Qwen4DFlash2Drafter, load_dflash2_weights


TINY = DFlash2Config(hidden_size=32, intermediate_size=64, vocab_size=64, num_attention_heads=4,
                     head_dim=8, mask_token_id=63, sliding_window=12, selector_rank=8,
                     conv_group_size=4, target_layer_ids=(0, 1, 2, 3, 4))
PROMPT = [2, 7, 11, 17, 4, 6]
WIDTHS = (4, 6, 8)


def _model(layers=6, with_qsa=True):
    torch.manual_seed(247)
    config = dict(hidden_size=32, intermediate_size=64, vocab_size=64, hc_lowrank=8,
                  num_hidden_layers=layers, layer_types=["full_attention" if with_qsa and i % 4 == 3 else "linear_attention"
                                                       for i in range(layers)],
                  num_attention_heads=2, num_key_value_heads=1, head_dim=32, mrope_section=[2, 1, 1],
                  indexer_n_heads=2, indexer_head_dim=16, indexer_budget=12,
                  linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8,
                  linear_value_head_dim=8, ple_layer_idx=1, ple_conv_kernel_size=3,
                  ple_n_heads=2, ple_head_dim=8, ple_shard_sizes=[64, 64], ple_eos_token_id=62,
                  stop_tokens=[], mtp=True)
    model = Qwen4(config, torch.float32, "cpu", ops=comfy.ops.manual_cast)
    model.dflash2 = Qwen4DFlash2Drafter(TINY)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "dflash2" in name and "norm" in name:
                p.fill_(1)
            else:
                p.normal_(std=0.09)
        for name, b in model.dflash2.named_buffers():
            if "base_kernel" in name:
                b.normal_(std=0.3)
        ple = model.model.layers[1].ple.ple_embedding
        ple.layer_multipliers.copy_(torch.tensor([3, 7, 13]))
        ple.ngram_heads_vocab_sizes.fill_(64)
        ple.ngram_heads_offsets[1] = 64
    return model


def _generate(model, limit, **kwargs):
    ids = torch.tensor([PROMPT])
    return model.generate(model.model.embed_tokens(ids), initial_input_ids=ids, do_sample=False,
                          execution_dtype=torch.float32, max_length=limit, **kwargs)


def _raw_weights(draft):
    return {k.removesuffix(".weight") if "codebook" in k else k: v for k, v in draft.state_dict().items()}


@torch.no_grad()
def test_radixark_checkpoint():
    raw_path = os.environ.get("COMFY_TEST_DFLASH2_PATH", "")
    path = Path(raw_path) if raw_path else None
    if path is None or not path.exists() or path.stat().st_size < 790326352:
        pytest.skip("Optional RadixArk checkpoint is unavailable")
    config = json.loads(path.with_name("config.json").read_text())
    target = Qwen4({}, torch.bfloat16, "meta", ops=comfy.ops.manual_cast)
    target.load_dflash2_weights(path, dflash2_quant="bf16")
    draft = target.dflash2
    c = draft.config
    for name in ("hidden_size", "num_hidden_layers", "vocab_size", "intermediate_size", "sliding_window",
                 "head_dim", "num_attention_heads", "num_key_value_heads", "rope_theta", "rms_norm_eps"):
        assert getattr(c, name) == config[name]
    for name in ("mask_token_id", "conv_group_size", "selector_rank", "selector_top_k"):
        assert getattr(c, name) == config["dflash_config"][name]
    assert list(c.target_layer_ids) == config["dflash_config"]["target_layer_ids"]
    weights = _raw_weights(draft)
    assert len(weights) == 81 and sum(t.numel() for t in weights.values()) == 395158784
    with safetensors.safe_open(path, framework="pt", device="cpu") as f:
        assert set(f.keys()) == set(weights)
        for key, tensor in weights.items():
            assert list(tensor.shape) == f.get_slice(key).get_shape()
            assert tensor.dtype == torch.bfloat16
    cache = draft.new_cache("cpu", torch.bfloat16)
    taps = draft.tap_buffers(3, "cpu", torch.bfloat16)
    for t in taps.values():
        t.normal_()
    draft.append_context(cache, taps, 0)
    out = draft(torch.randn(1, 8, 2048, dtype=cache.dtype), cache, 3)
    assert out.shape == (1, 8, 2048) and out.isfinite().all()
    target.load_dflash2_weights(path, dflash2_quant="w8a8_g32")
    packed = target.dflash2
    size = sum(t.nbytes for t in (*packed.parameters(), *packed.buffers()))
    for table in (packed.candidate_selector.predecessor_codebook, packed.candidate_selector.successor_codebook):
        assert table.quant_format == "int8_tensorwise"
        size += table.weight.params.scale.nbytes
    assert 390 < size / 2**20 < 400
    assert sum(getattr(m, "quant_format", None) == "w8a8_g32" for m in packed.modules()) == 47
    target.load_dflash2_weights(None)
    assert target.dflash2 is None


@torch.no_grad()
def test_next_block_attention_inputs():
    model = _model(37, with_qsa=False)
    target = model.model
    keys = DFlash2Config().target_layer_ids
    assert keys == (19, 23, 27, 31, 35)
    captured = {}
    old = {}
    for key, index in zip(keys, (20, 24, 28, 32, 36)):
        def observe_input(module, inputs, key=key):
            captured[key] = inputs[0].clone()

        def observe_output(module, inputs, output, key=key):
            old[key] = target.hyper_connection_mixer.pre_mix(output[0])[0].clone()

        target.layers[index].linear_attn.register_forward_pre_hook(observe_input)
        target.layers[key].register_forward_hook(observe_output)
    cache = model.create_cache(max_seq_len=16)
    for mode in ("prefill", "eager", "graph_body"):
        ids = PROMPT if mode == "prefill" else [1, 2, 3, 4]
        taps = {k: torch.empty(1, len(ids), 32) for k in keys}
        captured.clear()
        old.clear()
        if mode == "prefill":
            target(torch.tensor([ids]), past_key_values=cache["caches"], ple_state=cache["ple_state"],
                   tap_outs=taps)
        elif mode == "eager":
            target._run_eager_verify_step(ids, cache["caches"], cache["ple_state"],
                                          torch.device("cpu"), torch.float32, tap_outs=taps)
        else:
            positions = torch.arange(4)
            target._whole_verify_forward_body(
                4, torch.tensor([ids]), positions, positions + 1, positions[:, None].expand(4, 3),
                None, None, None, torch.zeros(4, 2, 4), cache["caches"], None, torch.float32, [],
                torch.empty(4, 64), torch.empty(4, dtype=torch.long), torch.empty(1, 4, 4, 32),
                torch.empty(1, 4, 32), taps,
            )
        for key in keys:
            assert torch.equal(taps[key], captured[key])
            assert not torch.allclose(taps[key], old[key])


@torch.no_grad()
def test_selector_uses_previous_choice_and_top_k():
    selector = _model().dflash2.candidate_selector
    selector.hidden_projection.weight.fill_(1 / 32)
    selector.predecessor_codebook.weight.zero_()
    selector.successor_codebook.weight.zero_()
    selector.predecessor_codebook.weight[3, 0] = 1
    selector.predecessor_codebook.weight[7, 1] = 1
    selector.successor_codebook.weight[7, 0] = 12
    selector.successor_codebook.weight[9, 1] = 12
    selector.successor_codebook.weight[20].fill_(100)
    logits = -torch.arange(64, dtype=torch.float32).expand(1, 3, 64)
    tokens = selector(torch.ones(1, 3, 32), logits, torch.tensor([[3]]))
    assert tokens.tolist() == [[7, 9, 0]]


@pytest.mark.parametrize("width", WIDTHS)
@torch.no_grad()
def test_parallel_causal_draft(width):
    model = _model()
    d = model.dflash2
    cache = d.new_cache("cpu", torch.float32)
    taps = {k: torch.randn(1, 12, 32) for k in TINY.target_layer_ids}
    d.append_context(cache, taps, 5)
    x = torch.randn(1, width, 32)
    before = cache.clone()
    out = d(x, cache, 17)
    assert out.shape == (1, width, 32)
    assert out.isfinite().all()
    torch.testing.assert_close(out[:, :3], d(x[:, :3], cache, 17))
    assert not torch.allclose(out, d(x, torch.zeros_like(cache), 17))
    calls = []
    d.register_forward_pre_hook(lambda m, inputs: calls.append(inputs[0].clone()))
    proposal = d.draft(torch.tensor([[7]]), width, cache, 17, model.model)
    assert proposal.shape == (1, width - 1)
    assert len(calls) == 1
    assert torch.equal(calls[0], model.model.embed_tokens(torch.tensor([[7] + [63] * (width - 1)])))
    assert torch.equal(cache, before)


@pytest.mark.parametrize("width,accepted", [(w, n) for w in WIDTHS for n in range(w)])
@torch.no_grad()
def test_every_acceptance_length(monkeypatch, width, accepted):
    model = _model()
    ref_state = comfy.model_state.ModelState()
    state = comfy.model_state.ModelState()
    limit = width + 6
    ref = _generate(model, limit, mtp=False, model_state=ref_state)
    d = model.dflash2
    commits = []
    append = d.append_context

    def record(cache, taps, start):
        commits.append((start, taps[0].shape[1]))
        append(cache, taps, start)

    def forced(anchor, w, cache, start, target):
        assert w == width
        offset = start - len(PROMPT) + 1
        assert anchor.item() == ref[offset - 1]
        proposals = ref[offset:offset + w - 1]
        if offset == 1 and accepted < w - 1:
            proposals[accepted] = (proposals[accepted] + 1) % TINY.vocab_size
        return torch.tensor([proposals])

    monkeypatch.setattr(d, "draft", forced)
    monkeypatch.setattr(d, "append_context", record)
    got = _generate(model, limit, spec_mode="dflash2", dflash2_block_size=width, model_state=state)
    assert commits[:2] == [(0, len(PROMPT)), (len(PROMPT), accepted + 1)]
    assert got == ref
    for name in ("length", "position", "pending", "caches"):
        assert state.metadata[name] == ref_state.metadata[name]

    length = state.metadata["length"]
    for key, actual in state.patcher.model.state_dict().items():
        expected = ref_state.patcher.model.state_dict()[key]
        if key.startswith("layers.3."):
            # Only the occupied portion of the sparse attention cache is live.
            if "pos_raw" in key:
                actual, expected = actual[:, :length], expected[:, :length]
            else:
                count = length // 4 if "k_pool" in key else length
                actual, expected = actual[..., :count, :], expected[..., :count, :]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    # Exercise the device-only commit logic across the end of a full ring.
    monkeypatch.undo()
    start = 23
    cache = torch.randn_like(d.new_cache("cpu", torch.float32))
    expected = cache.clone()
    taps = {i: torch.randn(1, width, 32) for i in TINY.target_layer_ids}
    ids = torch.arange(width, dtype=torch.int32)[None]
    pred = torch.arange(1, width + 1)
    pred[accepted] = 32
    output = torch.empty(1, width - 1, dtype=torch.long)
    tail = _DFlash2Tail(d, cache, model.model, output, ())
    tail(ids, pred, taps, torch.tensor([start], dtype=torch.int32))
    assert tail.accepted.tolist() == [accepted + 1]
    append(expected, {i: t[:, :accepted + 1] for i, t in taps.items()}, start)
    torch.testing.assert_close(cache, expected)
    assert torch.equal(output, d.draft(torch.tensor([[32]]), width, expected, start + accepted + 1, model.model))


@torch.no_grad()
def test_adaptation_penalties_and_fallback(monkeypatch):
    model = _model()
    counters = attach_qwen4_execution_counters(model)
    penalties = dict(repetition_penalty=1.3, presence_penalty=0.25, initial_tokens=PROMPT)
    ref = _generate(model, 24, mtp=False, **penalties)
    assert _generate(model, 24, spec_mode="dflash2", **penalties) == ref
    assert counters.dflash2_steps > 0 and counters.mtp_steps == 0
    widths = []

    def forced(anchor, width, cache, start, target):
        widths.append(width)
        offset = start - len(PROMPT) + 1
        proposed = ref[offset:offset + width - 1]
        if len(widths) <= 8:
            proposed[0] = (proposed[0] + 1) % TINY.vocab_size
        return torch.tensor([proposed])

    monkeypatch.setattr(model.dflash2, "draft", forced)
    assert _generate(model, 24, spec_mode="dflash2", dflash2_block_size=8, dflash2_adaptive_width=True, **penalties) == ref
    assert widths[:9] == [8] * 8 + [4]
    for width in WIDTHS:
        widths.clear()
        assert _generate(model, 24, spec_mode="dflash2", dflash2_block_size=width, **penalties) == ref
        assert len(widths) > 2 and set(widths) == {width}
    with pytest.raises(ValueError, match="dflash2_block_size"):
        _generate(model, 10, spec_mode="dflash2", dflash2_block_size=5)
    model.load_dflash2_weights(None)
    assert _generate(model, 24, spec_mode="dflash2", **penalties) == ref
    assert counters.mtp_steps > 0


@torch.no_grad()
def test_stop_in_accepted_prefix(monkeypatch):
    model = _model()
    ref = _generate(model, 12, mtp=False)
    stop = ref[3]
    assert stop not in ref[:3]
    monkeypatch.setattr(model.dflash2, "draft", lambda *args: torch.tensor([ref[1:8]]))
    state = comfy.model_state.ModelState()
    assert _generate(model, 12, spec_mode="dflash2", stop_tokens=[stop], model_state=state) == ref[:4]
    assert state.metadata["pending"] == [stop]
    assert state.metadata["length"] == len(PROMPT) + 3
    assert state.metadata["caches"][-1]["token_history"] == ref[1:3]


@torch.no_grad()
def test_quantized_safetensors(tmp_path):
    draft = _model().dflash2
    state = _raw_weights(draft)
    state["fc.weight"] = state["fc.weight"].to(torch.float8_e4m3fn)
    state["fc.weight_scale"] = torch.tensor(0.5)
    key = "layers.0.mlp.down_proj"
    packed = comfy.ops.QuantizedTensor.from_float(state[key + ".weight"], "TensorCoreNVFP4Layout")
    state[key + ".weight"] = packed._qdata
    state[key + ".weight_scale"] = packed._params.block_scale
    state[key + ".weight_scale_2"] = packed._params.scale
    formats = {"fc": {"format": "float8_e4m3fn"}, key: {"format": "nvfp4"}}
    metadata = {"_quantization_metadata": json.dumps({"layers": formats})}
    path = tmp_path / "quant.safetensors"
    safetensors.torch.save_file(state, path, metadata=metadata)
    loaded = load_dflash2_weights(path, config=TINY, dtype=torch.float32)
    torch.testing.assert_close(loaded.layers[0].mlp.down_proj.weight.dequantize(), packed.dequantize())
    assert isinstance(loaded.fc.weight, comfy.ops.QuantizedTensor)
    torch.testing.assert_close(loaded.fc.weight.dequantize(), state["fc.weight"].float() * 0.5)
    assert torch.equal(loaded.candidate_selector.predecessor_codebook.weight, state["candidate_selector.predecessor_codebook"])
    cache = loaded.new_cache("cpu", torch.float32)
    loaded.append_context(cache, {i: torch.randn(1, 2, 32) for i in TINY.target_layer_ids}, 0)
    assert loaded(torch.randn(1, 8, 32), cache, 2).isfinite().all()
    state.pop("layers.1.self_attn.q_proj.weight")
    safetensors.torch.save_file(state, path, metadata=metadata)
    with pytest.raises(ValueError, match="layers.1.self_attn.q_proj"):
        load_dflash2_weights(path, config=TINY, dtype=torch.float32)


@torch.no_grad()
def test_dynamic_unload_and_invalidation(monkeypatch):
    model = _model()
    units, _ = model.get_dynamic_vram__units()
    assert all(layer in units for layer in model.dflash2.layers)
    calls = []
    graph = SimpleNamespace(reset=lambda: calls.append("reset"))
    model.model._whole_verify_graphs[8] = {"graph": graph, "commit_graphs": [graph]}
    taps = model.dflash2.tap_buffers(8, "cpu", torch.float32)
    tap = weakref.ref(taps[0])
    model.model._whole_verify_warmed[8] = {"static_tap_outs": taps}
    del taps
    # Run the real unload path with a stand-in for the device allocator.
    patcher = SimpleNamespace(model=model, load_device=torch.device("meta"),
                              _vbar_get=lambda: SimpleNamespace(loaded_size=lambda: 100, free_memory=lambda amount: amount))
    assert comfy.model_patcher.ModelPatcherDynamic.partially_unload(patcher, torch.device("cpu"), 100) == 100
    assert calls == ["reset", "reset"] and tap() is None
    assert not model.model._whole_verify_graphs and not model.model._whole_verify_warmed
    caches = []
    new_cache = model.dflash2.new_cache

    def record(*args):
        cache = new_cache(*args)
        caches.append(weakref.ref(cache))
        return cache

    monkeypatch.setattr(model.dflash2, "new_cache", record)
    model.persist_cuda_graphs = True
    _generate(model, 12, spec_mode="dflash2")
    assert len(caches) == 1 and caches[0]() is None
    assert model.invalidate_cuda_graphs() == 0


@pytest.mark.skipif(os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
                    reason="CUDA required for DFlash2 graph replay")
@pytest.mark.parametrize("quant", ["bf16", "w8a8_g32"])
@pytest.mark.parametrize("width", WIDTHS)
@torch.no_grad()
def test_draft_tail_graph_replay(width, quant, tmp_path):
    device = torch.device("cuda:0")
    model = _model()
    path = tmp_path / "draft.safetensors"
    safetensors.torch.save_file(_raw_weights(model.dflash2.bfloat16()), path)
    d = load_dflash2_weights(path, config=TINY, dflash2_quant=quant).to(device)
    model.model.embed_tokens.to(device=device, dtype=torch.bfloat16)
    model.model.lm_head.to(device=device, dtype=torch.bfloat16)
    assert d.graph_safe(device)
    cache = d.new_cache(device, torch.bfloat16)
    taps = d.tap_buffers(width, device, cache.dtype)
    for tensor in taps.values():
        tensor.normal_()
    ids = torch.arange(width, device=device, dtype=torch.int32)[None]
    pred = torch.arange(1, width + 1, device=device)
    start = torch.tensor([0], device=device, dtype=torch.int32)
    output = torch.empty(1, width - 1, device=device, dtype=torch.long)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        d.verify_tail(cache, model.model, output, ids, pred, taps, start)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        d.verify_tail(cache, model.model, output, ids, pred, taps, start)
    for accepted in range(width):
        cache.normal_()
        expected = cache.clone()
        start.fill_(23 + accepted)
        pred.copy_(ids[0] + 1)
        pred[accepted] = 32
        graph.replay()
        eager = torch.empty_like(output)
        d.verify_tail(expected, model.model, eager, ids, pred, taps, start)
        torch.testing.assert_close(cache, expected)
        assert torch.equal(output, eager)
    graph.reset()


def test_quantize_draft_on_load(tmp_path):
    model = _model()
    draft = model.dflash2
    path = tmp_path / "draft.safetensors"
    safetensors.torch.save_file({k: v.bfloat16() for k, v in _raw_weights(draft).items()}, path)
    packed = load_dflash2_weights(path, config=TINY, dtype=torch.float32, dflash2_quant="w8a8_g32")
    assert packed.fc.weight.dtype == torch.int8
    assert packed.fc._dp4a_w_amax.shape == (32, 5)
    assert all(layer.self_attn.q_proj.quant_format == "w8a8_g32" for layer in packed.layers)
    x = torch.randn(1, 6, 160)
    torch.testing.assert_close(packed.fc(x), draft.fc(x), atol=0.04, rtol=0.01)
    model.dflash2 = packed
    model.requires_grad_(False)
    reference = _generate(model, 12, mtp=False)
    for width in WIDTHS:
        assert _generate(model, 12, spec_mode="dflash2", dflash2_block_size=width) == reference
    assert load_dflash2_weights(path, config=TINY, dflash2_quant="bf16").fc.weight.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="dflash2_quant"):
        load_dflash2_weights(path, config=TINY, dflash2_quant="unknown")
