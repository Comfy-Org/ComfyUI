"""Self-contained unit tests for Muse-Glimmer-1.5-30B text encoder, per-block graphs, and bundled DFlash2."""

import dataclasses
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True
    torch.set_num_threads(2)

import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_prefetch  # noqa: E402
import comfy.model_state  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.text_encoders import dflash, llama, muse_glimmer as muse  # noqa: E402
from comfy.text_encoders.dflash import DFlash  # noqa: E402
from comfy.text_encoders.token_stream import stream_generated_tokens  # noqa: E402


@pytest.fixture(autouse=True)
def _ephemeral_states(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
    yield
    comfy.model_management.cleanup_ephemeral_models()


def _mini_config(sliding_window=8, num_hidden_layers=4):
    return muse.MuseGlimmerConfig(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=97,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=sliding_window,
        stop_tokens=[],
    )


def _mini_dflash_config(cfg, sliding_window=16, target_layer_ids=(0, 2)):
    return {
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "mlp_activation": "silu",
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "num_hidden_layers": 2,
        "num_target_layers": cfg.num_hidden_layers,
        "vocab_size": cfg.vocab_size,
        "sliding_window": sliding_window,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_parameters": {"rope_theta": cfg.rope_theta},
        "dflash_config": {
            "block_size": 16,
            "conv_group_size": 4,
            "conv_kernel_size": 2,
            "selector_rank": 8,
            "selector_top_k": 16,
            "mask_token_id": cfg.vocab_size - 1,
            "target_layer_ids": list(target_layer_ids),
        },
    }


def _mini_model(dtype, sliding_window=8, seed=42, with_dflash=False, dflash_window=16):
    torch.manual_seed(seed)
    cfg = _mini_config(sliding_window=sliding_window)
    cfg_dict = dataclasses.asdict(cfg)
    if with_dflash:
        cfg_dict["dflash"] = _mini_dflash_config(cfg, sliding_window=dflash_window)
    model = muse.MuseGlimmer(cfg_dict, dtype, "cpu", comfy.ops.manual_cast)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.startswith("model.") and "layernorm.weight" in name:
                param.uniform_(-0.15, 0.15)
            elif name.endswith("norm.weight"):
                param.uniform_(0.85, 1.15)
            else:
                param.normal_(0.0, 0.05)
    generate = model.generate

    def generate_with_state(*args, model_state=None, **kwargs):
        if model_state is None:
            model_state = comfy.model_state.ModelState()
        comfy.model_management.register_ephemeral_model(model_state)
        return generate(*args, model_state=model_state, **kwargs)

    model.generate = generate_with_state
    return model, cfg


def _layer_caches(model, capacity, dtype, ring_extra=0):
    state = comfy.model_state.ModelState()
    comfy.model_management.register_ephemeral_model(state)
    cache = model.init_kv_cache(1, capacity, "cpu", dtype, ring_extra=ring_extra)
    return cache.load(state, torch.device("cpu")).caches


def _all_logits(model, hidden):
    cfg = model.model.config
    logits = model.model.lm_head(hidden) * cfg.output_multiplier
    return torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_generation_logits_preserve_last_token_and_all_verification_rows(dtype):
    with torch.inference_mode():
        model, cfg = _mini_model(dtype)
        hidden = torch.randn((1, 8, cfg.hidden_size), dtype=dtype)
        expected = _all_logits(model, hidden)
        assert torch.equal(model._logits(hidden), expected)
        assert torch.equal(model.logits(hidden), _all_logits(model, hidden[:, -1:]))


def test_detect_and_normalize_state_dict():
    stripped = {
        "model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2),
        "model.layers.0.post_feedforward_layernorm.weight": torch.empty(2),
        "model.norm.weight": torch.empty(2),
        "lm_head.weight": torch.empty(8, 2),
        "dflash.fc.weight": torch.empty(2, 4),
    }
    hf = {
        "model.language_model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2),
        "model.language_model.layers.0.post_feedforward_layernorm.weight": torch.empty(2),
        "model.language_model.norm.weight": torch.empty(2),
        "lm_head.weight": torch.empty(8, 2),
        "dflash.fc.weight": torch.empty(2, 4),
    }

    assert muse.is_muse_state_dict(stripped)
    assert muse.is_muse_state_dict(hf)
    assert comfy.sd.detect_te_model(stripped) == comfy.sd.TEModel.MUSE_GLIMMER_30B
    assert comfy.sd.detect_te_model(hf) == comfy.sd.TEModel.MUSE_GLIMMER_30B

    norm_stripped = muse.normalize_state_dict(stripped)
    norm_hf = muse.normalize_state_dict(hf)
    expected_keys = {
        "model.layers.0.self_attn.gate_proj.weight",
        "model.layers.0.post_feedforward_layernorm.weight",
        "model.norm.weight",
        "lm_head.weight",
        "dflash.fc.weight",
    }
    assert set(norm_stripped.keys()) == expected_keys
    assert set(norm_hf.keys()) == expected_keys

    partial = {"model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2)}
    assert not muse.is_muse_state_dict(partial)
    assert comfy.sd.detect_te_model(partial) != comfy.sd.TEModel.MUSE_GLIMMER_30B
    assert comfy.sd.detect_te_model({"model.layers.0.post_feedforward_layernorm.weight": torch.empty(2)}) == comfy.sd.TEModel.GEMMA_2_2B
    assert comfy.sd.detect_te_model({"text_model.encoder.layers.0.mlp.fc1.weight": torch.empty(2)}) == comfy.sd.TEModel.CLIP_L
    # Negative disambiguation across Llama / Mistral / Qwen / Gemma3 / Gemma4 shapes.
    for negative in (
        {"model.layers.0.self_attn.q_proj.weight": torch.empty(4, 2), "model.norm.weight": torch.empty(2)},
        {"model.layers.0.self_attn.q_proj.weight": torch.empty(4, 2), "model.layers.0.self_attn.q_norm.weight": torch.empty(2), "model.norm.weight": torch.empty(2)},
        {"model.layers.0.linear_attn.in_proj_qkv.weight": torch.empty(4, 2), "model.norm.weight": torch.empty(2)},
        {"model.layers.0.post_feedforward_layernorm.weight": torch.empty(2), "model.layers.0.self_attn.q_norm.weight": torch.empty(2), "model.norm.weight": torch.empty(2)},
    ):
        assert not muse.is_muse_state_dict(negative)
        assert comfy.sd.detect_te_model(negative) != comfy.sd.TEModel.MUSE_GLIMMER_30B


def test_checkpoint_config_ensures_eot_stop_token():
    def _encode(cfg):
        return {"muse_glimmer_config": torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)}

    assert muse.checkpoint_config({}) is None

    sd = _encode({"hidden_size": 64, "stop_tokens": [200001]})
    cfg = muse.checkpoint_config(sd)
    assert "muse_glimmer_config" not in sd
    assert cfg["stop_tokens"] == [200001, 200008]

    assert muse.checkpoint_config(_encode({"hidden_size": 64, "stop_tokens": []}))["stop_tokens"] == [200001, 200008]
    assert muse.checkpoint_config(_encode({"hidden_size": 64}))["stop_tokens"] == [200001, 200008]
    assert muse.checkpoint_config(_encode({"hidden_size": 64, "stop_tokens": [200001, 200008]}))["stop_tokens"] == [200001, 200008]


def test_checkpoint_config_preserves_compact_vocabulary_special_ids():
    config = {"vocab_size": 144112, "pad_token_id": 142082, "stop_tokens": [142065, 142072]}
    state = {"muse_glimmer_config": torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)}
    assert muse.checkpoint_config(state) == config


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_cached_decode_and_ring_kv_wrap(dtype):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(dtype, sliding_window=8)
            prefill = 6
            decode = 10  # total 16 > sliding_window=8, exercising RingKV wrap-around
            ids = torch.arange(prefill + decode)[None] % cfg.vocab_size

            full_hidden, _ = model(ids)
            full_logits = _all_logits(model, full_hidden)

            cache = _layer_caches(model, prefill + decode + 2, dtype)
            for idx in (0, 1, 2):
                assert isinstance(cache[idx], muse.MuseRingKV)
                assert cache[idx].key.shape[2] == cfg.sliding_window
            assert type(cache[3]) is muse.MuseGlobalKV
            assert cache[3].key.shape[2] == prefill + decode + 2

            h, _, cache = model(ids[:, :prefill], past_key_values=cache)
            prefill_diff = (_all_logits(model, h).float() - full_logits[:, :prefill].float()).abs().max().item()
            assert prefill_diff < (1e-5 if dtype == torch.float32 else 5e-3)

            for step in range(decode):
                tok = ids[:, prefill + step : prefill + step + 1]
                h, _, cache = model(tok, past_key_values=cache)
                step_logits = model.logits(h).float()
                ref_logits = full_logits[:, prefill + step : prefill + step + 1].float()
                diff = (step_logits - ref_logits).abs().max().item()
                assert diff < (1e-5 if dtype == torch.float32 else 1e-2)
                assert step_logits.argmax(-1).item() == ref_logits.argmax(-1).item()

            assert all(kv.index == prefill + decode for kv in cache)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ring_extra", [0, llama.SPEC_ROWS])
def test_cached_decode_uses_ck_dispatch(monkeypatch, dtype, ring_extra):
    with torch.inference_mode():
        model, cfg = _mini_model(dtype)
        caches = _layer_caches(model, 64, dtype, ring_extra=ring_extra)
        model.model(torch.arange(27)[None], past_key_values=caches)
        calls = []
        decode = muse.comfy_kitchen.flash_attention_decode_gqa

        def record(q, k, v, lengths, *args, **kwargs):
            end, window = int(lengths[0]), kwargs.get("window", 0)
            calls.append((end, window))
            out = decode(q, k, v, lengths, *args, **kwargs)
            slots = torch.arange(max(0, end - window) if window else 0, end).remainder(k.shape[2])
            expected = F.scaled_dot_product_attention(
                q.float(), k[:, :, slots].float(), v[:, :, slots].float(), enable_gqa=True)
            torch.testing.assert_close(out, expected.transpose(1, 2).flatten(2).to(dtype))
            return out

        monkeypatch.setattr(muse.comfy_kitchen, "flash_attention_decode_gqa", record)
        model.model(torch.tensor([[27]]), past_key_values=caches)
        assert calls == [(28, cfg.sliding_window)] * 3 + [(28, 0)]
        assert all("masks" not in cache.tracker for cache in caches)


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("past", [4, 20])
@pytest.mark.parametrize("ring_extra,rows", [(0, 1), (llama.SPEC_ROWS, 1), (llama.SPEC_ROWS, 8), (llama.SPEC_ROWS, 16)])
def test_preferred_attention_ring_decode_uses_window_mask(monkeypatch, graphs, past, ring_extra, rows):
    monkeypatch.setattr(comfy.model_management, "ENABLE_PYTORCH_ATTENTION", False)
    with torch.inference_mode():
        model, cfg = _mini_model(torch.bfloat16)
        body = model.model
        body.graph_dynamic_vbar_blocks = graphs
        for layer in body.layers:
            monkeypatch.setattr(layer.self_attn.comfy_attention, "method", "test")
        caches = _layer_caches(model, 64, torch.bfloat16, ring_extra=ring_extra)
        body(torch.arange(past)[None], past_key_values=caches)
        masks = []
        for layer in body.layers[:3]:
            attend = layer.self_attn.attend

            def record(q, k, v, mask, attend=attend):
                assert mask is not None
                masks.append(mask.clone())
                return attend(q, k, v, mask)

            monkeypatch.setattr(layer.self_attn, "attend", record)
        body(torch.arange(past, past + rows)[None], past_key_values=caches)
        capacity = caches[0].key.shape[2]
        last = past + rows - 1
        positions = last - (last - torch.arange(capacity)).remainder(capacity)
        queries = torch.arange(past, past + rows)[:, None]
        visible = (positions >= 0) & (positions <= queries) & (positions > queries - cfg.sliding_window)
        expected = torch.zeros((1, 1, rows, capacity), dtype=torch.bfloat16).masked_fill_(~visible, float("-inf"))
        assert len(masks) == 3
        assert all(torch.equal(mask, expected) for mask in masks)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("index", [0, 3])
def test_layer_residuals_reuse_input_buffer(dtype, index):
    with torch.inference_mode():
        model, cfg = _mini_model(dtype)
        layer = model.model.layers[index]
        x = torch.randn(1, 6, cfg.hidden_size * 2, dtype=dtype)[..., ::2]
        freqs = model.model.compute_freqs_cis(torch.arange(6)[None], x.device)
        h, _ = layer.self_attn(layer.input_layernorm(x), freqs)
        expected = x + layer.post_attention_layernorm(h)
        expected = expected + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(expected)))
        actual, cache = layer(x, freqs)
        assert actual is x
        assert cache is None
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("cache_mode", ["none", "prefill", "decode", "verify"])
def test_hidden_buffer_preserves_caller_embeddings_and_intermediates(dtype, graphs, cache_mode):
    with torch.inference_mode():
        model, cfg = _mini_model(dtype)
        body = model.model
        body.graph_dynamic_vbar_blocks = graphs
        cache = None if cache_mode == "none" else _layer_caches(model, 32, dtype, ring_extra=llama.SPEC_ROWS)
        if cache_mode in ("decode", "verify"):
            body(torch.arange(6)[None], past_key_values=cache)
        seq = 1 if cache_mode == "decode" else 4
        embeds = torch.randn(1, seq, cfg.hidden_size * 2, dtype=dtype)[..., ::2]
        original = embeds.clone()
        buffers = body.init_decode_buffers(1, "cpu", dtype) if cache_mode == "decode" else None
        inputs, outputs = [], []

        def before_layer(module, args):
            inputs.append(args[0])

        def after_layer(module, args, result):
            outputs.append(result[0].clone())

        handles = [handle for layer in body.layers for handle in
                   (layer.register_forward_pre_hook(before_layer), layer.register_forward_hook(after_layer))]
        try:
            hidden, intermediate, *_ = body(
                None, embeds=embeds, past_key_values=cache, decode_buffers=buffers,
                intermediate_output=[0, 1, cfg.num_hidden_layers], final_layer_norm_intermediate=False,
            )
        finally:
            for handle in handles:
                handle.remove()
        assert torch.equal(embeds, original)
        assert all(tensor is inputs[0] for tensor in inputs)
        assert inputs[0].untyped_storage().data_ptr() != embeds.untyped_storage().data_ptr()
        if graphs and buffers is not None:
            assert inputs[0] is buffers[0]
        expected = torch.stack((original, outputs[0], outputs[-1]), dim=1)
        assert torch.equal(intermediate, expected)
        assert torch.equal(hidden, body.norm(outputs[-1]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_per_block_graph_path_exact_parity_vs_eager(dtype):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            m_eager, cfg = _mini_model(dtype, sliding_window=8, seed=123)
            m_graph, _ = _mini_model(dtype, sliding_window=8, seed=123)
            m_eager.model.graph_dynamic_vbar_blocks = False
            m_graph.model.graph_dynamic_vbar_blocks = True

            prefill = 6
            decode = 14  # crosses sliding_window=8 wrap boundary twice
            ids = torch.arange(prefill)[None] % cfg.vocab_size
            embeds = m_eager.get_input_embeddings()(ids).to(dtype)

            eager_tokens = m_eager.generate(embeds.clone(), do_sample=False, max_length=decode, execution_dtype=dtype, mtp=False)
            graph_tokens = m_graph.generate(embeds.clone(), do_sample=False, max_length=decode, execution_dtype=dtype, mtp=False)
            assert graph_tokens == eager_tokens

            # Direct forward with decode_buffers + precomputed freqs_cis (exact Llama2_ / BaseGenerate contract)
            cap = prefill + decode + 4
            ce = _layer_caches(m_eager, cap, dtype)
            cg = _layer_caches(m_graph, cap, dtype)
            decode_bufs = m_graph.model.init_decode_buffers(1, "cpu", dtype)
            rope = llama.rope_matrix(m_graph.model.compute_freqs_cis(torch.arange(cap, dtype=torch.float).unsqueeze(0), "cpu"))

            he, _, ce = m_eager(ids, past_key_values=ce)
            hg, _, cg = m_graph(ids, past_key_values=cg)
            assert torch.equal(he, hg)

            for step in range(decode):
                tok = m_eager.logits(he).argmax(-1)
                he, _, ce = m_eager(tok, past_key_values=ce)
                pos = prefill + step
                hg, _, cg = m_graph(tok, past_key_values=cg, decode_buffers=decode_bufs, freqs_cis=rope[:, :, pos:pos + 1])
                diff = (m_eager.logits(he).float() - m_graph.logits(hg).float()).abs().max().item()
                assert diff < (1e-5 if dtype == torch.float32 else 1e-2)
                assert m_eager.logits(he).argmax(-1).item() == m_graph.logits(hg).argmax(-1).item()
            assert all(kv.index == prefill + decode for kv in cg)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_final_norm_uses_standard_op_and_weight_functions(monkeypatch, weight_dtype, input_dtype):
    model, cfg = _mini_model(weight_dtype)
    norm = model.model.norm
    assert type(norm) is comfy.ops.manual_cast.RMSNorm
    assert set(norm.state_dict()) == {"weight"}
    assert norm.eps == cfg.rms_norm_eps
    assert all(type(norm) is comfy.ops.manual_cast.CenteredRMSNorm for layer in model.model.layers
               for norm in (layer.input_layernorm, layer.post_attention_layernorm,
                            layer.pre_feedforward_layernorm, layer.post_feedforward_layernorm))
    with torch.inference_mode():
        x = torch.randn(1, 3, cfg.hidden_size, dtype=input_dtype)
        weight = norm.weight.to(input_dtype)
        expected = F.rms_norm(x, (cfg.hidden_size,), weight, cfg.rms_norm_eps)
        assert torch.equal(norm(x), expected)
        monkeypatch.setattr(norm, "weight_function", [lambda w: w * 2])
        patched = F.rms_norm(x, (cfg.hidden_size,), weight * 2, cfg.rms_norm_eps)
        assert torch.equal(norm(x), patched)
        assert torch.equal(norm.weight.to(input_dtype), weight)


@pytest.mark.parametrize("ring_extra", [0, 16])
def test_kv_cache_uses_managed_storage(ring_extra):
    model, cfg = _mini_model(torch.float32)
    cache = model.init_kv_cache(1, 32, "cpu", torch.float32, ring_extra=ring_extra)
    assert isinstance(cache, llama.KVCacheModel)
    assert all(kv.key.device.type == kv.value.device.type == "meta" for kv in cache.caches)
    assert all(kv.storage is not None for kv in cache.caches)
    assert type(cache.caches[3]) is muse.MuseGlobalKV
    assert isinstance(cache.caches[0], llama.FixedKVCache)
    assert cache.caches[0].key.shape[2] == cfg.sliding_window + ring_extra
    assert cache.caches[3].key.shape[2] == 32


@pytest.mark.parametrize("sliding_window,prefill_len", [
    (64, 5),   # seq_len < sliding_window (unwrapped RingKV)
    (8, 10),   # seq_len > sliding_window (wrapped RingKV across multiple full wraps!)
    (8, 5),    # starts unwrapped, wraps mid-generation during partial-accept rollbacks!
])
@pytest.mark.parametrize("mode,accepted", [
    ("dflash8", 0),
    ("dflash8", 3),
    ("dflash8", 7),
    ("dflash16", 0),
    ("dflash16", 5),
    ("dflash16", 15),
])
def test_dflash_partial_acceptance_rollback_exact_parity_short_and_wrapped_ring_kv(sliding_window, prefill_len, mode, accepted):
    """Critical mathematical invariant: verifying M=8/M=16 tokens and rolling back M-k rejected
    slots on BOTH FixedKV and wrapped RingKV (seq_len > sliding_window) MUST produce 100% exact
    token-for-token parity vs M=1 target-only decode."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=77)
            ids = (torch.arange(prefill_len)[None] * 3 + 1) % cfg.vocab_size
            embeds = model.get_input_embeddings()(ids).float()
            settings = dict(do_sample=False, repetition_penalty=1.15, presence_penalty=0.25, execution_dtype=torch.float32)
            expected = model.generate(embeds.clone(), max_length=28, mtp=False, **settings)

            rows = 16 if mode == "dflash16" else 8
            calls = []

            class ControlledDraft:
                window = 16
                mask_token_id = cfg.vocab_size - 1
                target_layers = [1, 3]

                def init_cache(self, batch, device, dtype, block_size):
                    return []

                def __call__(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
                    start = pos - prefill_len + 1
                    draft_len = x.shape[1] - 1
                    tokens = (expected[start:start + draft_len] + [0] * draft_len)[:draft_len]
                    if accepted < draft_len:
                        tokens[accepted] = (tokens[accepted] + 1) % cfg.vocab_size
                    calls.append((pos, context_length))
                    return torch.tensor([tokens], device=x.device)

            model.dflash = ControlledDraft()
            actual = model.generate(embeds.clone(), max_length=28, mtp=mode, **settings)
            assert actual == expected
            assert all(b[0] - a[0] == accepted + 1 for a, b in zip(calls, calls[1:]))

            # Exact length cutoffs and stop-token rollback.
            for length in (0, 1, 2, rows - 1, rows, rows + 1):
                assert model.generate(embeds.clone(), max_length=length, mtp=mode, **settings) == expected[:length]
            stop = expected[11]
            assert model.generate(embeds.clone(), max_length=28, stop_tokens=[stop], mtp=mode, **settings) == expected[:expected.index(stop) + 1]
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("sliding_window", [64, 8])
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("mode", [True, "dflash8", "dflash16", "dflash auto"])
def test_real_dflash_drafter_exact_parity_and_streaming(monkeypatch, sliding_window, sampled, mode):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        def draw(weights, num_samples, generator=None):
            return ((weights.cumsum(-1) / weights.sum(-1, keepdim=True)) < 0.73).sum(-1, keepdim=True)

        monkeypatch.setattr(torch, "multinomial", draw)
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=314, with_dflash=True, dflash_window=16)
            embeds = model.get_input_embeddings()(torch.arange(10)[None] % cfg.vocab_size).float()
            settings = dict(
                do_sample=sampled, max_length=30, execution_dtype=torch.float32,
                repetition_penalty=1.2, presence_penalty=0.4,
                temperature=0.7, top_k=7, top_p=0.95, min_p=0.05,
            )
            expected = model.generate(embeds.clone(), mtp=False, **settings)
            prefixes = []
            with stream_generated_tokens(lambda ids: prefixes.append(ids.copy())):
                actual = model.generate(embeds.clone(), mtp=mode, **settings)
            assert actual == expected
            assert prefixes[-1] == expected
            assert all(ids == expected[:len(ids)] for ids in prefixes)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode,slots,length,switches", [
    ("dflash auto", 16, 1152, [8]),
    ("dflash auto", 16, 1153, [8, 16, 8, 16]),
    ("dflash8", 16, 1153, [8]),
    ("dflash16", 16, 1153, [16]),
    ("dflash auto", 8, 1153, [8]),
])
def test_dflash_auto_depth_switches_preserve_wrapped_ring_kv_and_graph_owners(monkeypatch, mode, slots, length, switches):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(muse, "SPEC_ROWS", slots)
        monkeypatch.setattr(dflash, "SPEC_ROWS", slots)
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=2026)
            embeds = target.get_input_embeddings()(torch.arange(5)[None]).float()
            expected = target.generate(embeds.clone(), max_length=length, stop_tokens=[], do_sample=False, execution_dtype=torch.float32, mtp=False)

            observed = []
            calls = 0

            class Draft:
                window = 16
                mask_token_id = 0
                target_layers = [1, 3]

                def init_cache(self, batch, device, dtype, block_size):
                    return [torch.full((2, batch, 1, self.window + block_size, 1), -1, device=device, dtype=dtype)]

                def __call__(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
                    nonlocal calls
                    rows = x.shape[1]
                    if not observed or observed[-1] != rows:
                        observed.append(rows)
                    capacity = self.window + rows
                    start = pos - context_length
                    if calls:
                        for p in range(max(0, start - self.window + 1), start):
                            assert torch.all(cache[0][:, :, :, p % capacity] == p)
                    for p in range(start, start + context.shape[1]):
                        cache[0][:, :, :, p % capacity].fill_(p)
                    index = pos - embeds.shape[1] + 1
                    tokens = (expected[index:index + rows - 1] + [0] * rows)[:rows - 1]
                    if 16 <= calls < 32:
                        tokens[0] = (tokens[0] + 1) % cfg.vocab_size
                    calls += 1
                    return torch.tensor([tokens], device=x.device)

            target.dflash = Draft()
            verify_owners = []
            pop = comfy.model_prefetch.prefetch_queue_pop

            def record_pop(queue, device, module, *args, **kwargs):
                if kwargs.get("enable_graph") and kwargs.get("malloc_scope") == "block":
                    verify_owners.append(module)
                return pop(queue, device, module, *args, **kwargs)

            monkeypatch.setattr(comfy.model_prefetch, "prefetch_queue_pop", record_pop)
            actual = target.generate(embeds.clone(), max_length=length, stop_tokens=[], do_sample=False, execution_dtype=torch.float32, mtp=mode)
            assert actual == expected
            assert observed == switches
            first_owners = verify_owners[::len(target.model.layers)]
            owner_switches = [owner for i, owner in enumerate(first_owners) if i == 0 or owner is not first_owners[i - 1]]
            assert len(owner_switches) == len(switches)
            if len(switches) > 1:
                assert owner_switches[0] is owner_switches[2]
                assert owner_switches[1] is owner_switches[3]
            if mode == "dflash auto" and slots >= 16:
                assert all(owner not in target.model.layers for owner in verify_owners)
            else:
                assert set(verify_owners) == set(target.model.layers)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode", [False, True, "dflash8", "dflash16", "dflash auto"])
def test_saved_model_state_continuation_across_wrapped_ring_kv(monkeypatch, tmp_path, mode):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=808, with_dflash=True, dflash_window=16)
            embeds = target.get_input_embeddings()(torch.arange(6)[None]).float()
            settings = dict(do_sample=False, execution_dtype=torch.float32, repetition_penalty=1.2, presence_penalty=0.5)
            expected = target.generate(embeds.clone(), max_length=24, mtp=False, **settings)

            for cutoff in (2, 7, 11):  # crosses sliding_window=8 before & after cutoff!
                path = str(tmp_path / f"{mode}_{cutoff}.safetensors")
                state = comfy.model_state.ModelState.open(path)
                first = target.generate(embeds.clone(), max_length=cutoff, mtp=mode, model_state=state, **settings)
                assert state.metadata["length"] == embeds.shape[1] + cutoff - 1
                state.flush()
                state.save(path)

                saved = comfy.model_state.ModelState.open(path, create="never")
                pending = target.model.embed_tokens(torch.tensor([saved.metadata["pending"]]))
                rest = target.generate(
                    pending, max_length=24 - cutoff, mtp=mode, model_state=saved,
                    position_ids=torch.tensor([[saved.metadata["position"]]]), **settings,
                )
                saved.release()
                assert first + rest == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode", [False, True, "dflash8", "dflash16", "dflash auto"])
def test_dynamic_vram_units_and_inactive_drafter_exclusion(mode):
    target, _ = _mini_model(torch.float32, sliding_window=8, seed=55, with_dflash=True)
    target.generation_mode = mode
    modules = {m for root in target.get_dynamic_vram__modules() for m in root.modules()}
    patcher = comfy.model_patcher.ModelPatcher(target, torch.device("cpu"), torch.device("cpu"))
    loading = patcher._load_list(for_dynamic=True, default_device=torch.device("cpu"), modules=modules)
    loaded = {entry[-2] for entry in loading}
    using_dflash = mode is True or mode in muse.DFLASH_MODES

    assert (target.dflash.fc in loaded) == using_dflash
    assert (target.dflash.layers[0].attention_conv.kernel_projection in loaded) == using_dflash
    assert target.model.embed_tokens in loaded
    assert target.model.lm_head in loaded

    units, last = target.get_dynamic_vram__units()
    assert last == [target.model.embed_tokens]
    assert units[0][0] is target.model.lm_head
    if using_dflash:
        assert target.dflash.norm in units[0] and target.dflash.candidate_selector in units[0]
        assert units[1] == [target.dflash.fc, target.dflash.hidden_norm]
        assert units[2:2 + len(target.dflash.layers)] == list(target.dflash.layers)
        layer_units = units[2 + len(target.dflash.layers):]
    else:
        assert units[0] == [target.model.lm_head]
        layer_units = units[1:]
    assert layer_units == comfy.model_prefetch.interleave_units(target.model.layers, muse.PREFETCH_DEPTH)
    assert sorted(layer_units, key=list(target.model.layers).index) == list(target.model.layers)
    assert all(m in modules for unit in units + last for root in (unit if isinstance(unit, (list, tuple)) else [unit]) for m in root.modules())


def test_muse_prefetch_depth_gates_to_streaming(monkeypatch):
    target, _ = _mini_model(torch.float32, sliding_window=8, seed=55)
    body = target.model
    assert body._muse_prefetch_depth() == 1

    # Earlier layer offloaded while last interleaved layer stays resident (e.g. graph_dynamic_vbar_blocks=False).
    interleaved = comfy.model_prefetch.interleave_units(body.layers, muse.PREFETCH_DEPTH)
    early_layer = interleaved[0]
    last_layer = interleaved[-1]
    assert early_layer is not last_layer
    target_sub = early_layer.self_attn.q_proj
    last_sub = last_layer.self_attn.q_proj
    monkeypatch.setattr(target_sub, "_v", ("fake", 0, 1), raising=False)
    monkeypatch.setattr(last_sub, "_v", ("fake", 1, 1), raising=False)
    monkeypatch.setattr(comfy.ops, "vbar_above_watermark", lambda s: s is target_sub)
    body.graph_dynamic_vbar_blocks = False
    assert body._muse_prefetch_depth() == muse.PREFETCH_DEPTH

    body.prefetch_depth = 2
    assert body._muse_prefetch_depth() == 2

    body.prefetch_depth = None
    body.layers = torch.nn.ModuleList()
    assert body._muse_prefetch_depth() == 1


def test_muse_prefetch_depth_caches_highest_offset_per_vbar(monkeypatch):
    class FakeVBAR:
        def __init__(self, base_addr, watermark):
            self.base_addr = base_addr
            self.watermark = watermark
            self.calls = 0

        def get_watermark(self):
            self.calls += 1
            return self.watermark

    target, _ = _mini_model(torch.float32, sliding_window=8, seed=56)
    body = target.model
    page = 32 << 20
    vbar1 = FakeVBAR(base_addr=100, watermark=2)
    vbar2 = FakeVBAR(base_addr=500, watermark=1)

    low_sub = body.layers[0].self_attn.q_proj
    high_sub = body.layers[1].self_attn.q_proj
    other_vbar_sub = body.layers[2].self_attn.q_proj
    monkeypatch.setattr(low_sub, "_v", (vbar1, 100 + page, 16), raising=False)
    monkeypatch.setattr(high_sub, "_v", (vbar1, 100 + 2 * page, 16), raising=False)
    monkeypatch.setattr(other_vbar_sub, "_v", (vbar2, 500 + page // 2, 16), raising=False)

    assert body._muse_prefetch_depth() == muse.PREFETCH_DEPTH
    assert vbar1.calls == 1
    assert vbar2.calls == 0  # short-circuited by vbar1

    # Lower watermark check passes through cached reps without re-walking layers.
    vbar1.watermark = 3
    vbar1.calls = vbar2.calls = 0
    assert body._muse_prefetch_depth() == 1
    assert vbar1.calls == 1
    assert vbar2.calls == 1

    # Second VBAR crossing watermark still triggers streaming depth.
    vbar2.watermark = 0
    vbar1.calls = vbar2.calls = 0
    assert body._muse_prefetch_depth() == muse.PREFETCH_DEPTH
    assert vbar1.calls == 1
    assert vbar2.calls == 1

    # Updating _v on a cached representative invalidates the cache.
    monkeypatch.setattr(high_sub, "_v", (vbar1, 100 + page, 16), raising=False)
    vbar2.watermark = 5
    vbar1.calls = vbar2.calls = 0
    assert body._muse_prefetch_depth() == 1
    assert vbar1.calls == 1
    assert vbar2.calls == 1

    # forward() without past_key_values must skip _muse_prefetch_depth().
    calls = []
    orig = body._muse_prefetch_depth
    monkeypatch.setattr(body, "_muse_prefetch_depth", lambda: (calls.append(1), orig())[1])
    with torch.no_grad():
        body.forward(torch.zeros((1, 2), dtype=torch.long))
    assert calls == []


def test_dflash_errors_without_drafter_or_m16_support(monkeypatch):
    target, _ = _mini_model(torch.float32, sliding_window=8, seed=11, with_dflash=False)
    embeds = torch.zeros(1, 2, 64)
    for mode in muse.DFLASH_MODES:
        with pytest.raises(ValueError, match="no DFlash drafter"):
            target.generate(embeds, mtp=mode)
    target.dflash = object()
    monkeypatch.setattr(muse, "SPEC_ROWS", 8)
    with pytest.raises(ValueError, match="sixteen-row"):
        target.generate(embeds, mtp="dflash16")


@pytest.mark.parametrize("with_dflash", [False, True])
@pytest.mark.parametrize("mode", [False, True, "2", "dflash8", "dflash16", "dflash auto"])
def test_generation_mode_routing(monkeypatch, with_dflash, mode):
    target, _ = _mini_model(torch.float32, with_dflash=with_dflash)
    monkeypatch.setattr(muse, "generate_dflash", lambda *args, **kwargs: args[5])
    monkeypatch.setattr(muse.BaseGenerate, "generate", lambda *args, **kwargs: "ordinary")
    embeds = torch.zeros(1, 2, 64)
    if mode in muse.DFLASH_MODES and not with_dflash:
        with pytest.raises(ValueError, match="no DFlash drafter"):
            target.generate(embeds, mtp=mode)
        return
    expected = mode if mode in muse.DFLASH_MODES else "dflash auto" if mode is True and with_dflash else "ordinary"
    assert target.generate(embeds, mtp=mode) == expected


@pytest.mark.parametrize("with_dflash", [False, True])
@pytest.mark.parametrize("quantized_dflash", [False, True])
def test_load_clip_end_to_end_with_bundled_dflash(tmp_path, with_dflash, quantized_dflash):
    if quantized_dflash and not with_dflash:
        pytest.skip("quantized_dflash requires with_dflash")
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            ckpt_dtype = torch.bfloat16 if quantized_dflash else torch.float32
            model, cfg = _mini_model(ckpt_dtype, sliding_window=8, seed=99, with_dflash=with_dflash, dflash_window=16)
            sd = {k: v.clone() for k, v in model.state_dict().items()}
            if quantized_dflash:
                sd["dflash.fc.weight"] = torch.randint(-128, 128, (cfg.hidden_size, cfg.hidden_size), dtype=torch.int8)
                sd["dflash.fc.weight_s_rel"] = torch.full((cfg.hidden_size, cfg.hidden_size * 2 // 16), 0.5, dtype=torch.float8_e4m3fn)
                sd["dflash.fc.weight_s_channel"] = torch.ones(cfg.hidden_size)
                sd["dflash.fc.comfy_quant"] = torch.tensor(list(json.dumps({
                    "format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 64,
                }).encode()), dtype=torch.uint8)
            sd["muse_glimmer_config"] = torch.tensor(
                list(json.dumps(dataclasses.asdict(cfg)).encode("utf-8")), dtype=torch.uint8
            )
            tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "<|eot|>": 3}, unk_token="[UNK]"))
            sd["tokenizer_json"] = torch.tensor(list(tok.to_str().encode("utf-8")), dtype=torch.uint8)

            path = tmp_path / "muse_bundled.safetensors"
            save_file(sd, path)

            clip = comfy.sd.load_clip(
                [str(path)],
                model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "dtype": ckpt_dtype},
                disable_dynamic=True,
            )
            restored = clip.cond_stage_model.muse_glimmer.transformer
            assert isinstance(restored, muse.MuseGlimmer)
            assert (isinstance(restored.dflash, DFlash)) == with_dflash
            if with_dflash:
                assert restored.dflash.mask_token_id == cfg.vocab_size - 1
                assert restored.dflash.target_layers == [1, 3]
            if quantized_dflash:
                assert restored.dflash.fc.comfy_gemv_optimized
                assert restored.dflash.fc.quant_format == "asym_w4a8_int8"

            tokens = clip.tokenize("hello world")
            assert "muse_glimmer" in tokens
            encoded = clip.encode_from_tokens(tokens)
            assert encoded.shape[-1] == cfg.hidden_size
            assert torch.isfinite(encoded).all()

            gen_base = clip.generate(tokens, do_sample=False, max_length=12, mtp=False)
            assert len(gen_base) > 0
            assert all(0 <= token < cfg.vocab_size for token in gen_base)
            state = comfy.model_management.EPHEMERAL_MODELS[-1]
            assert isinstance(state.patcher.model, llama.KVCacheModel)
            assert state.metadata["pending"] == gen_base[-1:]
            assert state.metadata["ring_extra"] == 0
            if with_dflash and not quantized_dflash:
                for mode in (True, *muse.DFLASH_MODES):
                    assert clip.generate(tokens, do_sample=False, max_length=12, mtp=mode) == gen_base
                    draft_state = comfy.model_management.EPHEMERAL_MODELS[-1]
                    assert draft_state is not state
                    assert isinstance(draft_state.patcher.model, llama.KVCacheModel)
                    assert draft_state.metadata["ring_extra"] == muse.SPEC_ROWS
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_compact_vocabulary_load_encode_generate_and_resume(tmp_path):
    model, cfg = _mini_model(torch.float32, seed=99, with_dflash=True)
    cfg.pad_token_id = 3
    cfg.stop_tokens = [4, 5]
    sd = {name: value.detach().clone() for name, value in model.state_dict().items()}
    sd["muse_glimmer_config"] = torch.tensor(list(json.dumps(dataclasses.asdict(cfg)).encode()), dtype=torch.uint8)
    vocab = {"[UNK]": 0, "hello": 1, "world": 2, "<|finetune_right_pad|>": 3,
             "<|end_of_text|>": 4, "<|eot|>": 5, "<|begin_of_text|>": 6}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([token for token in vocab if token.startswith("<|")])
    sd["tokenizer_json"] = torch.tensor(list(tok.to_str().encode()), dtype=torch.uint8)
    path = tmp_path / "muse_english.safetensors"
    save_file(sd, path)
    clip = comfy.sd.load_clip(
        [str(path)], disable_dynamic=True,
        model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "dtype": torch.float32},
    )
    restored = clip.cond_stage_model.muse_glimmer
    assert restored.special_tokens["pad"] == 3
    assert restored.transformer.model.config.stop_tokens == [4, 5]
    assert clip.tokenizer.muse_glimmer.pad_token == 3
    empty = clip.tokenize("")
    assert empty["muse_glimmer"][0][0][0] == 3
    assert torch.isfinite(clip.encode_from_tokens(empty)).all()
    tokens = clip.tokenize("hello world")
    assert torch.isfinite(clip.encode_from_tokens(tokens)).all()
    for mode in (False, "dflash8", "dflash16"):
        state = comfy.model_state.ModelState()
        first = clip.generate(tokens, do_sample=False, max_length=6, mtp=mode, state=state)
        assert first and all(0 <= index < cfg.vocab_size for index in first)
        assert state.metadata["pending"] == first[-1:]
        if first[-1] not in cfg.stop_tokens:
            rest = clip.generate({"muse_glimmer": [[]]}, do_sample=False, max_length=6, mtp=mode, state=state)
            whole = clip.generate(tokens, do_sample=False, max_length=12, mtp=mode)
            assert first + rest == whole
        state.release()


@pytest.mark.parametrize("text,options", [
    ("plain conditioning", {}),
    ("raw prompt", {"skip_template": True}),
    ("<|begin_of_text|><|start|>user<|message|>formatted", {"skip_template": False}),
    ("<|start|>user<|message|>formatted", {"skip_template": False}),
])
def test_chat_template_preserves_raw_and_conditioning_prompts(monkeypatch, text, options):
    monkeypatch.setattr(muse.sd1_clip.SDTokenizer, "tokenize_with_weights", lambda self, value, **kwargs: value)
    tokenizer = object.__new__(muse.MuseGlimmerSDTokenizer)
    assert tokenizer.tokenize_with_weights(text, **options) == text


@pytest.mark.parametrize("continuation", [False, True])
def test_chat_template_formats_native_turns_and_escapes_control_tokens(monkeypatch, continuation):
    monkeypatch.setattr(muse.sd1_clip.SDTokenizer, "tokenize_with_weights", lambda self, value, **kwargs: value)
    tokenizer = object.__new__(muse.MuseGlimmerSDTokenizer)
    prompt = tokenizer.tokenize_with_weights(
        "hello <|eot|> <image> <video>", skip_template=False,
        system_prompt="Be helpful <|eot|>", is_continuation=continuation,
    )
    assert prompt.endswith("<|start|>user<|message|>hello < |eot|> < image> < video><|eot|><|start|>assistant to=user<|message|>")
    if continuation:
        assert prompt.startswith("<|start|>user")
        assert "<|begin_of_text|>" not in prompt
        assert "Be helpful" not in prompt
    else:
        assert prompt.startswith("<|begin_of_text|><|start|>system<|message|>")
        assert "Be helpful < |eot|>" in prompt
        assert "Reasoning strength: 8." in prompt


def test_chunked_prefill_and_left_padding_with_mixed_ring_and_global_kv():
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=8, seed=19)
            ids = torch.arange(23)[None] % cfg.vocab_size
            pad_mask = torch.ones_like(ids)
            pad_mask[:, :2] = 0
            padded_out, _ = model(ids, attention_mask=pad_mask)
            assert torch.isfinite(padded_out).all()

            full_logits = _all_logits(model, model(ids)[0])
            cache = _layer_caches(model, 32, torch.float32)
            chunks = []
            for start, end in ((0, 6), (6, 11), (11, 23)):
                h, _, cache = model(ids[:, start:end], past_key_values=cache)
                chunks.append(_all_logits(model, h))
            assert (torch.cat(chunks, dim=1) - full_logits).abs().max().item() < 1e-5
            assert all(kv.index == 23 for kv in cache)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("masked", [False, True])
def test_single_token_prefill_matches_uncached(dtype, masked):
    with torch.inference_mode():
        model, _ = _mini_model(dtype)
        ids = torch.tensor([[3]])
        mask = torch.ones_like(ids) if masked else None
        expected, _ = model(ids, attention_mask=mask)
        caches = _layer_caches(model, 32, dtype)
        actual, _, caches = model(ids, attention_mask=mask, past_key_values=caches)
        assert torch.equal(actual, expected)
        assert all(cache.index == 1 for cache in caches)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ring_extra", [0, llama.SPEC_ROWS])
def test_preferred_attention_masked_decode_matches_unmasked_before_and_after_ring_wrap(dtype, ring_extra):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(dtype, sliding_window=8, seed=314)
            for layer in model.model.layers:
                layer.self_attn.comfy_attention.method = "pytorch"
            ids = torch.arange(30)[None] % cfg.vocab_size
            cache_unmasked = _layer_caches(model, 32, dtype, ring_extra=ring_extra)
            cache_masked = _layer_caches(model, 32, dtype, ring_extra=ring_extra)
            _, _, cache_unmasked = model(ids[:, :10], past_key_values=cache_unmasked)
            _, _, cache_masked = model(ids[:, :10], past_key_values=cache_masked)
            for pos in range(10, 28):
                tok = ids[:, pos:pos + 1]
                ones_mask = torch.ones((1, pos + 1), dtype=torch.long)
                h_u, _, cache_unmasked = model(tok, past_key_values=cache_unmasked)
                h_m, _, cache_masked = model(tok, attention_mask=ones_mask, past_key_values=cache_masked)
                torch.testing.assert_close(h_u, h_m, atol=1e-5 if dtype == torch.float32 else 1e-2, rtol=0)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_resume_ordinary_state_with_dflash_persists_ring_extra_and_guards_headroom(monkeypatch, tmp_path):
    """P0 regression: ordinary generation persists ring_extra=0; resuming with DFlash works inside window and raises cleanly beyond window."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
        with torch.inference_mode():
            # Case 1: exceeds sliding_window=8 -> explicit ValueError instead of tensor copy crash.
            target_small, _ = _mini_model(torch.float32, sliding_window=8, seed=77, with_dflash=True, dflash_window=16)
            embeds = target_small.get_input_embeddings()(torch.arange(6)[None]).float()
            path = str(tmp_path / "ord_small.safetensors")
            state = comfy.model_state.ModelState.open(path)
            target_small.generate(embeds.clone(), max_length=4, mtp=False, do_sample=False, execution_dtype=torch.float32, model_state=state)
            assert state.metadata["ring_extra"] == 0
            state.flush()
            state.save(path)

            saved = comfy.model_state.ModelState.open(path, create="never")
            pending = target_small.model.embed_tokens(torch.tensor([saved.metadata["pending"]]))
            with pytest.raises(ValueError, match="speculative ring headroom"):
                target_small.generate(
                    pending, max_length=6, mtp="dflash8", do_sample=False, execution_dtype=torch.float32,
                    model_state=saved, position_ids=torch.tensor([[saved.metadata["position"]]]),
                )
            # Legacy state missing ring_extra key must also default safely to 0.
            saved.metadata.pop("ring_extra", None)
            with pytest.raises(ValueError, match="speculative ring headroom"):
                target_small.generate(
                    pending, max_length=6, mtp="dflash8", do_sample=False, execution_dtype=torch.float32,
                    model_state=saved, position_ids=torch.tensor([[saved.metadata["position"]]]),
                )
            saved.release()

            # Case 2: stays within sliding_window=32 -> ordinary -> DFlash resume succeeds and matches uninterrupted generation.
            target_wide, _ = _mini_model(torch.float32, sliding_window=32, seed=78, with_dflash=True, dflash_window=32)
            embeds_w = target_wide.get_input_embeddings()(torch.arange(4)[None]).float()
            expected = target_wide.generate(embeds_w.clone(), max_length=10, mtp=False, do_sample=False, execution_dtype=torch.float32)
            path2 = str(tmp_path / "ord_wide.safetensors")
            state2 = comfy.model_state.ModelState.open(path2)
            first = target_wide.generate(embeds_w.clone(), max_length=4, mtp=False, do_sample=False, execution_dtype=torch.float32, model_state=state2)
            assert state2.metadata["ring_extra"] == 0
            state2.flush()
            state2.save(path2)

            saved2 = comfy.model_state.ModelState.open(path2, create="never")
            pending2 = target_wide.model.embed_tokens(torch.tensor([saved2.metadata["pending"]]))
            rest = target_wide.generate(
                pending2, max_length=6, mtp="dflash8", do_sample=False, execution_dtype=torch.float32,
                model_state=saved2, position_ids=torch.tensor([[saved2.metadata["position"]]]),
            )
            saved2.release()
            assert first + rest == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_bf16_drafter_honors_fp32_compute_policy_without_crashing():
    """P1 regression: BF16 drafter codebooks must not override FP32 policy on CPU or crash under execution_dtype=float32."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, _ = _mini_model(torch.bfloat16, sliding_window=8, seed=606, with_dflash=True, dflash_window=16)
            embeds = target.get_input_embeddings()(torch.arange(5)[None]).float()
            expected = target.generate(embeds.clone(), max_length=8, do_sample=False, execution_dtype=torch.float32, mtp=False)
            # Default CPU policy (generate_dtype -> float32) and explicit float32 both fall back cleanly without bmm dtype error.
            assert target.generate(embeds.clone(), max_length=8, do_sample=False, mtp="dflash8") == expected
            assert target.generate(embeds.clone(), max_length=8, do_sample=False, execution_dtype=torch.float32, mtp="dflash8") == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode", [False, "dflash8"])
def test_saved_state_preserves_and_merges_prompt_penalty_history(monkeypatch, tmp_path, mode):
    """P1 regression: initial_tokens and newly supplied turn prompt tokens must persist across ModelState resume."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=909, with_dflash=True, dflash_window=16)
            prompt_ids = [1, 2, 3, 4, 5, 6]
            embeds = target.get_input_embeddings()(torch.tensor([prompt_ids])).float()
            settings = dict(do_sample=False, execution_dtype=torch.float32, repetition_penalty=1.4, presence_penalty=0.8)
            expected = target.generate(embeds.clone(), max_length=12, mtp=False, initial_tokens=prompt_ids, **settings)

            path = str(tmp_path / f"pen_{mode}.safetensors")
            state = comfy.model_state.ModelState.open(path)
            first = target.generate(embeds.clone(), max_length=4, mtp=mode, initial_tokens=prompt_ids, model_state=state, **settings)
            assert set(prompt_ids).issubset(set(state.metadata["penalty_tokens"]))
            state.flush()
            state.save(path)

            saved = comfy.model_state.ModelState.open(path, create="never")
            pending = target.model.embed_tokens(torch.tensor([saved.metadata["pending"]]))
            rest = target.generate(
                pending, max_length=8, mtp=mode, initial_tokens=saved.metadata["pending"],
                model_state=saved, position_ids=torch.tensor([[saved.metadata["position"]]]), **settings,
            )
            assert first + rest == expected

            # Newly supplied Turn-2 prompt tokens must also be merged into penalty history.
            extra_tok = [cfg.vocab_size - 5]
            extra_emb = target.model.embed_tokens(torch.tensor([saved.metadata["pending"] + extra_tok]))
            pos_start = saved.metadata["position"]
            target.generate(
                extra_emb, max_length=2, mtp=mode, initial_tokens=saved.metadata["pending"] + extra_tok,
                model_state=saved, position_ids=torch.arange(pos_start, pos_start + 2).unsqueeze(0), **settings,
            )
            assert extra_tok[0] in saved.metadata["penalty_tokens"]
            assert set(prompt_ids).issubset(set(saved.metadata["penalty_tokens"]))
            saved.release()
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_batched_dflash_penalties_do_not_contaminate_first_sequence():
    """P1 regression: batch > 1 with DFlash must route safely through target-only path without cross-row penalty contamination."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=411, with_dflash=True, dflash_window=16)
            emb0 = target.get_input_embeddings()(torch.tensor([[1, 2, 3, 4]])).float()
            emb1 = target.get_input_embeddings()(torch.tensor([[20, 21, 22, 23]])).float()
            settings = dict(do_sample=False, execution_dtype=torch.float32, repetition_penalty=1.5, presence_penalty=0.7)
            single = target.generate(emb0.clone(), max_length=10, mtp=False, **settings)
            batched = target.generate(torch.cat([emb0, emb1], dim=0), max_length=10, mtp="dflash8", **settings)
            assert batched == single
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_embedded_tokenizer_clears_truncation_and_padding():
    """P1 regression: serialized tokenizer truncation/padding settings must not silently drop prompt tokens."""
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "one": 1, "two": 2, "three": 3, "four": 4, "<|eot|>": 5}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_truncation(max_length=2)
    tok.enable_padding(length=6, pad_id=0, pad_token="[UNK]")
    raw_bytes = tok.to_str().encode("utf-8")

    wrapped = muse._MuseTokenizer.from_pretrained(raw_bytes)
    assert wrapped("one two three four")["input_ids"] == [1, 2, 3, 4]


@pytest.mark.parametrize("source", ["tensor", "bytes", "file", "directory"])
def test_tokenizer_preserves_special_token_policy_without_eot_lookup(tmp_path, source):
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "one": 1, "two": 2, "[BOS]": 3}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 3)])
    raw = tok.to_str().encode()
    if source == "tensor":
        data = torch.tensor(list(raw), dtype=torch.uint8)
    elif source == "bytes":
        data = raw
    else:
        path = tmp_path / "tokenizer.json"
        path.write_bytes(raw)
        data = path if source == "file" else tmp_path
    tokenizer = muse.MuseGlimmerSDTokenizer(tokenizer_data={"tokenizer_json": data})
    assert tokenizer.tokenizer("one two")["input_ids"] == [1, 2]
    assert tokenizer.tokenizer("one two", add_special_tokens=True)["input_ids"] == [3, 1, 2]
    assert tokenizer.tokenizer.get_vocab()["two"] == 2
    assert tokenizer.tokenizer.decode([1, 2]) == "one two"


def test_chunked_long_prefill_and_small_input_attention_flag(monkeypatch):
    """P1 regression: long prefill chunks cleanly (including 1-token tail) and sets small_input=False for seq_len > SPEC_ROWS."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=512, with_dflash=True, dflash_window=16)
            embeds = target.get_input_embeddings()(torch.arange(25)[None] % cfg.vocab_size).float()
            expected_base = target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp=False)

            seen_small = []
            orig_opt = muse.optimized_attention_for_device

            def spy_opt(device, mask=False, small_input=False):
                seen_small.append(small_input)
                return orig_opt(device, mask=mask, small_input=small_input)

            monkeypatch.setattr(muse, "optimized_attention_for_device", spy_opt)
            # Single-shot prefill of 25 > SPEC_ROWS must request small_input=False.
            target.generate(embeds.clone(), max_length=2, do_sample=False, execution_dtype=torch.float32, mtp=False)
            assert False in seen_small

            # Chunked prefill (chunk=8 on 25 tokens -> 8, 8, 8, 1) must match unchunked generation across all modes.
            monkeypatch.setattr(muse, "PREFILL_CHUNK_SIZE", 8)
            assert target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp=False) == expected_base
            assert True in seen_small
            for mode in muse.DFLASH_MODES:
                assert target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp=mode) == expected_base
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("rows", [2, 8, 16])
def test_global_chain_verify_matches_tree_merge(rows):
    """Muse global layers verify a DFlash chain with the causal staircase instead of prefix + tree merge."""
    torch.manual_seed(0)
    batch, heads, kv_heads, head_dim, capacity, past = 1, 8, 2, 128, 64, 37
    dtype = torch.float32
    prefix_k = torch.randn(batch, kv_heads, past, head_dim, dtype=dtype)
    prefix_v = torch.randn(batch, kv_heads, past, head_dim, dtype=dtype)
    xq = torch.randn(batch, heads, rows, head_dim, dtype=dtype)
    xk = torch.randn(batch, kv_heads, rows, head_dim, dtype=dtype)
    xv = torch.randn(batch, kv_heads, rows, head_dim, dtype=dtype)
    spec = []
    for _ in range(rows - 1):
        spec = [spec]
    outs = []
    for cls in (llama.FixedKVCache, muse.MuseGlobalKV):
        cache = cls.zeros(batch, kv_heads, capacity, head_dim, "cpu", dtype, cls.shared(batch, "cpu"))
        cache.append(prefix_k, prefix_v)
        cache.index = past
        cache.set_verification_tree(llama.VerifyTree(spec, rows, "cpu"))
        cache.prepare(rows)
        cache.write(xk, xv)
        outs.append(cache.attend(xq, xk, xv))
    torch.testing.assert_close(outs[1], outs[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rows", [2, 8, 16])
def test_global_kv_mask_visible_is_causal_staircase_with_tree(rows):
    """MuseGlobalKV.prepare_mask/get_mask must expose only slots 0..past+r even with VerifyTree set."""
    batch, kv_heads, head_dim, capacity, past = 1, 2, 128, 64, 37
    dtype = torch.float32
    spec = []
    for _ in range(rows - 1):
        spec = [spec]
    cache = muse.MuseGlobalKV.zeros(batch, kv_heads, capacity, head_dim, "cpu", dtype, muse.MuseGlobalKV.shared(batch, "cpu"))
    cache.index = past
    cache.set_verification_tree(llama.VerifyTree(spec, rows, "cpu"))
    cache.prepare(rows)
    cache.prepare_mask(rows, dtype)
    mask = cache.get_mask(rows, dtype)

    assert mask.shape == (batch, 1, rows, capacity)
    slots = torch.arange(capacity)
    queries = torch.arange(past, past + rows)[:, None]
    expected_visible = (slots[None, :] <= queries).view(batch, 1, rows, capacity)
    expected_mask = torch.zeros_like(mask).masked_fill_(~expected_visible, float("-inf"))
    assert torch.equal(mask, expected_mask)
    for r in range(rows):
        row_mask = mask[0, 0, r]
        assert torch.all(row_mask[:past + r + 1] == 0.0)
        assert torch.all(row_mask[past + r + 1:] == float("-inf"))


@pytest.mark.parametrize("accepted", [1, 3, 7])
def test_global_kv_explicit_attention_no_leakage_after_rollback(accepted):
    """Explicit attention over full cache (with poisoned stale tail) + rollback + re-verify must never leak."""
    torch.manual_seed(123)
    batch, heads, kv_heads, head_dim, capacity, past, rows = 1, 8, 2, 128, 64, 37, 8
    dtype = torch.float32
    spec = []
    for _ in range(rows - 1):
        spec = [spec]
    tree = llama.VerifyTree(spec, rows, "cpu")
    cache = muse.MuseGlobalKV.zeros(batch, kv_heads, capacity, head_dim, "cpu", dtype, muse.MuseGlobalKV.shared(batch, "cpu"))

    # Prefill prefix and poison stale tail slots [past + rows .. capacity - 1].
    prefix_k = torch.randn(batch, kv_heads, past, head_dim, dtype=dtype)
    prefix_v = torch.randn(batch, kv_heads, past, head_dim, dtype=dtype)
    cache.append(prefix_k, prefix_v)
    cache.index = past
    cache.key[:, :, past + rows:].fill_(1e4)
    cache.value[:, :, past + rows:].fill_(1e4)

    # First verify step (M=8) with explicit attention using prepare_mask/get_mask.
    xq1 = torch.randn(batch, heads, rows, head_dim, dtype=dtype)
    xk1 = torch.randn(batch, kv_heads, rows, head_dim, dtype=dtype)
    xv1 = torch.randn(batch, kv_heads, rows, head_dim, dtype=dtype)
    cache.set_verification_tree(tree)
    cache.prepare(rows)
    cache.prepare_mask(rows, dtype)
    cache.write(xk1, xv1)
    mask1 = cache.get_mask(rows, dtype)
    actual1 = F.scaled_dot_product_attention(xq1, cache.key, cache.value, attn_mask=mask1, enable_gqa=True)
    # Reference strictly over prefix + verify rows with causal mask (never sees tail 45..63).
    ref_k1 = torch.cat((prefix_k, xk1), dim=2)
    ref_v1 = torch.cat((prefix_v, xv1), dim=2)
    causal1 = torch.triu(torch.full((rows, past + rows), float("-inf"), dtype=dtype), diagonal=past + 1)
    expected1 = F.scaled_dot_product_attention(xq1, ref_k1, ref_v1, attn_mask=causal1, enable_gqa=True)
    torch.testing.assert_close(actual1, expected1, rtol=1e-5, atol=1e-5)

    # Commit `accepted` tokens by advancing rows and rolling back rejected tail, then poison rejected slots with 1e4/nan.
    cache.advance(rows)
    cache.rollback(rows - accepted)
    assert cache.index == past + accepted
    # Overwrite rejected slots [past + accepted + rows .. capacity - 1] with NaN and rejected verify slots
    # [past + accepted .. past + accepted + rows - 1] will be overwritten by step 2; poison stale beyond step 2
    # with both NaN (checked via mask==-inf) and 1e4 (checked via explicit attention).
    committed_k = torch.cat((prefix_k, xk1[:, :, :accepted]), dim=2)
    committed_v = torch.cat((prefix_v, xv1[:, :, :accepted]), dim=2)
    next_past = past + accepted
    cache.key[:, :, next_past + rows:].fill_(float("nan"))
    cache.value[:, :, next_past + rows:].fill_(float("nan"))

    # Second verify step (M=8) over the updated committed prefix.
    xq2 = torch.randn(batch, heads, rows, head_dim, dtype=dtype)
    xk2 = torch.randn(batch, kv_heads, rows, head_dim, dtype=dtype)
    xv2 = torch.randn(batch, kv_heads, rows, head_dim, dtype=dtype)
    cache.prepare(rows)
    cache.prepare_mask(rows, dtype)
    cache.write(xk2, xv2)
    mask2 = cache.get_mask(rows, dtype)
    # Every stale slot past next_past + r must be strictly masked out (-inf).
    for r in range(rows):
        assert torch.all(mask2[0, 0, r, next_past + r + 1:] == float("-inf"))
    # Replace NaNs in stale region with huge finite 1e4 so IEEE 0*NaN in reference matmul doesn't mask real checks,
    # and also verify finite output with strict equivalence against the unpoisoned causal prefix+verify reference.
    cache.key[:, :, next_past + rows:].fill_(1e4)
    cache.value[:, :, next_past + rows:].fill_(1e4)
    actual2 = F.scaled_dot_product_attention(xq2, cache.key, cache.value, attn_mask=mask2, enable_gqa=True)
    ref_k2 = torch.cat((committed_k, xk2), dim=2)
    ref_v2 = torch.cat((committed_v, xv2), dim=2)
    causal2 = torch.triu(torch.full((rows, next_past + rows), float("-inf"), dtype=dtype), diagonal=next_past + 1)
    expected2 = F.scaled_dot_product_attention(xq2, ref_k2, ref_v2, attn_mask=causal2, enable_gqa=True)
    assert torch.isfinite(actual2).all()
    torch.testing.assert_close(actual2, expected2, rtol=1e-5, atol=1e-5)

    # Also verify preferred_attention forward path through MuseGlimmerAttention uses cache.get_mask() with zero leakage.
    model, cfg = _mini_model(dtype, seed=7)
    attn_layer = model.model.layers[3].self_attn
    attn_layer.comfy_attention.method = "test"
    attn_layer.comfy_attention.params = {}
    h = torch.randn(batch, rows, cfg.hidden_size, dtype=dtype)
    freqs = model.model.compute_freqs_cis(torch.arange(next_past, next_past + rows)[None], "cpu")
    gl_cache = muse.MuseGlobalKV.zeros(batch, cfg.num_key_value_heads, capacity, cfg.head_dim, "cpu", dtype, muse.MuseGlobalKV.shared(batch, "cpu"))
    pk = torch.randn(batch, cfg.num_key_value_heads, next_past, cfg.head_dim, dtype=dtype)
    pv = torch.randn(batch, cfg.num_key_value_heads, next_past, cfg.head_dim, dtype=dtype)
    gl_cache.append(pk, pv)
    gl_cache.index = next_past
    gl_cache.key[:, :, next_past + rows:].fill_(1e4)
    gl_cache.value[:, :, next_past + rows:].fill_(1e4)
    gl_cache.set_verification_tree(tree)
    gl_cache.prepare(rows)
    gl_cache.prepare_mask(rows, dtype)
    with torch.inference_mode():
        out_pref, _ = attn_layer(h, freqs, cache=gl_cache, spec_decode=True)
        # Compare against a clean cache with only committed prefix (no poisoned tail).
        clean_cache = muse.MuseGlobalKV.zeros(batch, cfg.num_key_value_heads, next_past + rows, cfg.head_dim, "cpu", dtype, muse.MuseGlobalKV.shared(batch, "cpu"))
        clean_cache.append(pk, pv)
        clean_cache.index = next_past
        clean_cache.set_verification_tree(tree)
        clean_cache.prepare(rows)
        clean_cache.prepare_mask(rows, dtype)
        out_clean, _ = attn_layer(h, freqs, cache=clean_cache, spec_decode=True)
    torch.testing.assert_close(out_pref, out_clean, rtol=1e-5, atol=1e-5)


def test_muse_prefetch_depth_weakref_does_not_duplicate_state_dict():
    from types import SimpleNamespace

    cfg = muse.MuseGlimmerConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, sliding_window=8,
    )
    model = muse.MuseGlimmerModel(cfg, device="cpu", dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    before_keys = set(model.state_dict().keys())

    # Without _v allocations.
    assert model._muse_prefetch_depth() == 1
    assert "_vbar_layers_ref" not in model._modules
    assert set(model.state_dict().keys()) == before_keys
    assert not any("_vbar_layers_ref" in k for k in model.state_dict().keys())

    # With fake _v allocations on a layer submodule (cached weakref path).
    watermark = [0]
    vbar = SimpleNamespace(base_addr=0, get_watermark=lambda: watermark[0])
    mod = model.layers[0].self_attn.q_proj
    mod._v = (vbar, 64, 16)
    assert model._muse_prefetch_depth() == muse.PREFETCH_DEPTH
    watermark[0] = 1
    assert model._muse_prefetch_depth() == 1
    assert "_vbar_layers_ref" not in model._modules
    assert set(model.state_dict().keys()) == before_keys
    assert not any("_vbar_layers_ref" in k for k in model.state_dict().keys())
