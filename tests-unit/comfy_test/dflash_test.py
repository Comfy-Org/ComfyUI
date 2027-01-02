import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops
import comfy.model_prefetch
import comfy.model_state
import comfy.sd
import comfy.text_encoders.dflash as dflash
import comfy.text_encoders.qwen35 as qwen35
from comfy.text_encoders.dflash import DFlash, DynamicConv, CandidateSelector
from comfy.text_encoders.qwen35 import VerifyTree, tree_spec
from comfy.text_encoders.token_stream import stream_generated_tokens
from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids
from qwen35_decode_test import _tiny_model


def config():
    return SimpleNamespace(
        hidden_size=32, intermediate_size=64, mlp_activation="silu",
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_hidden_layers=2, vocab_size=40, sliding_window=16, rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000000},
        dflash_config={"conv_group_size": 4, "conv_kernel_size": 2, "selector_rank": 8,
                       "selector_top_k": 8, "mask_token_id": 39, "target_layer_ids": [1, 3]},
    )


def fill(model):
    for p in model.parameters():
        p.data.normal_(0, 0.1)
    return model


@pytest.mark.parametrize("rows", [8, 16])
def test_dflash_is_exactly_one_chain(rows):
    tree = VerifyTree(tree_spec((1,) * (rows - 1)), rows, "cpu")
    assert (tree.rows, tree.chain, tree.fanout) == (rows, rows - 1, 1)
    assert tree.parent == list(range(-1, rows - 1))
    assert tree.positions.tolist() == [list(range(rows))]
    assert tree.mask.tolist() == [(1 << n) - 1 for n in range(1, rows + 1)]


def test_dynamic_conv_has_no_cross_block_history():
    torch.manual_seed(3)
    conv = fill(DynamicConv(config(), "cpu", torch.float32, comfy.ops.manual_cast))
    x = torch.randn(2, 8, 32)
    actual, kernel = conv.prepare(x)
    dynamic = conv.kernel_projection(x).reshape(2, 8, 2, 2, 8).repeat_interleave(4, -1)
    expected = torch.zeros_like(x)
    for time in range(8):
        for lag in range(min(time + 1, 2)):
            expected[:, time] += (conv.base_kernel[0, lag] + dynamic[:, time, 0, lag]) * x[:, time - lag]
    torch.testing.assert_close(actual, expected)
    altered = x.clone()
    altered[:, -1] += 100
    changed, _ = conv.prepare(altered)
    torch.testing.assert_close(changed[:, :-1], actual[:, :-1], rtol=0, atol=0)
    assert kernel.shape == (2, 8, 2, 8)


def test_selector_uses_predecessor_not_independent_argmax():
    selector = CandidateSelector(config(), "cpu", torch.float32, comfy.ops.manual_cast)
    for p in selector.parameters():
        p.data.zero_()
    selector.hidden_projection.weight.data[0, 0] = 1
    selector.predecessor_codebook.weight.data[2, 0] = 2
    selector.predecessor_codebook.weight.data[3, 0] = -2
    selector.successor_codebook.weight.data[3, 0] = 1
    selector.successor_codebook.weight.data[4, 0] = -1
    hidden = torch.ones(1, 7, 32)
    logits = torch.full((1, 7, 40), -100.0)
    logits[:, :, 3] = 0.0
    logits[:, :, 4] = 0.5
    path = selector(hidden, logits, torch.tensor([[2]]))
    assert path[0, :2].tolist() == [3, 4]


def test_ring_cache_matches_fresh_context_after_partial_acceptance(monkeypatch):
    torch.manual_seed(17)
    model = fill(DFlash(config(), "cpu", torch.float32, comfy.ops.manual_cast))
    head = fill(comfy.ops.manual_cast.Linear(32, 40, bias=False))
    contexts = torch.randn(1, 80, 64)
    embeds = torch.randn(1, 8, 32)
    anchor = torch.tensor([[2]])
    cache = model.init_cache(1, "cpu", torch.float32)
    observed = []
    original = model.candidate_selector.forward

    def capture(hidden, logits, token):
        observed.append(logits.clone())
        return original(hidden, logits, token)

    monkeypatch.setattr(model.candidate_selector, "forward", capture)
    previous = 0
    for pos in (11, 12, 15, 23, 25, 32, 33, 41, 49):
        n = pos - previous
        context = contexts[:, previous:pos]
        if previous:
            context = torch.nn.functional.pad(context, (0, 0, 0, 8 - n))
        model(embeds.clone(), context, pos, n, cache, head, anchor, False)
        start = max(0, pos - model.window + 1)
        model(embeds.clone(), contexts[:, start:pos], pos, pos - start,
              model.init_cache(1, "cpu", torch.float32), head, anchor, False)
        torch.testing.assert_close(observed[-2], observed[-1], atol=1e-6, rtol=1e-5)
        previous = pos


@pytest.mark.parametrize("accepted", [0, 3, 7])
def test_external_draft_rejection_length_stop_and_no_mtp(monkeypatch, accepted):
    model = _tiny_model(monkeypatch)
    model.mtp = None
    embeds = torch.randn(1, 5, 64)
    settings = dict(do_sample=False, repetition_penalty=1.2, presence_penalty=0.3)
    expected = model.generate(embeds.clone(), max_length=40, mtp=False, **settings)
    calls = []

    class Draft:
        window = 16
        mask_token_id = 0
        target_layers = [1, 2]

        def init_cache(self, batch, device, dtype, block_size):
            return []

        def __call__(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
            start = pos - embeds.shape[1] + 1
            tokens = (expected[start:start + 7] + [0] * 7)[:7]
            if accepted < 7:
                tokens[accepted] = (tokens[accepted] + 1) % 97
            calls.append((pos, context_length))
            return torch.tensor([tokens], device=x.device)

    draft = Draft()
    model.dflash = draft
    assert model.generate(embeds.clone(), max_length=40, mtp="dflash auto", **settings) == expected
    assert all(b[0] - a[0] == accepted + 1 for a, b in zip(calls, calls[1:]))
    for length in (0, 1, 2, 7, 8, 9, 16):
        assert model.generate(embeds.clone(), max_length=length, mtp="dflash auto", **settings) == expected[:length]
    stop = expected[12]
    assert model.generate(embeds.clone(), max_length=40, stop_tokens=[stop], mtp="dflash auto", **settings) == expected[:expected.index(stop) + 1]
    calls.clear()
    assert model.generate(embeds.clone(), max_length=40, mtp=False, **settings) == expected
    assert calls == []


@pytest.fixture(scope="module")
def greedy_tokens():
    return {}


@pytest.mark.parametrize("mode,slots,length,switches", [
    ("dflash auto", 16, 288, [8]),
    ("dflash auto", 16, 289, [8, 16, 8, 16]),
    ("dflash8", 16, 289, [8]),
    ("dflash16", 16, 289, [16]),
    ("dflash auto", 8, 289, [8]),
])
def test_budget_depth_switches_preserve_tokens_and_ring_cache(monkeypatch, mode, slots, length, switches, greedy_tokens):
    monkeypatch.setattr(qwen35, "SPEC_ROWS", slots)
    monkeypatch.setattr(dflash, "SPEC_ROWS", slots)
    target = _tiny_model(monkeypatch)
    target.mtp = None
    embeds = torch.randn(1, 5, 64)
    # _tiny_model seeds the weights and embeddings identically for each draft mode.
    if (slots, length) not in greedy_tokens:
        greedy_tokens[slots, length] = target.generate(embeds.clone(), max_length=length, stop_tokens=[], do_sample=False, mtp=False)
    expected = greedy_tokens[slots, length]
    observed = []
    calls = 0

    class Draft:
        window = 16
        mask_token_id = 0
        target_layers = [1, 2]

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
            if 4 <= calls < 20:
                tokens[0] = (tokens[0] + 1) % 97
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
    actual = target.generate(embeds.clone(), max_length=length, stop_tokens=[], do_sample=False, mtp=mode)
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


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("mode", [True, "dflash8", "dflash16", "dflash auto"])
def test_real_drafter_with_native_target_and_multimodal_positions(monkeypatch, image, sampled, mode):
    def draw(weights, num_samples, generator=None):
        return ((weights.cumsum(-1) / weights.sum(-1, keepdim=True)) < 0.73).sum(-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", draw)
    target = _tiny_model(monkeypatch)
    target.mtp = None
    cfg = config()
    cfg.hidden_size, cfg.vocab_size = 64, 97
    cfg.dflash_config["target_layer_ids"] = [0, 2]
    cfg.dflash_config["selector_top_k"] = 16
    draft = fill(DFlash(cfg, "cpu", torch.float32, comfy.ops.manual_cast))
    embeds = torch.randn(1, 24 if image else 5, 64)
    info = [{"type": "image", "index": 3, "size": 16, "extra": torch.tensor([[1, 8, 8]])}] if image else []
    positions = qwen2vl_mrope_position_ids(info, embeds.shape[1], "cpu")
    settings = dict(do_sample=sampled, max_length=40, position_ids=positions, repetition_penalty=1.2,
                    presence_penalty=0.5, temperature=0.7, top_k=7, top_p=0.95, min_p=0.05)
    expected = target.generate(embeds.clone(), mtp=False, **settings)
    target.dflash = draft
    prefixes = []
    with stream_generated_tokens(lambda ids: prefixes.append(ids.copy())):
        assert target.generate(embeds.clone(), mtp=mode, **settings) == expected
    assert prefixes[-1] == expected
    assert all(ids == expected[:len(ids)] for ids in prefixes)


@pytest.mark.parametrize("mode", [True, False, "2", "dflash8", "dflash16", "dflash auto"])
@pytest.mark.parametrize("native_mtp", [False, True])
@pytest.mark.parametrize("bundled_dflash", [False, True])
def test_mode_routing_with_bundled_drafter(monkeypatch, mode, native_mtp, bundled_dflash):
    target = _tiny_model(monkeypatch)
    if not native_mtp:
        target.mtp = None
    target.dflash = object() if bundled_dflash else None
    monkeypatch.setattr(target, "_generate_mtp", lambda *args, **kwargs: "mtp")
    monkeypatch.setattr(qwen35, "generate_dflash", lambda *args, **kwargs: args[5])
    monkeypatch.setattr(qwen35.BaseGenerate, "generate", lambda *args, **kwargs: "ordinary")
    if mode in dflash.DFLASH_MODES and not bundled_dflash:
        with pytest.raises(ValueError, match="no DFlash drafter"):
            target.generate(torch.zeros(1, 1, 64), mtp=mode)
        return
    if mode in dflash.DFLASH_MODES:
        expected = mode
    elif mode is True and not native_mtp and bundled_dflash:
        expected = "dflash auto"
    else:
        expected = "mtp" if mode and native_mtp else "ordinary"
    assert target.generate(torch.zeros(1, 1, 64), mtp=mode) == expected


def test_manual_dflash_requires_weights_and_supported_width(monkeypatch):
    target = _tiny_model(monkeypatch)
    embeds = torch.zeros(1, 1, 64)
    for mode in ("dflash8", "dflash16", "dflash auto"):
        with pytest.raises(ValueError, match="no DFlash drafter"):
            target.generate(embeds, mtp=mode)
    target.dflash = object()
    monkeypatch.setattr(qwen35, "SPEC_ROWS", 8)
    with pytest.raises(ValueError, match="sixteen-row"):
        target.generate(embeds, mtp="dflash16")


@pytest.mark.parametrize("mode", ["dflash8", "dflash16", "dflash auto"])
def test_dflash_saved_state_continuation(monkeypatch, tmp_path, mode):
    target = _tiny_model(monkeypatch)
    cfg = config()
    cfg.hidden_size, cfg.vocab_size = 64, 97
    cfg.dflash_config["target_layer_ids"] = [0, 2]
    target.dflash = fill(DFlash(cfg, "cpu", torch.float32, comfy.ops.manual_cast))
    embeds = torch.randn(1, 5, 64)
    settings = dict(do_sample=False, repetition_penalty=1.2, presence_penalty=0.8)
    expected = target.generate(embeds.clone(), max_length=24, mtp=False, **settings)
    for cutoff in (2, 7, 9):
        path = str(tmp_path / f"{cutoff}.safetensors")
        state = comfy.model_state.ModelState.open(path)
        first = target.generate(embeds.clone(), max_length=cutoff, mtp=mode, model_state=state, **settings)
        assert state.metadata["length"] == embeds.shape[1] + cutoff - 1
        state.flush()
        state.save(path)
        saved = comfy.model_state.ModelState.open(path, create="never")
        pending = target.model.embed_tokens(torch.tensor([saved.metadata["pending"]]))
        rest = target.generate(pending, max_length=24 - cutoff, mtp=mode, model_state=saved,
                               position_ids=torch.tensor([[saved.metadata["position"]]]), **settings)
        saved.release()
        assert first + rest == expected


@pytest.mark.parametrize("mode", [False, True, "tree2s2", "dflash8", "dflash16", "dflash auto"])
@pytest.mark.parametrize("native_mtp", [False, True])
def test_loading_excludes_inactive_drafter(monkeypatch, mode, native_mtp):
    target = _tiny_model(monkeypatch)
    mtp = target.mtp
    if not native_mtp:
        target.mtp = None
    cfg = config()
    cfg.hidden_size, cfg.vocab_size = 64, 97
    target.dflash = fill(DFlash(cfg, "cpu", torch.float32, comfy.ops.manual_cast))
    target.generation_mode = mode
    modules = {m for root in target.get_dynamic_vram__modules() for m in root.modules()}
    patcher = comfy.model_patcher.ModelPatcher(target, torch.device("cpu"), torch.device("cpu"))
    loading = patcher._load_list(for_dynamic=True, default_device=torch.device("cpu"), modules=modules)
    loaded = {entry[-2] for entry in loading}
    using_dflash = mode in dflash.DFLASH_MODES or mode is True and not native_mtp
    assert (target.dflash.fc in loaded) == using_dflash
    assert (target.dflash.layers[0].attention_conv.kernel_projection in loaded) == using_dflash
    assert (mtp.fc in loaded) == bool(native_mtp and mode and not using_dflash)
    assert target.model.embed_tokens in loaded
    assert target.model.lm_head in loaded
    units, last = target.get_dynamic_vram__units()
    assert all(m in modules for unit in units + last for root in (unit if isinstance(unit, (list, tuple)) else [unit]) for m in root.modules())


def test_bundled_drafter_native_state_dict_roundtrip(monkeypatch):
    target = _tiny_model(monkeypatch)
    cfg = config()
    cfg.hidden_size, cfg.vocab_size, cfg.num_target_layers = 64, 97, 4
    cfg.dflash_config["target_layer_ids"] = [0, 2]
    target.dflash = fill(DFlash(cfg, "cpu", torch.float32, comfy.ops.manual_cast))
    state = target.state_dict()
    config_data = json.loads(state["dflash.config"].numpy().tobytes())
    restored = type(target)({**vars(target.model.config), "dflash": config_data}, torch.float32, "cpu", comfy.ops.manual_cast)
    restored.load_state_dict(state, strict=True)
    assert restored.dflash.target_layers == [1, 3]
    for key, value in state.items():
        assert torch.equal(restored.state_dict()[key], value), key
    restored.generation_mode = "dflash auto"
    units, last = restored.get_dynamic_vram__units()
    roots = [root for unit in units + last for root in (unit if isinstance(unit, (list, tuple)) else [unit])]
    assert restored.dflash.fc in roots and restored.dflash.norm in roots
    assert restored.dflash.candidate_selector in roots
    assert all(layer in roots for layer in restored.dflash.layers)


@pytest.mark.parametrize("native_mtp", [False, True])
@pytest.mark.parametrize("tied_head", [False, True])
@pytest.mark.parametrize("rows", [8, 16])
@pytest.mark.parametrize("separate_owner", [False, True])
def test_dflash_selection_uses_one_declared_prefetch_unit(monkeypatch, native_mtp, tied_head, rows, separate_owner):
    target = _tiny_model(monkeypatch)
    if not native_mtp:
        target.mtp = None
    if tied_head:
        del target.model.lm_head
    cfg = config()
    cfg.hidden_size, cfg.vocab_size = 64, 97
    cfg.dflash_config["target_layer_ids"] = [0, 2]
    target.dflash = fill(DFlash(cfg, "cpu", torch.float32, comfy.ops.manual_cast))
    head = target.model.embed_tokens if tied_head else target.model.lm_head
    target.generation_mode = "dflash8"
    units, _ = target.get_dynamic_vram__units()
    unit = next(unit for unit in units if isinstance(unit, (list, tuple)) and head in unit)
    assert unit[0] is head
    assert target.dflash.norm in unit and target.dflash.candidate_selector in unit
    assert target.mtp not in unit
    queues, owners = [], []
    graph_owners = {} if separate_owner else None
    make = comfy.model_prefetch.make_prefetch_queue
    pop = comfy.model_prefetch.prefetch_queue_pop

    def record_queue(queue, device, options):
        queues.append(queue)
        return make(queue, device, options)

    def record_pop(queue, device, module, *args, **kwargs):
        owners.append(module)
        return pop(queue, device, module, *args, **kwargs)

    monkeypatch.setattr(comfy.model_prefetch, "make_prefetch_queue", record_queue)
    monkeypatch.setattr(comfy.model_prefetch, "prefetch_queue_pop", record_pop)
    draft = target.dflash
    draft(torch.randn(1, rows, 64), torch.randn(1, 5, 128), 5, 5,
          draft.init_cache(1, "cpu", torch.float32, rows), head, torch.tensor([[2]]), True, graph_owners)
    assert set(queues[0][-1]).issubset(unit)
    assert queues[0][-1][0] is head
    real_owners = [draft.fc, *draft.layers, head]
    assert owners[:-1] == ([graph_owners[module] for module in real_owners] if separate_owner else real_owners)


@pytest.mark.parametrize("native_mtp", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_bundled_drafter_load_clip(monkeypatch, tmp_path, native_mtp, quantized):
    target = _tiny_model(monkeypatch)
    target.model.config.mtp = native_mtp
    if not native_mtp:
        target.mtp = None
    cfg = config()
    cfg.hidden_size, cfg.vocab_size, cfg.num_target_layers = 64, 97, 4
    cfg.dflash_config["target_layer_ids"] = [0, 2]
    target.dflash = fill(DFlash(cfg, "cpu", torch.float32, comfy.ops.manual_cast))
    state = target.state_dict()
    if quantized:
        state["dflash.fc.weight"] = torch.randint(-128, 128, (64, 64), dtype=torch.int8)
        state["dflash.fc.weight_s_rel"] = torch.full((64, 8), 0.5, dtype=torch.float8_e4m3fn)
        state["dflash.fc.weight_s_channel"] = torch.ones(64)
        state["dflash.fc.comfy_quant"] = torch.tensor(list(json.dumps({
            "format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 64,
        }).encode()), dtype=torch.uint8)
    packaged = {key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key: value for key, value in state.items()}
    path = tmp_path / "bundled.safetensors"
    tokens = ["<unk>", "<|endoftext|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>"] + [f"token{i}" for i in range(5, 97)]
    tokenizer_json = Tokenizer(WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="<unk>")).to_str()
    save_file(packaged, path, metadata={"qwen35_2b_tokenizer_json": tokenizer_json})
    monkeypatch.setitem(qwen35.QWEN35_MODELS, "qwen35_2b", qwen35.QWEN35_MODELS["tiny"])
    clip = comfy.sd.load_clip([str(path)], model_options={
        "load_device": torch.device("cpu"), "offload_device": torch.device("cpu"),
        "dtype": torch.float32,
        "qwen35_2b_model_config": {k: v for k, v in vars(target.model.config).items() if k != "stop_tokens"},
    }, disable_dynamic=True)
    restored = clip.cond_stage_model.qwen35_2b.transformer
    assert isinstance(restored.dflash, DFlash)
    assert restored.dflash.mask_token_id == cfg.dflash_config["mask_token_id"]
    assert (restored.mtp is not None) == native_mtp
    assert restored.model.config.stop_tokens == [1, 2]
    assert clip.tokenizer.qwen35_2b.tokenizer.get_vocab()["<|image_pad|>"] == 3
    if quantized:
        assert restored.dflash.fc.comfy_gemv_optimized
        assert restored.dflash.fc.quant_format == "asym_w4a8_int8"
    actual = restored.state_dict()
    assert actual.keys() == state.keys()
    for key, value in state.items():
        assert actual[key].dtype == value.dtype and actual[key].shape == value.shape, key
        assert torch.equal(actual[key].view(torch.uint8), value.view(torch.uint8)), key


@pytest.mark.parametrize("heads,kv_heads,length,cap", [(32, 4, 16, 80), (16, 8, 8, 40), (8, 1, 3, 17)])
def test_gqa_folded_attention_matches_sdpa(heads, kv_heads, length, cap):
    torch.manual_seed(0)
    q = torch.randn(2, heads, length, 64)
    k = torch.randn(2, kv_heads, cap, 64)
    v = torch.randn(2, kv_heads, cap, 64)
    mask = torch.zeros(length, cap).masked_fill_(torch.rand(length, cap) < 0.3, float("-inf"))
    mask[:, 0] = 0
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
    ref = ref.transpose(1, 2).reshape(2, length, heads * 64)
    torch.testing.assert_close(dflash.gqa_folded_attention(q, k, v, mask), ref, rtol=1e-5, atol=1e-5)


def test_candidate_selector_casts_fp32_codebooks_to_bf16():
    cfg = SimpleNamespace(
        hidden_size=16, vocab_size=32,
        dflash_config={"selector_rank": 8, "selector_top_k": 4},
    )
    sel = CandidateSelector(cfg, device="cpu", dtype=torch.bfloat16, ops=comfy.ops.disable_weight_init)
    with torch.no_grad():
        sel.hidden_projection.weight.normal_(std=0.1)
        sel.predecessor_codebook.weight = torch.nn.Parameter(torch.randn(32, 8, dtype=torch.float32))
        sel.successor_codebook.weight = torch.nn.Parameter(torch.randn(32, 8, dtype=torch.float32))
    hidden = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    logits = torch.randn(1, 4, 32, dtype=torch.bfloat16)
    anchor = torch.tensor([[3]], dtype=torch.long)
    out = sel(hidden, logits, anchor)
    assert out.shape == (1, 4) and out.dtype == torch.long


def test_next_dflash_width_auto_promotion_and_hysteresis():
    # Creative-short (tau~2.5): never promotes on 4-step or 16-step window.
    creative = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3]
    assert dflash._next_dflash_width(8, creative[:4], 512, False, True, 2) == (8, False)
    assert dflash._next_dflash_width(8, creative, 512, False, True, 2) == (8, True)

    # Chat-short: 3/4 full hits with remaining < 256 and enable_graph=True stays at 8.
    high = [8, 8, 6, 8]
    assert dflash._next_dflash_width(8, high, 255, False, True, 8) == (8, False)
    assert dflash._next_dflash_width(8, high * 4, 255, False, True, 8) == (8, True)
    # Once M16 has already been visited, graph capture cost is paid so promotion is allowed even with small remaining.
    assert dflash._next_dflash_width(8, high, 64, True, True, 8) == (16, True)

    # HumanEval / GSM8K (max_length=512): 3/4 full hits promotes immediately at step 4.
    assert dflash._next_dflash_width(8, high, 512 - 30, False, True, 8) == (16, True)
    assert dflash._next_dflash_width(8, [8, 8, 5, 4], 480, False, True, 4) == (8, False)

    # Streaming (enable_graph=False): promotes at step 4 even when remaining < 256.
    assert dflash._next_dflash_width(8, high, 32, False, False, 8) == (16, True)

    # Long coding (2048): promotes at step 4.
    assert dflash._next_dflash_width(8, [8, 8, 8, 8], 2048 - 33, False, True, 8) == (16, True)

    # Demotion hysteresis on 16-step window: low tau drops 16 -> 8, high context_length or healthy tau stays at 16.
    low_tau = [4] * 16
    assert dflash._next_dflash_width(16, low_tau[:4], 512, True, True, 4) == (16, False)
    assert dflash._next_dflash_width(16, low_tau, 512, True, True, 4) == (8, True)
    assert dflash._next_dflash_width(16, low_tau, 512, True, True, 9) == (16, True)
    assert dflash._next_dflash_width(16, [8, 8] + [4] * 14, 512, True, True, 4) == (16, True)
    assert dflash._next_dflash_width(16, [8, 8] + [4] * 13 + [3], 512, True, True, 4) == (8, True)
    assert dflash._next_dflash_width(16, [8] + [4] * 15, 512, True, True, 4) == (8, True)
    assert dflash._next_dflash_width(16, [8, 8] + [5] * 14, 512, True, True, 5) == (16, True)

    # Budget exhausted or EOS reached (remaining <= 0): never trigger a width/cache switch.
    assert dflash._next_dflash_width(8, [8, 8, 8, 8], 0, True, False, 8) == (8, False)
    assert dflash._next_dflash_width(8, [8] * 16, -3, True, False, 8) == (8, False)
    assert dflash._next_dflash_width(16, low_tau, 0, True, True, 4) == (16, False)

    # Sliding-window promotion on step 5 after step 4 missed the 3/4 threshold.
    assert dflash._next_dflash_width(8, [1, 1, 8, 8], 512, False, True, 8) == (8, False)
    assert dflash._next_dflash_width(8, [1, 1, 8, 8, 8], 512, False, True, 8) == (16, True)

    # Repeated 8 -> 16 -> 8 -> 16 width switches across hit windows.
    hits = []
    width, visited = 8, False
    switches = [width]
    for commit_len in ([8, 8, 8, 8] + [4] * 16 + [8, 8, 8, 8]):
        hits.append(commit_len)
        next_width, reset = dflash._next_dflash_width(width, hits, 512, visited, True, 4)
        if reset:
            hits.clear()
        if next_width != width:
            width = next_width
            visited = visited or width == 16
            switches.append(width)
    assert switches == [8, 16, 8, 16]


def test_generate_dflash_cleans_up_prefetch_queues_if_prefill_raises(monkeypatch):
    target = _tiny_model(monkeypatch)
    target.mtp = None
    cfg = config()
    cfg.hidden_size, cfg.vocab_size = 64, 97
    cfg.dflash_config["target_layer_ids"] = [0, 2]
    target.dflash = fill(DFlash(cfg, "cpu", torch.float32, comfy.ops.manual_cast))

    cleaned = []
    monkeypatch.setattr(comfy.model_prefetch, "cleanup_prefetch_queues", lambda: cleaned.append(True))

    def boom(*args, **kwargs):
        raise RuntimeError("prefill failure")

    monkeypatch.setattr(target, "prefill", boom)
    with pytest.raises(RuntimeError, match="prefill failure"):
        target.generate(torch.randn(1, 5, 64), max_length=8, mtp="dflash8")
    assert cleaned == [True]


def test_dflash_width_switch_uses_persistent_scratch_buffers(monkeypatch):
    import contextlib

    monkeypatch.setattr(qwen35, "SPEC_ROWS", 16)
    monkeypatch.setattr(dflash, "SPEC_ROWS", 16)
    target = _tiny_model(monkeypatch)
    target.mtp = None
    embeds = torch.randn(1, 5, 64)
    expected = target.generate(embeds.clone(), max_length=289, stop_tokens=[], do_sample=False, mtp=False)
    calls = 0
    switches = []
    allocs = []
    seen_buffers = []
    cleanup_calls = []

    class Draft:
        window = 16
        mask_token_id = 0
        target_layers = [1, 2]

        def init_cache(self, batch, device, dtype, block_size):
            return [torch.full((2, batch, 1, self.window + block_size, 1), -1, device=device, dtype=dtype)]

        def init_scratch_buffers(self, batch, device, dtype, block_size):
            allocs.append(block_size)
            return ("buf", block_size)

        def __call__(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None, buffers=None):
            nonlocal calls
            rows = x.shape[1]
            if not switches or switches[-1] != rows:
                switches.append(rows)
            if calls > 0:
                seen_buffers.append((rows, buffers, len(cleanup_calls)))
            index = pos - embeds.shape[1] + 1
            tokens = (expected[index:index + rows - 1] + [0] * rows)[:rows - 1]
            if 4 <= calls < 20:
                tokens[0] = (tokens[0] + 1) % 97
            calls += 1
            return torch.tensor([tokens], device=x.device)

    target.dflash = Draft()
    monkeypatch.setattr(comfy.model_prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(comfy.model_prefetch, "malloc_graph_scope", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(comfy.model_prefetch, "cleanup_malloc_graph", lambda: cleanup_calls.append(True))

    actual = target.generate(embeds.clone(), max_length=289, stop_tokens=[], do_sample=False, mtp="dflash auto")
    assert actual == expected
    assert switches[:3] == [8, 16, 8]
    assert allocs == [8, 16]
    assert all(buf == ("buf", rows) and cleanups == 0 for rows, buf, cleanups in seen_buffers)
