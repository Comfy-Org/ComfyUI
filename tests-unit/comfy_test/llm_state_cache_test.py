import os

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_state  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.text_encoders import llm_state_cache as cache  # noqa: E402
from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids  # noqa: E402

END = list(cache.MSG_END)
IMAGE = "img:" + "ab" * 16


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_entries", [])
    monkeypatch.setattr(cache, "_current", {})
    monkeypatch.setattr(cache, "stats", {})
    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path / "spill"))
    monkeypatch.setattr(cache, "MODE", "on")
    monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])


def _tiny_model(monkeypatch):
    import comfy.text_encoders.qwen35 as qwen35
    monkeypatch.setitem(qwen35.QWEN35_MODELS, "tiny", dict(vision=dict(hidden_size=32, num_heads=2, intermediate_size=64, depth=1)))

    class Tiny(qwen35.Qwen35):
        model_type = "tiny"
    config = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4, layer_types=qwen35._qwen35_layer_types(4),
                  num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=2,
                  linear_key_head_dim=16, linear_value_head_dim=16, mtp=True, lm_head=True, stop_tokens=[])
    torch.manual_seed(0)
    model = Tiny(config, torch.float32, "cpu", comfy.ops.manual_cast)
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        p.data = torch.randn_like(p) * (0.05 if "norm" in name else 0.3)
    model.model.lm_head.weight.data[:8] *= 4
    model.owner = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    return model


def _vector(model, token):
    # in-vocab tokens use the model's own embedding, as decode does for the tokens it feeds back
    if isinstance(token, int) and token < model.model.embed_tokens.weight.shape[0]:
        return model.model.embed_tokens.weight[token]
    g = torch.Generator().manual_seed(hash(("tok", token)) % 2**31)
    return torch.randn(64, generator=g)


def _prompt(model, ids):
    """Embeds and MRoPE positions for cache ids: an image span is (digest, k) ids, laid out as an 8x8 grid."""
    embeds = torch.stack([_vector(model, t) for t in ids]).unsqueeze(0)
    info, i = [], 0
    while i < len(ids):
        if isinstance(ids[i], tuple):
            j = i
            while j < len(ids) and isinstance(ids[j], tuple) and ids[j][0] == ids[i][0]:
                j += 1
            info.append({"type": "image", "index": i, "size": j - i, "extra": torch.tensor([[1, 8, 8]])})
            i = j
        else:
            i += 1
    positions = qwen2vl_mrope_position_ids(info, len(ids), "cpu")
    return embeds, positions


def _generate(model, ids, cached, state=None, max_length=12):
    embeds, positions = _prompt(model, ids)
    if state is None:
        state = comfy.model_state.ModelState()
        comfy.model_management.register_ephemeral_model(state)
    state.owner = model.owner
    logits = model.logits
    first = []
    model.logits = lambda x: first.append(x[:, -1].clone()) or logits(x)
    try:
        with cache.call_mode("on" if cached else "off") as call:
            out = model.generate(embeds, do_sample=False, max_length=max_length, mtp=True, position_ids=positions,
                                 model_state=state, prefix_cache=list(ids) if cached else None)
    finally:
        del model.logits
    comfy.model_management.cleanup_ephemeral_models()
    model.last_hidden = first[0]  # the prompt's last position, after prefill
    return out, dict(cache.stats), call.get("state")


def _message(seed, n=12):
    return [10 + (seed * 7 + k) % 80 for k in range(n)] + END


def _check(model, ids):
    """Greedy output with the cache equals a fresh generate; returns the cache's stats line."""
    plain, _, _ = _generate(model, ids, cached=False)
    expected = model.last_hidden
    out, stats, _ = _generate(model, ids, cached=True)
    assert out == plain
    # the prefill's last hidden state too: greedy ids of a tiny random model can hide a wrong DeltaNet state
    torch.testing.assert_close(model.last_hidden, expected, rtol=1e-4, atol=1e-4)
    return out, stats


def test_multi_turn_chat_reuses_each_turn(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    prefixes = []
    lengths = []
    for turn in range(3):
        out, stats = _check(model, ids)
        prefixes.append(stats["prefix_len"])
        lengths.append(len(ids))
        ids = ids + out + END + _message(3 + turn)  # the reply as generated, then the next message
    # each turn resumes inside the previous reply: from the checkpoint after the generated tokens the DeltaNet state
    # has committed, not from the end of the previous prompt
    assert prefixes[0] == 0 and all(lengths[t - 1] < prefixes[t] < lengths[t] for t in (1, 2))


def test_history_edit_cuts_back_to_a_checkpoint(monkeypatch):
    model = _tiny_model(monkeypatch)
    messages = [_message(k) for k in range(5)]
    _check(model, sum(messages, []))
    edited = messages[:3] + [_message(40)] + messages[4:]
    _, stats = _check(model, sum(edited, []))
    assert stats["prefix_len"] == len(sum(messages[:3], []))
    # the cut-back entry still serves the edited conversation's next turn
    _, stats = _check(model, sum(edited, []) + _message(41))
    assert stats["prefix_len"] > len(sum(messages[:3], []))
    assert len(cache._entries) == 1


def test_image_turn_matches_by_image_hash(monkeypatch):
    model = _tiny_model(monkeypatch)
    image = [(IMAGE, k) for k in range(16)]
    first = _message(1) + _message(2)[:4] + image + _message(3)
    _check(model, first)
    _, stats = _check(model, first + _message(4))
    assert stats["prefix_len"] == len(first)
    other = _message(1) + _message(2)[:4] + [("img:" + "cd" * 16, k) for k in range(16)] + _message(3)
    _, stats = _check(model, other)
    assert stats["prefix_len"] == len(_message(1))  # a different image matches only up to the system message


def test_interleaved_conversations_fork_the_shared_start(monkeypatch):
    model = _tiny_model(monkeypatch)
    system = _message(0, 20)
    a, b = system + _message(1), system + _message(2)
    _check(model, a)
    _, stats = _check(model, b)
    assert stats.get("fork") and stats["prefix_len"] == len(system)
    _, stats = _check(model, a + _message(3))
    assert not stats.get("fork") and stats["prefix_len"] == len(a)
    _, stats = _check(model, b + _message(4))
    assert stats["prefix_len"] == len(b)
    assert len(cache._entries) == 2


def test_eviction_spills_to_disk_and_reloads(monkeypatch, tmp_path):
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "MAX_ENTRIES", 1)
    a, b = _message(1) + _message(2), _message(3) + _message(4)
    _check(model, a)
    _check(model, b)
    spilled = [e for e in cache._entries if e.state is None]
    path = spilled[0].file
    assert len(spilled) == 1 and os.path.exists(path)
    _, stats = _check(model, a + _message(5))
    assert stats["restore"] == "from-disk" and stats["prefix_len"] == len(a)
    assert not os.path.exists(path)
    # spilled files are bounded too
    for k in range(3):
        _check(model, _message(10 + k) + _message(20 + k))
    assert len(os.listdir(tmp_path / "spill")) == len([e for e in cache._entries if e.state is None]) == 1


def test_capacity_grows_for_a_longer_conversation(monkeypatch):
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "HEADROOM", 0)
    monkeypatch.setattr(cache, "ROUND", 64)
    ids = _message(1) + _message(2)
    _check(model, ids)
    capacity = cache._entries[0].capacity
    longer = ids + sum((_message(k, 20) for k in range(3, 200)), [])  # past the first 4096-token capacity
    _, stats = _check(model, longer)
    assert stats.get("grow") and cache._entries[0].capacity > capacity and stats["prefix_len"] == len(ids)


def test_entry_is_a_valid_state_to_continue(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    first, _, _ = _generate(model, ids, cached=True)
    ids = ids + first + END + _message(3)  # a second turn on the same entry: its metadata is this call's alone
    explicit = comfy.model_state.ModelState()
    explicit.owner = model.owner
    _generate(model, ids, cached=False, state=explicit)
    _, _, entry_state = _generate(model, ids, cached=True)
    assert set(entry_state.metadata) == set(explicit.metadata)
    assert {k: entry_state.metadata[k] for k in ("length", "pending", "position", "penalty_tokens")} == \
        {k: explicit.metadata[k] for k in ("length", "pending", "position", "penalty_tokens")}
    continued = [_generate(model, _message(3), cached=False, state=s.copy())[0] for s in (explicit, entry_state)]
    assert continued[0] == continued[1]


def test_prompt_ids_hash_image_spans():
    image = torch.rand(1, 8, 8, 3)
    tokens = [1, 2, {"type": "image", "data": image}, 3]
    info = [{"type": "image", "index": 2, "size": 4}]
    ids = cache.prompt_ids(tokens, info, 7)
    assert ids[:2] == [1, 2] and ids[-1] == 3 and [k for _, k in ids[2:6]] == [0, 1, 2, 3]
    assert cache.prompt_ids([1, 2, {"type": "image", "data": image.clone()}, 3], info, 7) == ids
    assert cache.prompt_ids([1, 2, {"type": "image", "data": image + 1}, 3], info, 7) != ids
    assert cache.prompt_ids(tokens, info, 8) is None  # spans don't line up
    assert cache.prompt_ids([1, {"type": "video", "data": image}], [], 2) is None


def test_checkpoints_sit_on_message_boundaries_with_room_for_a_segment():
    ids = [5] * 20 + END + [6] * 3 + END + [7] * 20 + END + [8] * 9
    ends = cache._boundaries(ids)
    assert ends == [22, 27, 49] and cache._shared_start(ids) == 22
    # 27 is 5 tokens after 22: too short a segment; 49 leaves exactly MIN_SUFFIX
    assert cache._checkpoint_positions(ids, 0) == [22, 49]
    assert cache._checkpoint_positions(ids, 22) == [49]


def test_legacy_mode_names_map_onto_on_and_off():
    from comfy_extras.nodes_textgen import LEGACY_CACHE_MODES, TextGenerateV2
    combo = next(i for i in TextGenerateV2.define_schema().inputs if i.id == "prefix_cache")
    assert set(LEGACY_CACHE_MODES) <= set(combo.options) and {"env", "on", "off"} <= set(combo.options)
    assert set(LEGACY_CACHE_MODES.values()) == {"on", "off"}
    with cache.call_mode("off"):
        assert not cache.enabled()
    with cache.call_mode(None):
        assert cache.enabled()  # env: MODE is on in these tests
