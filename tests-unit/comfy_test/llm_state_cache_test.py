import gc
import hashlib
import os
from types import SimpleNamespace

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
    monkeypatch.setattr(cache, "_cache_dir", lambda: str(tmp_path / "spill"))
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
    g = torch.Generator().manual_seed(int(hashlib.sha1(repr(token).encode()).hexdigest()[:8], 16))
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
        with cache.call_mode("on" if cached else "off"):
            out = model.generate(embeds, do_sample=False, max_length=max_length, mtp=True, position_ids=positions,
                                 model_state=state, prefix_cache=list(ids) if cached else None)
    finally:
        del model.logits
    comfy.model_management.cleanup_ephemeral_models()
    model.last_hidden = first[0]  # the prompt's last position, after prefill
    return out, dict(cache.stats), cache._entries[-1].state if cached and cache._entries else None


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


def test_back_to_back_turns_resume_the_resident_entry(monkeypatch):
    model = _tiny_model(monkeypatch)
    # the conversation and its expected outputs, from fresh generates
    prompts, expected = [_message(1) + _message(2)], []
    for turn in range(3):
        out, _, _ = _generate(model, prompts[-1], cached=False)
        expected.append((out, model.last_hidden))
        prompts.append(prompts[-1] + out + END + _message(3 + turn))  # the reply as generated, then the next message
    # then the agent's calls, with nothing in between: each resumes the entry still loaded in the managed KV model
    reads = []
    read = comfy.model_state._read_tensors
    monkeypatch.setattr(comfy.model_state, "_read_tensors", lambda patcher: reads.append(1) or read(patcher))
    prefixes = []
    for turn in range(3):
        out, stats, state = _generate(model, prompts[turn], cached=True)
        assert out == expected[turn][0]
        torch.testing.assert_close(model.last_hidden, expected[turn][1], rtol=1e-4, atol=1e-4)
        assert turn == 0 or not reads  # resident: never copied out to the CPU
        reads.clear()
        prefixes.append(stats["prefix_len"])
    # each turn resumes inside the previous reply: from the checkpoint after the generated tokens the DeltaNet state
    # has committed, not from the end of the previous prompt
    assert prefixes[0] == 0 and all(len(prompts[t - 1]) < prefixes[t] < len(prompts[t]) for t in (1, 2))


def test_repeated_prompt_keeps_a_segment_to_prefill(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    _check(model, ids)
    _, stats = _check(model, ids)  # a re-queue of the same prompt
    assert 0 < stats["prefix_len"] <= len(ids) - cache.MIN_SUFFIX
    assert len(cache._entries) == 1  # the new entry replaces the old one
    # without a system message there is no checkpoint to resume from: a fresh entry, still only one kept
    short = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    _check(model, short)
    _check(model, short)
    assert len(cache._entries) == 2


def test_direct_callers_never_use_the_cache(monkeypatch):
    assert cache.MODE == "on" and not cache.enabled()  # outside a TextGenerate call
    with cache.call_mode(None):
        assert cache.enabled()
    with cache.call_mode("gpu"):  # older clients' names
        assert cache.enabled()
    with cache.call_mode("stats"):
        assert not cache.enabled()


def test_env_mode_accepts_the_older_names(monkeypatch):
    import importlib
    for value, mode in (("vram", "on"), ("gpu", "on"), ("stats", "off"), ("on", "on")):
        monkeypatch.setenv("COMFY_LLM_PREFIX_CACHE", value)
        assert importlib.reload(cache).MODE == mode
    monkeypatch.delenv("COMFY_LLM_PREFIX_CACHE")
    assert importlib.reload(cache).MODE == "off"


def test_stats_are_cleared_for_a_call_that_skips_the_cache(monkeypatch):
    model = _tiny_model(monkeypatch)
    _generate(model, _message(1) + _message(2), cached=True)
    assert cache.stats
    _generate(model, _message(1) + _message(2), cached=False)
    assert cache.stats == {}


def test_the_mtp_cache_starts_empty_on_a_resumed_entry(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    _check(model, ids)
    take = cache._take
    seen = []

    def recording(*args):
        entry, kvm, n = take(*args)
        seen.append((n, kvm.caches[0].index, kvm.extra_caches[0].index))  # before the prefill moves them on
        return entry, kvm, n
    monkeypatch.setattr(cache, "_take", recording)
    _generate(model, ids + _message(3), cached=True)
    n, index, mtp_index = seen[0]
    assert n > 0 and index == n and mtp_index == 0


def test_entries_match_only_the_same_patches_device_and_dtype(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    _check(model, ids)
    entry = cache._entries[0]
    patches, device, dtype = entry.key
    assert entry.key == (model.owner.patches_uuid, "cpu", torch.float32)  # what this call ran with
    longer = ids + _message(3)
    assert cache._best(model, entry.key, longer)[0] is entry
    for other in ((patches, "cuda:0", dtype), (patches, device, torch.bfloat16), (object(), device, dtype)):
        assert cache._best(model, other, longer) == (None, 0)


def test_interrupted_generate_keeps_its_prompt(monkeypatch):
    import comfy.text_encoders.qwen35 as qwen35
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    _check(model, ids)
    report = qwen35.report_generated_tokens
    monkeypatch.setattr(qwen35, "report_generated_tokens", lambda generated: report(generated) if len(generated) < 3 else 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _generate(model, ids + _message(3), cached=True)
    assert not cache.enabled()  # the failed TextGenerate call doesn't leave the cache on for direct callers
    monkeypatch.setattr(qwen35, "report_generated_tokens", report)
    # the conversation is kept up to the end of the interrupted prompt; decode only wrote past it
    assert not cache._current and len(cache._entries) == 1 and cache._entries[0].ids == ids + _message(3)
    _, stats = _check(model, ids + _message(3) + _message(4))
    assert stats["prefix_len"] == len(ids + _message(3))


def test_a_failed_finish_keeps_the_prompt(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    snapshot = cache._snapshot
    calls = []

    def failing(*args):
        calls.append(1)
        if len(calls) == 3:  # the prompt's two segments, then the one after the generated tokens
            raise RuntimeError("out of memory")
        return snapshot(*args)
    monkeypatch.setattr(cache, "_snapshot", failing)
    with pytest.raises(RuntimeError):
        _generate(model, ids, cached=True)
    monkeypatch.setattr(cache, "_snapshot", snapshot)
    assert not cache._current and len(cache._entries) == 1 and cache._entries[0].ids == ids


def test_history_edit_with_other_message_lengths_drops_stale_checkpoints(monkeypatch):
    model = _tiny_model(monkeypatch)
    messages = [_message(k) for k in range(5)]
    _check(model, sum(messages, []))
    edited = sum(messages[:3], []) + _message(40, 18) + messages[4]  # boundaries move: the old one at 56 is stale
    _check(model, edited)
    _, stats = _check(model, edited[:60] + _message(50))
    assert stats["prefix_len"] == len(sum(messages[:3], []))


def test_ties_resume_the_most_recent_conversation(monkeypatch):
    model = _tiny_model(monkeypatch)
    system = _message(0, 20)
    _check(model, system + _message(1))
    _check(model, system + _message(2))
    older, newer = cache._entries
    assert cache._best(model, newer.key, system + _message(3))[0] is newer


def test_failed_prefill_keeps_the_segments_it_finished(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = sum((_message(k) for k in range(4)), [])
    forward = model.model.forward
    segments = []

    def failing(*args, **kwargs):
        segments.append(kwargs["embeds"].shape[1])
        if len(segments) == 3:
            raise RuntimeError("out of memory")
        return forward(*args, **kwargs)
    monkeypatch.setattr(model.model, "forward", failing)
    with pytest.raises(RuntimeError):
        _generate(model, ids, cached=True)
    monkeypatch.setattr(model.model, "forward", forward)
    assert len(cache._entries) == 1 and len(cache._entries[0].ids) == segments[0] + segments[1]
    _, stats = _check(model, ids)
    assert stats["prefix_len"] == segments[0] + segments[1]


def test_other_weight_patches_do_not_match(monkeypatch):
    import uuid
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    _check(model, ids)
    model.owner.patches_uuid = uuid.uuid4()  # a LoRA added to the text encoder
    _, stats = _check(model, ids + _message(3))
    assert stats["prefix_len"] == 0


def test_entries_of_a_freed_text_encoder_are_forgotten(monkeypatch):
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "MAX_ENTRIES", 1)
    _check(model, _message(1) + _message(2))
    _check(model, _message(3) + _message(4))
    spilled = next(e.file for e in cache._entries if e.state is None)
    del model
    gc.collect()
    assert cache._entries == [] and not os.path.exists(spilled)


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


def test_checkpoints_are_pruned_across_turns(monkeypatch):
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "CKPT_RECENT", 2)
    ids = sum((_message(k) for k in range(3)), [])
    counts = []
    for turn in range(5):
        out, _ = _check(model, ids)
        entry = cache._entries[-1]
        counts.append(len(entry.checkpoints))
        assert min(entry.checkpoints) == len(_message(0))  # the system message's checkpoint survives
        ids = ids + out + END + _message(10 + turn) + _message(20 + turn)
    # the prune bound (CKPT_RECENT + 3) plus the one finish adds, reached once the history is long enough
    assert max(counts) == cache.CKPT_RECENT + 4 and all(c <= cache.CKPT_RECENT + 4 for c in counts)


def test_byte_budget_spills(monkeypatch):
    model = _tiny_model(monkeypatch)
    _check(model, _message(1) + _message(2))
    _check(model, _message(30) + _message(31))
    copy = cache._entries[0].nbytes()  # the first conversation is now a CPU copy (plus its checkpoints)
    monkeypatch.setattr(cache, "BUDGET", 2 * copy + copy // 2)  # two copies and a resident entry's checkpoints
    _check(model, _message(40) + _message(41))
    assert [e.state is None for e in cache._entries] == [False, False, False]
    monkeypatch.setattr(cache, "BUDGET", copy + copy // 2)
    _check(model, _message(50) + _message(51))
    assert [e.state is None for e in cache._entries] == [True, True, False, False]  # one copy fits now


def test_a_failed_spill_drops_the_entry_and_keeps_the_output(monkeypatch, tmp_path):
    import safetensors.torch
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "MAX_ENTRIES", 1)
    _check(model, _message(1) + _message(2))

    def full_disk(tensors, path, metadata=None):
        open(path, "wb").write(b"partial")
        raise OSError("No space left on device")
    monkeypatch.setattr(safetensors.torch, "save_file", full_disk)
    _check(model, _message(3) + _message(4))  # the spill of the first conversation fails; this output still returns
    assert len(cache._entries) == 1 and not os.listdir(tmp_path / "spill")


def test_a_failed_checkpoint_restore_keeps_the_entry(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    _check(model, ids)
    restore = cache._restore_linear
    monkeypatch.setattr(cache, "_restore_linear", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _generate(model, ids + _message(3), cached=True)
    monkeypatch.setattr(cache, "_restore_linear", restore)
    assert not cache._current and len(cache._entries) == 1
    _, stats = _check(model, ids + _message(3))
    assert stats["prefix_len"] == len(ids)


def test_a_missing_spill_file_is_a_miss(monkeypatch):
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "MAX_ENTRIES", 1)
    a = _message(1) + _message(2)
    _check(model, a)
    _check(model, _message(3) + _message(4))
    os.remove(next(e.file for e in cache._entries if e.state is None))  # e.g. another ComfyUI cleared the temp dir
    _, stats = _check(model, a + _message(5))
    assert stats["prefix_len"] == 0 and len(cache._entries) == 2


def test_failed_calls_are_bounded_too(monkeypatch):
    import comfy.text_encoders.qwen35 as qwen35
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "MAX_ENTRIES", 1)
    monkeypatch.setattr(qwen35, "report_generated_tokens", lambda generated: 1 / 0 if len(generated) > 2 else None)
    for k in range(3):
        with pytest.raises(ZeroDivisionError):
            _generate(model, _message(k) + _message(10 + k), cached=True)
    assert sum(e.state is not None for e in cache._entries) == 1


def test_another_text_encoders_entries_are_spilled_with_it(monkeypatch):
    first, second = _tiny_model(monkeypatch), _tiny_model(monkeypatch)
    second.owner.patches_uuid = first.owner.patches_uuid  # only the model tells them apart (as multi-GPU clones)
    monkeypatch.setattr(cache, "MAX_ENTRIES", 1)
    a = _message(1) + _message(2)
    _check(first, a)
    _, stats = _check(second, a + _message(3))
    assert stats["prefix_len"] == 0
    assert [(e.model() is first, e.state is None) for e in cache._entries] == [(True, True), (False, False)]
    _, stats = _check(first, a + _message(4))  # reloaded with its own encoder
    assert stats["restore"] == "from-disk" and stats["prefix_len"] == len(a)
    for e in list(cache._entries):
        cache._drop(e)
    # only the oldest goes: the other encoder's entry counts towards the limit like any other
    monkeypatch.setattr(cache, "MAX_ENTRIES", 2)
    _check(first, _message(4) + _message(5))
    _check(second, _message(6) + _message(7))
    _check(second, _message(8) + _message(9))
    assert [(e.model() is second, e.state is None) for e in cache._entries] == [(False, True), (True, False), (True, False)]


def test_copied_out_entries_release_a_replaced_kv_model(monkeypatch):
    model = _tiny_model(monkeypatch)
    monkeypatch.setattr(cache, "HEADROOM", 0)
    a = _message(1) + _message(2)
    _check(model, a)
    _check(model, sum((_message(k, 20) for k in range(3, 200)), []))  # another capacity: a new KV model
    first = cache._entries[0]
    assert first.state.tensors is not None and first.state.patcher is None  # a CPU copy, holding no KV model
    _, stats = _check(model, a + _message(5))
    assert stats["prefix_len"] == len(a)


def test_a_malformed_size_setting_falls_back(monkeypatch):
    import importlib
    monkeypatch.setenv("COMFY_LLM_STATE_CACHE_GB", "16GB")
    monkeypatch.setenv("COMFY_LLM_STATE_CACHE_ENTRIES", "four")
    reloaded = importlib.reload(cache)
    assert reloaded.BUDGET == 16 * 2**30 and reloaded.MAX_ENTRIES == 4
    monkeypatch.delenv("COMFY_LLM_STATE_CACHE_GB")
    monkeypatch.delenv("COMFY_LLM_STATE_CACHE_ENTRIES")
    importlib.reload(cache)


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
    cache._entries[-1].state.metadata["stale"] = True  # from an earlier call: this call's generation replaces it
    _, _, entry_state = _generate(model, ids, cached=True)
    assert set(entry_state.metadata) == set(explicit.metadata)
    assert {k: entry_state.metadata[k] for k in ("length", "pending", "position", "penalty_tokens")} == \
        {k: explicit.metadata[k] for k in ("length", "pending", "position", "penalty_tokens")}
    entry_copy = entry_state.copy()
    _generate(model, ids + _message(9), cached=True)  # the live entry moves on; the copy must not
    continued = []
    for state in (explicit, entry_copy):
        # as Qwen35ClipModel resumes: the pending token first, positions from the saved one
        new = state.metadata["pending"] + _message(3)
        embeds, _ = _prompt(model, new)
        positions = torch.arange(state.metadata["position"], state.metadata["position"] + len(new)).unsqueeze(0)
        with cache.call_mode("off"):
            continued.append(model.generate(embeds, do_sample=False, max_length=12, mtp=True, position_ids=positions, model_state=state))
    assert continued[0] == continued[1]


def test_message_boundary_ids_are_the_tokenizers():
    import json
    from comfy.text_encoders.llama import SPEC_ROWS
    path = os.path.join(os.path.dirname(comfy.ops.__file__), "text_encoders", "qwen35_tokenizer", "vocab.json")
    vocab = json.load(open(path, encoding="utf-8"))
    assert vocab.get("Ċ") == cache.MSG_END[1]  # "\n" in byte-level BPE
    special = json.load(open(os.path.join(os.path.dirname(path), "tokenizer_config.json"), encoding="utf-8"))["added_tokens_decoder"]
    assert special[str(cache.MSG_END[0])]["content"] == "<|im_end|>"
    assert cache.MIN_SUFFIX > SPEC_ROWS  # a shorter segment after a prefix would take the decode/verify kernels


def test_a_segment_of_exactly_the_minimum_takes_the_batched_path(monkeypatch):
    model = _tiny_model(monkeypatch)
    ids = _message(1) + _message(2)
    _check(model, ids)
    tail = _message(3, cache.MIN_SUFFIX - len(END))
    _, stats = _check(model, ids + tail)
    assert stats["prefix_len"] == len(ids) and len(tail) == cache.MIN_SUFFIX


def test_cache_kv_models_are_built_in_bf16_mode(monkeypatch):
    model = _tiny_model(monkeypatch)
    init = model.init_kv_cache
    modes = []
    monkeypatch.setattr(model, "init_kv_cache", lambda *a, **kw: modes.append(cache.building()) or init(*a, **kw))
    monkeypatch.setattr(cache, "MAX_ENTRIES", 1)
    _generate(model, _message(1) + _message(2), cached=True)
    _generate(model, _message(3) + _message(4), cached=True)  # spills the first
    _generate(model, _message(1) + _message(2) + _message(5), cached=True)  # reloads it
    assert modes and all(modes)
    modes.clear()
    _generate(model, _message(1), cached=False)
    assert modes == [False]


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
    assert cache.prompt_ids(tokens, [{"type": "image", "index": 3, "size": 4}], 7) is None  # span elsewhere
    assert cache.prompt_ids(tokens, info + [{"type": "image", "index": 7, "size": 1}], 7) is None  # a span left over


def test_checkpoints_sit_on_message_boundaries_with_room_for_a_segment():
    ids = [5] * 20 + END + [6] * 3 + END + [7] * 20 + END + [8] * 9
    ends = cache._boundaries(ids)
    assert ends == [22, 27, 49] and cache._shared_start(ids) == 22
    # 27 is 5 tokens after 22: too short a segment; 49 leaves exactly MIN_SUFFIX
    assert cache._checkpoint_positions(ids, 0) == [22, 49]
    assert cache._checkpoint_positions(ids, 22) == [49]


def test_text_encoder_uses_the_cache_only_without_a_state_to_continue():
    from comfy.text_encoders.qwen35 import Qwen35ClipModel
    image = torch.rand(1, 8, 8, 3)
    calls = []

    def generate_with(metadata, tokens, mode, mtp=True, batch=1):
        info = [{"type": "image", "index": 2, "size": 4, "extra": torch.tensor([[1, 4, 4]])}] if len(tokens) == 4 else []
        size = len(tokens) + (3 if info else 0)
        clip = SimpleNamespace(model_state=comfy.model_state.ModelState(metadata=metadata), execution_device="cpu",
                               process_tokens=lambda toks, device: (torch.zeros(1, size, 64), None, None, info),
                               transformer=SimpleNamespace(generate=lambda *a, **kw: calls.append(kw["prefix_cache"])))
        with cache.call_mode(mode):
            Qwen35ClipModel.generate(clip, [[(t, 1.0) for t in tokens]] * batch, False, 8, 1.0, 50, 1.0, 0.0, 1.0, 0, mtp=mtp)
        return calls[-1]

    assert generate_with({}, [1, 2, 3], "on") == [1, 2, 3]
    assert generate_with({}, [1, 2, 3], "off") is None
    assert generate_with({"pending": [5], "position": 3}, [1, 2, 3], "on") is None  # an explicit state to continue
    assert generate_with({}, [1, 2, 3], "on", mtp=False) is None  # the cache runs in the MTP generate only
    assert generate_with({}, [1, 2, 3], "on", batch=2) is None  # one sequence per call
    ids = generate_with({}, [1, 2, {"type": "image", "data": image}, 3], "on")
    assert ids[:2] == [1, 2] and len(ids) == 7 and ids[2][0].startswith("img:")


def test_cache_keeps_attention_in_bf16(monkeypatch):
    import comfy.text_encoders.qwen35 as qwen35
    from comfy.text_encoders.llama import FixedKVCache
    attn = qwen35.GatedAttention(qwen35.Qwen35Config(hidden_size=32, num_attention_heads=2, num_key_value_heads=1, head_dim=256),
                                 dtype=torch.bfloat16, ops=comfy.ops.manual_cast)
    monkeypatch.setattr(qwen35, "int8_decode_is_available", lambda device: True)
    monkeypatch.setattr(cli_args, "use_ck_attention", True)
    with cache.call_mode("on"):
        # an explicit state keeps its usual layout with the cache on; only the cache's own KV models are bf16
        assert attn.kv_cache_type(torch.device("cpu"), torch.bfloat16) is qwen35.Int8FixedKVCache
        with cache._bf16():
            assert attn.kv_cache_type(torch.device("cpu"), torch.bfloat16) is FixedKVCache
