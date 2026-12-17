"""Prompt lookup, cost control and integration with greedy Qwen4 generation."""

import random

import pytest
import torch

from qwen4_cuda_spec_parity_test import K, LINE, PROMPT, _generate, _measured, _model

from comfy.text_encoders import qwen4
from comfy.text_encoders.qwen4_suffix_draft import Qwen4SuffixDrafter


@pytest.mark.parametrize("n", range(2, 9))
def test_match_boundaries(n):
    prefix = list(range(n))
    draft = Qwen4SuffixDrafter(min_match_len=n, max_match_len=n, k=2)
    assert draft.lookup() == (0, [])
    draft.extend(prefix + [51, 52, 53] + prefix[:-1])
    assert draft.lookup() == (0, [])
    draft.extend([prefix[-1]])
    assert draft.lookup() == (n, [51, 52])


@pytest.mark.parametrize("kwargs", [
    dict(min_match_len=1), dict(max_match_len=9), dict(min_match_len=6, max_match_len=5),
    dict(k=0), dict(capacity=8),
])
def test_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        Qwen4SuffixDrafter(**kwargs)


def test_longest_then_most_recent():
    draft = Qwen4SuffixDrafter([1, 2, 3, 4, 5, 1, 2, 3, 6, 7, 2, 3, 8, 9, 1, 2, 3],
                               min_match_len=2, k=2)
    assert draft.lookup() == (3, [6, 7])
    draft.extend([2, 3])
    assert draft.lookup() == (2, [2, 3])


def test_bounded_index_matches_exhaustive_search():
    rng = random.Random(321)
    history = [rng.randrange(3) for _ in range(200)]
    draft = Qwen4SuffixDrafter(history, min_match_len=2, k=5, capacity=19)
    for _ in range(1500):
        tail = history[-draft.capacity:]
        expected = (0, [])
        for n in range(8, 1, -1):
            for end in range(len(tail) - 1, n - 1, -1):
                if tail[end - n:end] == tail[-n:]:
                    expected = n, (tail[end:] * draft.k)[:draft.k]
                    break
            if expected[0]:
                break
        assert draft.lookup() == expected
        assert len(draft._latest) <= 7 * draft.capacity
        history.append(rng.randrange(3))
        draft.extend(history[-1:])


def test_cost_gate_and_miss_backoff():
    draft = Qwen4SuffixDrafter(PROMPT)
    assert not draft.propose()
    draft.record("decode", 1, 1)
    assert not draft.propose()
    draft.record("suffix", 3, 3)
    assert not draft.propose()
    draft.record("suffix", 4, 2)
    assert draft.rates["suffix"] == 1.25
    assert draft.propose() == LINE[:K]
    draft.record("mtp", 3, 2)
    assert not draft.propose("mtp")
    draft.observe("suffix", LINE[:1], 1, accepted=0)
    assert draft.rates["suffix"] > draft.rates["decode"]
    assert draft.lookup()[0] and not draft.propose()
    draft.observe("decode", LINE[1:] + LINE, 9)
    assert draft.propose() == LINE[:K]
    draft.observe("suffix", LINE[:4], 40, accepted=3)
    assert not draft.propose()
    assert draft.hit_rate > 0.9


def test_prose_has_no_proposals():
    words = "Fog settled along the river while distant birds called from a stand of birch trees"
    draft = _measured()
    for token in words.split():
        draft.observe("decode", [words.index(token)], 3)
        assert not draft.propose()
    assert draft.hit_rate == 0


@pytest.mark.parametrize("mtp", [False, K])
@pytest.mark.parametrize("fast", [False, True])
def test_cold_start_measures_before_drafting(monkeypatch, mtp, fast):
    model = _model(mtp=bool(mtp))
    expected = _generate(model, length=40)
    draft = Qwen4SuffixDrafter()
    clock = iter(range(1000))
    # One decode takes 1 ms. A slow verifier takes 10 ms.
    elapsed = [0.0]
    verify = model.model._run_eager_verify_step

    def timed_verify(*args, **kwargs):
        if not fast and args[0] == [args[0][0]] * (K + 1):
            elapsed[0] += 0.010
        return verify(*args, **kwargs)

    monkeypatch.setattr(qwen4, "perf_counter", lambda: next(clock) * 0.001 + elapsed[0])
    monkeypatch.setattr(model.model, "_run_eager_verify_step", timed_verify)
    got = _generate(model, length=40, mtp=mtp, suffix=draft)
    counters = model.model.execution_counters
    assert got == expected == LINE * 8
    assert draft.hit_rate > 0.95
    assert ("mtp" if mtp else "decode") in draft.rates
    if fast:
        assert counters.suffix_steps >= 6
        assert counters.suffix_accepted_tokens == counters.suffix_draft_tokens
    else:
        assert counters.suffix_steps == 0


def test_long_suffix_uses_multiple_causal_windows():
    model = _model(mtp=False)
    draft = Qwen4SuffixDrafter(k=12)
    draft.record("decode", 1, 3.0)
    draft.record("suffix", 8, 4.0)
    ref = _generate(model, length=17)
    assert _generate(model, length=17, suffix=draft) == ref
    counters = model.model.execution_counters
    assert counters.suffix_steps == 2 and counters.suffix_accepted_tokens == 14


def test_mtp_resumes_after_suffix_miss():
    model = _model()
    prompt = LINE[-3:] + LINE[:1] + [201] + LINE
    ref = _generate(model, prompt, 10)
    got = _generate(model, prompt, 10, mtp=K, suffix=_measured("mtp", max_match_len=4))
    counters = model.model.execution_counters
    assert got == ref
    assert counters.suffix_steps == 1 and counters.suffix_accepted_tokens == 0
    assert counters.mtp_steps > 0


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 6, 13])
def test_code_edit_lengths_and_penalties(length):
    model = _model(mtp=False)
    kwargs = dict(initial_tokens=PROMPT, presence_penalty=0.1, repetition_penalty=1.2)
    ref = _generate(model, length=length, **kwargs)
    assert _generate(model, length=length, suffix=_measured(), **kwargs) == ref
    assert model.model.execution_counters.suffix_steps == (length - 1) // (K + 1)


def test_novel_generation_and_sampling_bypass():
    model = _model(cycle=False)
    prompt = list(b"The wind moved over the lake and carried a faint echo.")
    draft = Qwen4SuffixDrafter()
    ref = _generate(model, prompt)
    assert _generate(model, prompt, suffix=draft) == ref
    assert set(draft.rates) == {"decode"}
    assert model.model.execution_counters.suffix_steps == 0
    ids = torch.tensor([PROMPT])
    with torch.inference_mode():
        emb = model.model.embed_tokens(ids)
        options = dict(initial_input_ids=ids, do_sample=True, seed=41, max_length=12, mtp=False,
                       execution_dtype=model.dtype)
        measured = _measured()
        assert model.generate(emb, suffix=measured, **options) == model.generate(emb, **options)
        assert measured._end == 0
