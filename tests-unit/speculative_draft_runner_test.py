# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and live-CUDA tests for comfy.speculative_draft_runner."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management
from comfy.speculative_draft_runner import (
    DraftProposal,
    ExternalDraftModelAdapter,
    HARDWARE_PROFILES,
    HybridStateCheckpointer,
    MtpHeadDraftAdapter,
    RingNgramDraftAdapter,
    SpeculativeDraftRunner,
    SpeculativeVerifyEngine,
    get_hardware_profile,
    run_piece_differentiation_benchmark,
)
from comfy.vmm_slab_patcher import ShadowArcExpertSlabCache


class _FakeLinearKV:
    """Mimics ComfyUI Qwen35 LinearKV checkpoint/commit/rollback API."""

    def __init__(self) -> None:
        self.state = [0]
        self.rollbacks = 0
        self.commits = 0

    def checkpoint_state(self):
        return list(self.state)

    def restore_state(self, saved):
        self.state = list(saved)

    def commit_path(self, path):
        self.commits += 1
        self.state.extend(path)

    def rollback(self, count: int):
        self.rollbacks += 1
        del self.state[-count:]


class _FakeAttnKV:
    def __init__(self) -> None:
        self.index = 0


def _make_deterministic_target(vocab: int = 64, hidden: int = 16):
    """Stateful-position deterministic target whose greedy next token is (token + pos + 3) % vocab."""
    def target_fwd(input_ids: torch.Tensor, pos: int):
        bsz, seq = input_ids.shape
        device = input_ids.device
        logits = torch.full((bsz, seq, vocab), -10.0, device=device, dtype=torch.bfloat16)
        for b in range(bsz):
            for s in range(seq):
                nxt = (int(input_ids[b, s].item()) + pos + s + 3) % vocab
                logits[b, s, nxt] = 10.0
        hid = torch.zeros((bsz, seq, hidden), device=device, dtype=torch.bfloat16)
        return logits, hid

    return target_fwd


def test_hardware_profiles_rtx5080_and_rtx5060() -> None:
    p5080 = get_hardware_profile("rtx5080_16g_w4a8")
    p5060 = get_hardware_profile("rtx5060_8g_w4a8")
    assert p5080.moe_quant_format == "W4A8"
    assert p5080.stream_experts_from_host is False
    assert p5080.default_draft_k == 8
    assert p5060.moe_quant_format == "W4A8"
    assert p5060.stream_experts_from_host is True
    assert p5060.usable_vram_gib <= 7.35
    assert p5060.two_hit_admission is True
    assert p5060.default_draft_k == 4
    with pytest.raises(KeyError):
        get_hardware_profile("nonexistent_gpu")


@pytest.mark.parametrize("draft_k", [1, 2, 4, 8])
def test_greedy_exact_parity_partial_and_full_acceptance(draft_k: int) -> None:
    """Draft model with partial matches MUST produce 100% bit-exact greedy tokens vs K=1."""
    vocab = 64
    target_fwd = _make_deterministic_target(vocab=vocab)
    prof = dataclasses.replace(get_hardware_profile("rtx5080_16g_w4a8"), verify_mode="greedy")

    base_runner = SpeculativeDraftRunner(profile=prof)
    base_res = base_runner.generate(seed_token=5, target_forward_fn=target_fwd, max_new_tokens=24, draft_k=0, temperature=0.0, device=torch.device("cpu"))

    # Drafter that predicts exact token on even positions and wrong token on odd positions
    step_counter = {"pos": 0}

    def imperfect_draft(last_tok: torch.Tensor, _hid, k: int):
        ids = torch.empty((1, k), dtype=torch.long)
        cur = int(last_tok[0, 0].item())
        p = step_counter["pos"]
        for i in range(k):
            exact = (cur + p + i + 3) % vocab
            ids[0, i] = exact if (i % 2 == 0) else ((exact + 7) % vocab)
            cur = int(ids[0, i].item())
        return ids, None

    def on_acc(_toks, n_emit: int):
        step_counter["pos"] += n_emit

    draft = ExternalDraftModelAdapter(imperfect_draft, on_accept_fn=on_acc)
    spec_runner = SpeculativeDraftRunner(profile=prof, draft_adapter=draft)
    spec_res = spec_runner.generate(seed_token=5, target_forward_fn=target_fwd, max_new_tokens=24, draft_k=draft_k, temperature=0.0, device=torch.device("cpu"))

    assert spec_res.tokens == base_res.tokens
    assert spec_res.mean_tau > 1.0
    assert spec_res.total_tokens == 24


def test_mtp_head_adapter_and_rollback_checkpointer() -> None:
    vocab, hidden = 32, 16
    emb_w = torch.randn(vocab, hidden)
    proj_w = torch.randn(vocab, hidden)

    def embed_fn(ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(ids, emb_w)

    def mtp_step_fn(emb: torch.Tensor, hid: torch.Tensor, pos: int):
        out = emb + hid * 0.5 + (pos * 0.01)
        return out, out

    def lm_head_fn(h: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(h, proj_w)

    adapter = MtpHeadDraftAdapter(embed_fn=embed_fn, mtp_step_fn=mtp_step_fn, lm_head_fn=lm_head_fn)
    prop = adapter.propose(torch.tensor([[3]]), torch.zeros(1, 1, hidden), k_steps=4, past_tokens=[])
    assert prop.draft_tok_ids.shape == (1, 4)
    assert prop.draft_logits is not None and prop.draft_logits.shape == (1, 4, vocab)

    lin_kv = _FakeLinearKV()
    attn_kv = _FakeAttnKV()
    chk = HybridStateCheckpointer([lin_kv, attn_kv])
    chk.checkpoint()
    lin_kv.state.extend([10, 11, 12, 13, 14])
    attn_kv.index = 5
    chk.commit_or_rollback(accepted_draft_count=2, total_draft_k=4)
    assert lin_kv.rollbacks == 1
    assert len(lin_kv.state) == 4  # 1 initial + 3 kept (5 - 2 rolled back)
    assert attn_kv.index == 3  # base 0 + accepted_draft(2) + 1


def test_ring_ngram_adapter_proposes_repeated_pattern() -> None:
    ngram = RingNgramDraftAdapter(n=4, ring_capacity=64)
    past = [10, 20, 30, 40, 50, 60, 10, 20, 30]
    prop = ngram.propose(torch.tensor([[30]]), None, k_steps=3, past_tokens=past)
    assert prop.draft_tok_ids[0].tolist() == [40, 50, 60]


def test_stochastic_verify_zero_mat_and_materialized_all_accept_bonus_token() -> None:
    """When draft_logits == target_logits, all K tokens accept and bonus token comes from pos K."""
    torch.manual_seed(123)
    bsz, k_steps, vocab = 1, 4, 64
    base_lg = torch.randn(bsz, k_steps + 1, vocab, dtype=torch.bfloat16)
    # Make position K overwhelmingly peak at token 42 for deterministic bonus check
    base_lg[0, k_steps, :] = -30.0
    base_lg[0, k_steps, 42] = 30.0
    draft_ids = base_lg[:, :k_steps, :].argmax(dim=-1)
    prop = DraftProposal(draft_tok_ids=draft_ids, draft_logits=base_lg[:, :k_steps, :].clone())

    for mode in ("zero_mat", "materialized"):
        eng = SpeculativeVerifyEngine(verify_mode=mode)
        res = eng.verify(base_lg, prop, temperature=0.7, top_p=0.95, seed=99)
        assert int(res.accepted_count[0].item()) == k_steps
        assert int(res.next_tokens[0, k_steps].item()) == 42


def test_interrupt_preemption_stops_cleanly() -> None:
    calls = {"n": 0}

    def check_interrupt():
        calls["n"] += 1
        if calls["n"] >= 3:
            raise comfy.model_management.InterruptProcessingException()

    target_fwd = _make_deterministic_target(vocab=32)
    prof = dataclasses.replace(get_hardware_profile("rtx5060_8g_w4a8"), verify_mode="greedy")
    runner = SpeculativeDraftRunner(profile=prof, interrupt_checker=check_interrupt)
    res = runner.generate(seed_token=1, target_forward_fn=target_fwd, max_new_tokens=20, draft_k=0, device=torch.device("cpu"))
    assert res.interrupted is True
    assert res.total_tokens == 2


def test_piece_differentiation_benchmark_cpu_smoke() -> None:
    res = run_piece_differentiation_benchmark(
        profile_name="rtx5060_8g_w4a8",
        vocab_size=256,
        hidden_dim=64,
        num_layers=4,
        num_tokens=12,
        draft_k=4,
        device=torch.device("cpu"),
    )
    assert res["spec_greedy"]["greedy_parity_mismatches_vs_k1"] == 0
    assert res["k1_baseline"]["total_tokens"] == 12
    assert res["spec_greedy"]["total_tokens"] == 12
    assert res["spec_stochastic_zero_mat_404"]["total_tokens"] == 12
    assert res["spec_stochastic_materialized"]["total_tokens"] == 12
    assert res["spec_greedy"]["expert_cache_hit_rate_pct"] is not None
