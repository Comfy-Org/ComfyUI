"""Unit tests for native Qwen4 Multi-Token Prediction (MTP) speculative decoding.

Covers:
1. ComfyUI TextGenerateV2 ``mtp`` option resolution (auto, off, 1..7, tree* modes, no-MTP checkpoint).
2. Qwen4MTPHead K=1..7 exact greedy parity vs ``mtp="off"`` on a hybrid GDN + QSA + PLE model.
3. Forced full-accept (bonus + MTP KV sync), partial-accept, and full-reject GDN/PLE rollback parity.
4. Repetition penalty and presence penalty exact greedy parity (with and without initial_tokens).
5. Mid-verify stop-token truncation and clean KV/GDN/PLE rollback parity.
6. VLM 3D M-RoPE position_ids parity (where ``next_pos != past_len``).
7. Stochastic speculative rejection sampling stability and bounds.
8. TextGenerateV2 end-to-end ``mtp`` option wiring.
9. ``invalidate_cuda_graphs()`` cleanup of ``_mtp_draft_graph``, ``_mtp_sync_graph``,
   ``_mtp_kv_pool``, and ``_whole_verify_graphs`` (including ``commit_graphs``).
"""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

cli_args.cpu = True

import comfy.model_patcher as model_patcher
import comfy.model_state as model_state_mod
import comfy.ops as comfy_ops
from comfy.text_encoders import qwen4 as qwen4_mod
from comfy_extras.nodes_textgen import TextGenerateV2


def _make_tiny_mtp_qwen4(
    *,
    seed: int = 1234,
    with_ple: bool = True,
    with_indexer: bool = True,
    with_mtp: bool = True,
    stop_tokens: list[int] | None = None,
    device: str = "cpu",
) -> qwen4_mod.Qwen4:
    """Build a deterministic tiny hybrid Qwen4 (GDN + QSA + optional PLE + optional MTP)."""
    torch.manual_seed(seed)
    cfg = {
        "vocab_size": 128,
        "hidden_size": 64,
        "hc_count": 4,
        "num_hidden_layers": 3,
        "layer_types": ["linear_attention", "full_attention", "linear_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "mrope_section": [2, 1, 1],
        "indexer_n_heads": 2 if with_indexer else 0,
        "indexer_head_dim": 16 if with_indexer else 0,
        "indexer_compress_ratio": 4 if with_indexer else 0,
        "indexer_budget": 16 if with_indexer else 0,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "conv_kernel_size": 4,
        "num_experts": 0,
        "intermediate_size": 128,
        "ple_layer_idx": 1 if with_ple else -1,
        "ple_shard_sizes": [256],
        "ple_n_heads": 2,
        "ple_head_dim": 8,
        "ple_conv_kernel_size": 3,
        "ngram_size": 3,
        "lm_head": True,
        "mtp": with_mtp,
        "has_vision": False,
        "stop_tokens": [0, 1] if stop_tokens is None else list(stop_tokens),
    }
    dtype = torch.float32
    if device != "cpu":
        dtype = torch.bfloat16
        cfg.update(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128,
                   mrope_section=[11, 11, 10], indexer_head_dim=64, indexer_budget=128)
    qwen4 = qwen4_mod.Qwen4(cfg, dtype=dtype, device=device, ops=comfy_ops.manual_cast)
    with torch.no_grad():
        for name, p in qwen4.named_parameters():
            if "A_log" in name:
                p.uniform_(-2.0, -0.5)
            elif "norm" in name and p.ndim <= 2:
                p.uniform_(-0.05, 0.05)
            else:
                p.normal_(mean=0.0, std=0.08)
    if with_ple:
        table = qwen4.model.layers[1].ple.ple_embedding
        table.layer_multipliers.copy_(torch.tensor([3, 5, 11]))
        table.ngram_heads_offsets.copy_(torch.tensor([0, 128]))
        table.ngram_heads_vocab_sizes.fill_(128)
    qwen4.eval()
    return qwen4


def _prompt_embeds_and_ids(qwen4: qwen4_mod.Qwen4, token_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        emb = qwen4.model.embed_tokens(ids).to(torch.float32)
    return emb, ids


# ---------------------------------------------------------------------------
# 1. Option Resolution (TextGenerateV2 + Python API)
# ---------------------------------------------------------------------------
def test_resolve_mtp_mode_options():
    q_with = _make_tiny_mtp_qwen4(with_ple=False, with_indexer=False, with_mtp=True)
    assert q_with._resolve_mtp_mode(False) == (0, False)
    assert q_with._resolve_mtp_mode(None) == (0, False)
    assert q_with._resolve_mtp_mode("off") == (0, False)
    assert q_with._resolve_mtp_mode("0") == (0, False)
    assert q_with._resolve_mtp_mode(0) == (0, False)
    assert q_with._resolve_mtp_mode(True) == (3, True)
    assert q_with._resolve_mtp_mode("auto") == (3, True)
    assert q_with._resolve_mtp_mode("1") == (1, False)
    assert q_with._resolve_mtp_mode("2") == (2, False)
    assert q_with._resolve_mtp_mode("3") == (3, False)
    assert q_with._resolve_mtp_mode("4") == (4, False)
    assert q_with._resolve_mtp_mode("5") == (5, False)
    for option in (7, 8, "7", "k7", "tree7s1", "99"):
        assert q_with._resolve_mtp_mode(option) == (7, False)
    assert q_with._resolve_mtp_mode("k2") == (2, False)
    assert q_with._resolve_mtp_mode(3) == (3, False)
    assert q_with._resolve_mtp_mode("tree2s1") == (2, False)
    assert q_with._resolve_mtp_mode("tree3s1") == (3, False)
    assert q_with._resolve_mtp_mode("tree4s1m8") == (4, False)

    q_without = _make_tiny_mtp_qwen4(with_ple=False, with_indexer=False, with_mtp=False)
    assert q_without.mtp is None
    assert q_without._resolve_mtp_mode(True) == (0, False)
    assert q_without._resolve_mtp_mode("3") == (0, False)


# ---------------------------------------------------------------------------
# 2. Qwen4MTPHead K=1..7 Exact Greedy Parity vs mtp="off"
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mtp_mode", ["1", "2", "3", "4", "5", "6", "7", "auto"])
def test_mtp_exact_greedy_parity_vs_off(mtp_mode: str):
    qwen4 = _make_tiny_mtp_qwen4(seed=101, with_ple=True, with_indexer=True, with_mtp=True)
    counters = qwen4_mod.attach_qwen4_execution_counters(qwen4)
    prompt_ids = [10, 21, 32, 43, 54, 65]
    emb, ids = _prompt_embeds_and_ids(qwen4, prompt_ids)

    with torch.no_grad():
        ref = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=16,
            temperature=0.0,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp="off",
        )
        counters.reset()
        got = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=16,
            temperature=0.0,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp=mtp_mode,
        )

    assert len(ref) == 16
    assert got == ref
    assert counters.mtp_steps > 0
    assert counters.mtp_draft_tokens > 0


# ---------------------------------------------------------------------------
# 3. Forced Full-Accept, Partial-Accept, and Full-Reject GDN + PLE Rollback Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", ["all_accept", "partial_accept", "all_reject"])
def test_mtp_forced_accept_partial_reject_rollback_parity(monkeypatch, scenario: str):
    qwen4 = _make_tiny_mtp_qwen4(seed=202, with_ple=True, with_indexer=True, with_mtp=True, stop_tokens=[])
    counters = qwen4_mod.attach_qwen4_execution_counters(qwen4)
    prompt_ids = [7, 14, 28, 42, 56, 70]
    emb, ids = _prompt_embeds_and_ids(qwen4, prompt_ids)

    ref_state = model_state_mod.ModelState()
    with torch.no_grad():
        ref = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=14,
            temperature=0.0,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp="off",
            model_state=ref_state,
        )
    assert len(ref) == 14

    orig_draft = qwen4._run_eager_mtp_draft_step
    draft_cursor = {"emitted_so_far": 1, "k_in_step": 0}
    orig_verify = qwen4.model._run_eager_verify_step

    def _controlled_draft(host_tok_id, in_hc, rope_pos_int, mtp_kv, device, exec_dtype):
        logits, _, out_hc = orig_draft(host_tok_id, in_hc, rope_pos_int, mtp_kv, device, exec_dtype)
        k_idx = draft_cursor["k_in_step"]
        target_pos = draft_cursor["emitted_so_far"] + k_idx
        draft_cursor["k_in_step"] += 1

        true_tok = ref[target_pos] if target_pos < len(ref) else 5
        wrong_tok = ((true_tok + 17) % 120) + 2
        if wrong_tok == true_tok:
            wrong_tok = ((wrong_tok + 1) % 120) + 2

        if scenario == "all_accept":
            forced_tok = true_tok
        elif scenario == "partial_accept":
            # Accept draft 0, reject draft 1 -> forces rollback at n_acc = 2 (mid-verify)
            forced_tok = true_tok if k_idx == 0 else wrong_tok
        else:
            # Reject draft 0 immediately -> forces rollback at n_acc = 1
            forced_tok = wrong_tok

        patched_logits = torch.full_like(logits, -10.0)
        patched_logits[0, forced_tok] = 20.0
        patched_tok = torch.tensor([[forced_tok]], dtype=torch.long, device=device)
        return patched_logits, patched_tok, out_hc

    def _tracking_verify(*args, **kwargs):
        out = orig_verify(*args, **kwargs)
        # Update cursor based on what scenario will accept in this K=3 verify step
        if scenario == "all_accept":
            draft_cursor["emitted_so_far"] += 4
        elif scenario == "partial_accept":
            draft_cursor["emitted_so_far"] += 2
        else:
            draft_cursor["emitted_so_far"] += 1
        draft_cursor["k_in_step"] = 0
        return out

    monkeypatch.setattr(qwen4, "_run_eager_mtp_draft_step", _controlled_draft)
    monkeypatch.setattr(qwen4.model, "_run_eager_verify_step", _tracking_verify)

    mtp_state = model_state_mod.ModelState()
    counters.reset()
    with torch.no_grad():
        got = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=14,
            temperature=0.0,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp="3",
            model_state=mtp_state,
        )

    assert got == ref
    assert counters.mtp_steps > 0
    if scenario == "all_accept":
        assert counters.mtp_accepted_tokens > 0
    elif scenario == "partial_accept":
        assert counters.mtp_accepted_tokens > 0
        assert counters.mtp_rollbacks > 0
    else:
        assert counters.mtp_accepted_tokens == 0
        assert counters.mtp_rollbacks == counters.mtp_steps

    # Verify exact saved KV / GDN / PLE state parity after rollback!
    assert mtp_state.metadata["length"] == ref_state.metadata["length"]
    assert mtp_state.metadata["position"] == ref_state.metadata["position"]
    assert mtp_state.metadata["pending"] == ref_state.metadata["pending"]
    for ref_c, mtp_c in zip(ref_state.metadata["caches"], mtp_state.metadata["caches"]):
        for key in ref_c:
            val_r, val_m = ref_c[key], mtp_c[key]
            if torch.is_tensor(val_r):
                torch.testing.assert_close(val_m, val_r, atol=1e-5, rtol=0)
            else:
                assert val_m == val_r


# ---------------------------------------------------------------------------
# 4. Repetition & Presence Penalty Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mtp_mode", ["1", "2", "3"])
def test_mtp_repetition_and_presence_penalty_parity(mtp_mode: str):
    qwen4 = _make_tiny_mtp_qwen4(seed=303, with_ple=True, with_indexer=True, with_mtp=True)
    prompt_ids = [11, 22, 33, 44, 55]
    emb, ids = _prompt_embeds_and_ids(qwen4, prompt_ids)

    with torch.no_grad():
        ref = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=16,
            temperature=0.0,
            repetition_penalty=1.35,
            presence_penalty=0.6,
            initial_tokens=prompt_ids,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp="off",
        )
        got = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=16,
            temperature=0.0,
            repetition_penalty=1.35,
            presence_penalty=0.6,
            initial_tokens=prompt_ids,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp=mtp_mode,
        )

    assert got == ref


# ---------------------------------------------------------------------------
# 5. Stop-Token Mid-Verify Parity (Rollback Truncates Exactly at Stop Token)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stop_pos_idx", [1, 2, 3])
def test_mtp_stop_token_mid_verify_parity(monkeypatch, stop_pos_idx: int):
    qwen4 = _make_tiny_mtp_qwen4(seed=404, with_ple=True, with_indexer=False, with_mtp=True, stop_tokens=[])
    prompt_ids = [9, 18, 27, 36]
    emb, ids = _prompt_embeds_and_ids(qwen4, prompt_ids)

    # First run greedy baseline with no stop tokens to discover exact token at stop_pos_idx
    with torch.no_grad():
        full_seq = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=10,
            temperature=0.0,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            stop_tokens=[],
            mtp="off",
        )
    chosen_stop = full_seq[stop_pos_idx]
    expected_prefix = full_seq[: full_seq.index(chosen_stop) + 1]

    # Force MTP to draft exact full_seq tokens so stop token occurs mid-verify!
    orig_draft = qwen4._run_eager_mtp_draft_step
    step_k = {"k": 0}

    def _exact_draft(host_tok_id, in_hc, rope_pos_int, mtp_kv, device, exec_dtype):
        logits, _, out_hc = orig_draft(host_tok_id, in_hc, rope_pos_int, mtp_kv, device, exec_dtype)
        idx = 1 + step_k["k"]
        step_k["k"] += 1
        tok = full_seq[idx] if idx < len(full_seq) else 5
        patched = torch.full_like(logits, -10.0)
        patched[0, tok] = 20.0
        return patched, torch.tensor([[tok]], dtype=torch.long, device=device), out_hc

    monkeypatch.setattr(qwen4, "_run_eager_mtp_draft_step", _exact_draft)

    ref_state = model_state_mod.ModelState()
    mtp_state = model_state_mod.ModelState()
    with torch.no_grad():
        ref = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=10,
            temperature=0.0,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            stop_tokens=[chosen_stop],
            mtp="off",
            model_state=ref_state,
        )
        got = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=10,
            temperature=0.0,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            stop_tokens=[chosen_stop],
            mtp="3",
            model_state=mtp_state,
        )

    assert ref == expected_prefix
    assert got == ref
    assert got[-1] == chosen_stop
    assert mtp_state.metadata["length"] == ref_state.metadata["length"]


# ---------------------------------------------------------------------------
# 6. VLM 3D M-RoPE Position IDs Parity (next_pos != past_len)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mtp_mode", ["2", "3", "auto"])
def test_mtp_vlm_3d_mrope_parity(mtp_mode: str):
    qwen4 = _make_tiny_mtp_qwen4(seed=505, with_ple=True, with_indexer=True, with_mtp=True, stop_tokens=[])
    prompt_ids = [5, 6, 99, 99, 99, 99, 7, 8]  # 4 vision tokens in the middle
    emb, ids = _prompt_embeds_and_ids(qwen4, prompt_ids)

    # Realistic 3D M-RoPE grid (shape [3, L] matching qwen2vl_mrope_position_ids)
    # where image tokens share t=2, h in {2,3}, w in {2,3}, so trailing text ends at pos 5
    # while past_len is 8 (next_pos=6 != past_len=8!).
    pos_3d = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 4, 5],  # T
            [0, 1, 2, 2, 3, 3, 4, 5],  # H
            [0, 1, 2, 3, 2, 3, 4, 5],  # W
        ],
        dtype=torch.long,
    )

    with torch.no_grad():
        ref = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=12,
            temperature=0.0,
            position_ids=pos_3d.clone(),
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp="off",
        )
        got = qwen4.generate(
            emb.clone(),
            do_sample=False,
            max_length=12,
            temperature=0.0,
            position_ids=pos_3d.clone(),
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp=mtp_mode,
        )

    assert len(ref) == 12
    assert got == ref


# ---------------------------------------------------------------------------
# 7. Stochastic Speculative Rejection Sampling Stability
# ---------------------------------------------------------------------------
def test_mtp_stochastic_speculative_sampling():
    qwen4 = _make_tiny_mtp_qwen4(seed=606, with_ple=True, with_indexer=False, with_mtp=True)
    counters = qwen4_mod.attach_qwen4_execution_counters(qwen4)
    prompt_ids = [12, 24, 36, 48]
    emb, ids = _prompt_embeds_and_ids(qwen4, prompt_ids)

    with torch.no_grad():
        out = qwen4.generate(
            emb.clone(),
            do_sample=True,
            max_length=12,
            temperature=0.8,
            top_k=16,
            top_p=0.9,
            min_p=0.05,
            repetition_penalty=1.15,
            presence_penalty=0.25,
            seed=777,
            initial_tokens=prompt_ids,
            initial_input_ids=ids,
            execution_dtype=torch.float32,
            mtp="3",
        )

    assert 1 <= len(out) <= 12
    assert all(0 <= tid < 128 for tid in out)
    assert counters.mtp_steps > 0


# ---------------------------------------------------------------------------
# 8. TextGenerateV2 End-to-End MTP Option Wiring
# ---------------------------------------------------------------------------
def test_text_generate_v2_mtp_option_wiring():
    qwen4 = _make_tiny_mtp_qwen4(seed=707, with_ple=False, with_indexer=False, with_mtp=True)
    counters = qwen4_mod.attach_qwen4_execution_counters(qwen4)
    recorded_mtp_args: list[object] = []

    class _FakeClip:
        def tokenize(self, prompt, **_kwargs):
            return [[(10, 1.0), (20, 1.0), (30, 1.0), (40, 1.0)]]

        def generate(self, tokens, do_sample=False, max_length=8, mtp=True, **_kwargs):
            recorded_mtp_args.append(mtp)
            ids = torch.tensor([[t[0] for t in tokens[0]]], dtype=torch.long)
            with torch.no_grad():
                emb = qwen4.model.embed_tokens(ids).to(torch.float32)
                return qwen4.generate(
                    emb,
                    do_sample=do_sample,
                    max_length=max_length,
                    temperature=0.0,
                    execution_dtype=torch.float32,
                    mtp=mtp,
                )

        def decode(self, token_ids, **_kwargs):
            return " ".join(str(t) for t in token_ids)

    fake_clip = _FakeClip()
    out_off = TextGenerateV2.execute(
        clip=fake_clip,
        prompt="hello",
        max_length=8,
        sampling_mode={"sampling_mode": "off"},
        mtp="off",
    )
    counters.reset()
    out_auto = TextGenerateV2.execute(
        clip=fake_clip,
        prompt="hello",
        max_length=8,
        sampling_mode={"sampling_mode": "off"},
        mtp="auto",
    )
    out_k3 = TextGenerateV2.execute(
        clip=fake_clip,
        prompt="hello",
        max_length=8,
        sampling_mode={"sampling_mode": "off"},
        mtp="3",
    )

    assert recorded_mtp_args == [False, True, "3"]
    assert out_auto.result[0] == out_off.result[0]
    assert out_k3.result[0] == out_off.result[0]
    assert counters.mtp_steps > 0


# ---------------------------------------------------------------------------
# 9. invalidate_cuda_graphs() Cleanup of All MTP + Verify Graph Resources
# ---------------------------------------------------------------------------
def test_invalidate_cuda_graphs_clears_mtp_and_verify_graphs():
    qwen4 = _make_tiny_mtp_qwen4(seed=808, with_ple=False, with_indexer=False, with_mtp=True)

    reset_log: list[str] = []

    class _FakeGraph:
        def __init__(self, tag: str):
            self.tag = tag

        def reset(self) -> None:
            reset_log.append(self.tag)

    qwen4._mtp_draft_graph = {"graph": _FakeGraph("mtp_draft")}
    qwen4._mtp_draft_warmed = {"sig": ("warm",)}
    qwen4._mtp_sync_graph = {"graph": _FakeGraph("mtp_sync")}
    qwen4._mtp_sync_warmed = {"sig": ("warm",)}
    qwen4._mtp_kv_pool[("cpu", torch.float32)] = (64, SimpleNamespace(index=3))
    qwen4.model._whole_verify_graphs[(4, ())] = {
        "graph": _FakeGraph("whole_verify_4"),
        "commit_graphs": [_FakeGraph(f"commit_{n}") for n in range(1, 5)],
    }
    qwen4.model._whole_verify_warmed[(4, ())] = {"sig": ("warm",)}

    n_inv = qwen4.invalidate_cuda_graphs()
    assert n_inv == 3
    assert set(reset_log) == {"mtp_draft", "mtp_sync", "whole_verify_4", "commit_1", "commit_2", "commit_3", "commit_4"}
    assert qwen4._mtp_draft_graph is None
    assert qwen4._mtp_draft_warmed is None
    assert qwen4._mtp_sync_graph is None
    assert qwen4._mtp_sync_warmed is None
    assert len(qwen4._mtp_kv_pool) == 0
    assert len(qwen4.model._whole_verify_graphs) == 0
    assert len(qwen4.model._whole_verify_warmed) == 0

    # Default persist_cuda_graphs=False automatically releases _mtp_kv_pool after generate()
    emb, _ = _prompt_embeds_and_ids(qwen4, [10, 20, 30])
    qwen4.persist_cuda_graphs = False
    with torch.no_grad():
        qwen4.generate(emb.clone(), do_sample=False, max_length=6, temperature=0.0, execution_dtype=torch.float32, mtp="2")
    assert len(qwen4._mtp_kv_pool) == 0

    # persist_cuda_graphs=True retains _mtp_kv_pool across calls until invalidate_cuda_graphs()
    qwen4.persist_cuda_graphs = True
    with torch.no_grad():
        qwen4.generate(emb.clone(), do_sample=False, max_length=6, temperature=0.0, execution_dtype=torch.float32, mtp="2")
    assert len(qwen4._mtp_kv_pool) == 1
    qwen4.invalidate_cuda_graphs()
    assert len(qwen4._mtp_kv_pool) == 0


@pytest.mark.parametrize("k", range(1, 6))
@pytest.mark.parametrize("with_ple", [False, True])
def test_screened_mtp_device_chain(monkeypatch, k, with_ple):
    model = _make_tiny_mtp_qwen4(seed=101, with_ple=with_ple, stop_tokens=[]).bfloat16()
    emb, ids = _prompt_embeds_and_ids(model, [10, 21, 32, 43, 54, 65])
    options = dict(do_sample=False, max_length=14, temperature=0, initial_input_ids=ids,
                   execution_dtype=torch.bfloat16)
    with torch.no_grad():
        ref = model.generate(emb, mtp="off", top_p=0.9, **options)

    draft = model._run_eager_mtp_draft_step
    verify = model.model._run_eager_verify_step
    chain = []
    buffers = set()

    def check_step(token, hc, *args):
        assert token.shape == (1, 1) and token.dtype == torch.long and token.device == emb.device
        assert token.storage_offset() == len(chain)
        buffers.add(token.untyped_storage().data_ptr())
        if chain:
            assert torch.equal(token, chain[-1][0])
            assert hc is chain[-1][1]
        logits, chosen, state = draft(token, hc, *args)
        assert logits.numel() == 0
        chain.append((chosen, state))
        return logits, chosen, state

    def check_verify(tokens, *args, **kwargs):
        assert len(chain) == k
        assert isinstance(tokens, list if with_ple else torch.Tensor)
        assert torch.equal(torch.as_tensor(tokens)[1:], torch.cat([t for t, _ in chain]).flatten())
        chain.clear()
        result = verify(tokens, *args, **kwargs)
        assert result[0].numel() == 0
        return result

    monkeypatch.setattr(model, "_run_eager_mtp_draft_step", check_step)
    monkeypatch.setattr(model.model, "_run_eager_verify_step", check_verify)
    with torch.no_grad():
        assert model.generate(emb, mtp=k, **options) == ref
    assert len(buffers) == 1 and not chain
    assert model.model._screened_head is None


@pytest.mark.parametrize("overrides", [
    {"do_sample": True, "temperature": 0.7},
    {"temperature": 1.0},
    {"top_p": 0.8},
    {"min_p": 0.05},
    {"logits_processor": [object()]},
    {"repetition_penalty": 1.1},
    {"presence_penalty": 0.25},
])
def test_full_logits_bypass(overrides):
    model = _make_tiny_mtp_qwen4(with_ple=False, stop_tokens=[]).bfloat16()
    model.persist_cuda_graphs = True
    emb, ids = _prompt_embeds_and_ids(model, [3, 6, 9])
    options = dict(do_sample=False, temperature=0, initial_input_ids=ids, max_length=5,
                   execution_dtype=torch.bfloat16, mtp=2)
    with torch.no_grad():
        model.generate(emb, **options)
        assert model.model._screened_head is not None
        model.generate(emb, **(options | overrides))
    assert model.model._screened_head is None


def test_screened_proxy_lifetime():
    model = _make_tiny_mtp_qwen4(with_ple=False).bfloat16()
    device = torch.device("cpu")
    patcher = model_patcher.ModelPatcher(model, load_device=device, offload_device=device)

    def prepare():
        model._configure_screening(device, torch.bfloat16, True)
        return weakref.ref(model.model._screened_head[0].w_hat)

    old = prepare()
    reused = prepare()
    assert old() is reused()
    with torch.no_grad():
        model.model.lm_head.weight[0].zero_()
    current = prepare()
    assert old() is None
    model.invalidate_cuda_graphs()
    assert current() is None
    current = prepare()
    patcher.unpatch_model(device, unpatch_weights=True)
    assert current() is None
    current = prepare()
    patcher.partially_unload(device, memory_to_free=1024)
    assert current() is None
    model.model.lm_head.weight_function = [lambda w: w]
    model._configure_screening(device, torch.bfloat16, True)
    assert model.model._screened_head is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_five_drafts_in_one_graph():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    model = _make_tiny_mtp_qwen4(with_ple=False, with_indexer=False).to(device, dtype)
    with torch.inference_mode():
        model._configure_screening(device, dtype, True)
        assert model.model._screened_head is not None
        kv = model._borrow_mtp_kv_cache(16, device, dtype)
        table = model.model._get_rope_cos_sin_table(device, 16)
        positions = torch.arange(16, device=device, dtype=torch.int32)
        mask_positions = positions.view(1, 1, 1, -1)
        tokens = torch.zeros(6, device=device, dtype=torch.long)
        states = torch.zeros((6, 1, 1, 4, 64), device=device, dtype=dtype)
        logits = torch.empty((1, 0), device=device, dtype=dtype)

        def chain():
            for j in range(5):
                pos = positions[j : j + 1]
                model._mtp_draft_graph_body(
                    tokens[j : j + 1].view(1, 1), states[j], pos, positions[j + 1 : j + 2],
                    pos.expand(3), mask_positions, table, kv, dtype, logits,
                    tokens[j + 1 : j + 2].view(1, 1), states[j + 1],
                )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            chain()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            chain()
        for first in (31, 12, 87):
            tokens[0] = first
            chain()
            expected = tokens.clone()
            tokens[1:].fill_(-1)
            graph.replay()
            assert torch.equal(tokens, expected)
        graph.reset()
        model.invalidate_cuda_graphs()

@pytest.mark.parametrize("m", [2, 4, 5, 8])
@pytest.mark.parametrize("past", [7, 18])
def test_verify_cache_parity_at_every_prefix(m, past):
    model = _make_tiny_mtp_qwen4(seed=902)
    prompt = torch.arange(3, past + 3).unsqueeze(0)
    tokens = [4, 2, 5, 7, 22, 9, 11, 64][:m]
    with torch.no_grad():
        ref = model.create_cache(max_seq_len=32)
        model.forward_logits(prompt, ref)
        for n in range(1, m + 1):
            expected, _ = model.forward_logits(torch.tensor([[tokens[n - 1]]]), ref)
            cache = model.create_cache(max_seq_len=32)
            model.forward_logits(prompt, cache)
            layers, ple = cache["caches"], cache["ple_state"]
            pristine = [(kv.key.clone(), kv.value.clone()) for kv in (layers[0], layers[2])]
            ple_history = ple.conv_state.clone()
            assert torch.count_nonzero(ple_history) > 0
            _, argmax, _, commit = model.model._run_eager_verify_step(
                tokens, layers, ple, torch.device("cpu"), torch.float32
            )
            for kv, (conv, rec) in zip((layers[0], layers[2]), pristine):
                assert torch.equal(kv.key, conv)
                assert torch.equal(kv.value, rec)
            assert torch.equal(ple.conv_state, ple_history)
            assert argmax[n - 1] == expected[0, 0].argmax()
            commit(n)
            for kv, baseline in zip(layers + [ple], ref["caches"] + [ref["ple_state"]]):
                assert kv.index == baseline.index
                for name, (owner, attr) in kv.state_tensors().items():
                    other, other_attr = baseline.state_tensors()[name]
                    torch.testing.assert_close(getattr(owner, attr), getattr(other, other_attr), atol=1e-5, rtol=0)
            assert ple.token_history == ref["ple_state"].token_history
            assert torch.equal(layers[1].position, ref["caches"][1].position)
            assert torch.equal(layers[1].seqlen, ref["caches"][1].seqlen)


def test_mtp_measured_rates_and_pause():
    policy = qwen4_mod._MTPCostPolicy()
    for _ in range(3):
        assert policy.choose() == 0
        policy.record(0, 1, 2)
    # A long, fully accepted window loses to a fast short one.
    for k, emitted, elapsed in [(3, 4, 10), (1, 1, 1), (2, 3, 5)]:
        for _ in range(3):
            assert policy.choose() == k
            policy.record(k, emitted, elapsed)
    assert policy.choose() == 1
    policy.record(1, 1, 10)
    assert policy.rates[1] == pytest.approx(0.865)
    for _ in range(6):
        policy.record(1, 1, 10)
    assert policy.choose() == 2
    policy.record(2, 1, 10)
    policy.record(2, 1, 10)
    assert policy.choose() is None


def test_mtp_tied_baseline_and_refresh():
    policy = qwen4_mod._MTPCostPolicy(candidates=(3,))
    for _ in range(3):
        policy.record(0, 1, 1)
    for _ in range(32):
        assert policy.choose() == 3
        policy.record(3, 2, 2)
    assert policy.choose() == 0
    policy.record(0, 1, 0.5)
    assert policy.choose() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("whole_graph", [False, True])
def test_mtp_width_eight_graph_greedy_parity(whole_graph):
    model = _make_tiny_mtp_qwen4(seed=913, stop_tokens=[], device="cuda:0")
    model.model.enable_block_cuda_graphs = True
    model.model.enable_whole_model_cuda_graph = whole_graph
    counters = qwen4_mod.attach_qwen4_execution_counters(model)
    ids = torch.tensor([[1, 5, 11, 15]], device="cuda:0")
    with torch.no_grad():
        emb = model.model.embed_tokens(ids)
        options = dict(initial_input_ids=ids, execution_dtype=torch.bfloat16, max_length=32,
                       do_sample=False, temperature=0.0, stop_tokens=[])
        expected = model.generate(emb.clone(), mtp="off", **options)
        counters.reset()
        actual = model.generate(emb.clone(), mtp=7, **options)
    assert actual == expected
    assert counters.mtp_steps >= 3
    if whole_graph:
        assert counters.whole_graph_replays > 0
    else:
        assert counters.graph_block_replays > 0
