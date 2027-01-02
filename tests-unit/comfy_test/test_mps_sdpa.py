import pytest
import torch

import comfy.ldm.modules.attention as attention_mod
import comfy.ldm.modules.diffusionmodules.model as vae_model_mod
import comfy.model_management as mm
import comfy.ops


def test_mps_sdpa_chunked_matches_full_unmasked(monkeypatch):
    torch.manual_seed(0)
    b, h, seq_q, seq_k, dh = 2, 4, 37, 29, 16
    q = torch.randn(b, h, seq_q, dh)
    k = torch.randn(b, h, seq_k, dh)
    v = torch.randn(b, h, seq_k, dh)

    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    monkeypatch.setattr(attention_mod, "_MPS_SDPA_MAX_SCORE_ELEMENTS", 1000)
    got = attention_mod.mps_scaled_dot_product_attention(q, k, v)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mask_q_dim", [1, 37])
def test_mps_sdpa_chunked_matches_full_masked(mask_q_dim, monkeypatch):
    torch.manual_seed(1)
    b, h, seq_q, seq_k, dh = 2, 4, 37, 29, 16
    q = torch.randn(b, h, seq_q, dh)
    k = torch.randn(b, h, seq_k, dh)
    v = torch.randn(b, h, seq_k, dh)
    mask = torch.zeros(b, 1, mask_q_dim, seq_k)
    mask[..., -5:] = -1e4

    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    monkeypatch.setattr(attention_mod, "_MPS_SDPA_MAX_SCORE_ELEMENTS", 1000)
    got = attention_mod.mps_scaled_dot_product_attention(q, k, v, mask=mask)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_mps_sdpa_caps_chunk_by_free_memory(monkeypatch):
    # For (1, 16, 16384, 64) fp32: 1 MiB/row. With 4 GiB free and 1/4 budget -> 1024 rows (< 8191 index cap).
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 4 * 1024**3)
    max_q = attention_mod._mps_sdpa_max_q(
        b=1, h=16, seq_q=16384, seq_k=16384, elem_size=4, device=torch.device("cpu")
    )
    assert max_q == 1024


def test_mps_sdpa_retries_with_smaller_chunks_on_oom(monkeypatch):
    torch.manual_seed(3)
    b, h, seq_q, seq_k, dh = 1, 2, 16, 16, 8
    q = torch.randn(b, h, seq_q, dh)
    k = torch.randn(b, h, seq_k, dh)
    v = torch.randn(b, h, seq_k, dh)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)

    # Start already chunked (cur_q = 8) so `out` is allocated before the OOM,
    # then fail with PyTorch MPS's plain RuntimeError allocator OOM message.
    monkeypatch.setattr(attention_mod, "_MPS_SDPA_MAX_SCORE_ELEMENTS", 2 * 8 * 16)

    seen_q_lens = []
    empty_calls = 0
    real_sdpa = comfy.ops.scaled_dot_product_attention
    real_empty = torch.empty

    def counting_empty(*args, **kwargs):
        nonlocal empty_calls
        empty_calls += 1
        return real_empty(*args, **kwargs)

    def flaky_sdpa(qc, kc, vc, **kwargs):
        seen_q_lens.append(qc.shape[2])
        if qc.shape[2] > 4:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 7.50 GB)")
        return real_sdpa(qc, kc, vc, **kwargs)

    monkeypatch.setattr(torch, "empty", counting_empty)
    monkeypatch.setattr(comfy.ops, "scaled_dot_product_attention", flaky_sdpa)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda: None)
    got = attention_mod.mps_scaled_dot_product_attention(q, k, v)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
    assert 8 in seen_q_lens and 4 in seen_q_lens
    assert empty_calls == 1


def test_is_oom_recognizes_mps_runtime_error_only():
    assert mm.is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 8.00 GB)")) is True
    assert mm.is_oom(RuntimeError("shape mismatch in attention")) is False


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_mps_default_enables_pytorch_attention():
    if mm.torch_version_numeric >= (2, 5) and mm.cpu_state == mm.CPUState.MPS:
        assert mm.pytorch_attention_enabled() is True


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_attention_pytorch_mps_chunked_matches_full(monkeypatch):
    torch.manual_seed(2)
    b, h, seq_q, seq_k, dh = 1, 4, 128, 128, 64
    q = torch.randn(b, h, seq_q, dh, device="mps", dtype=torch.float16) * 0.1
    k = torch.randn(b, h, seq_k, dh, device="mps", dtype=torch.float16) * 0.1
    v = torch.randn(b, h, seq_k, dh, device="mps", dtype=torch.float16) * 0.1

    ref = attention_mod.attention_pytorch(q, k, v, h, skip_reshape=True, skip_output_reshape=True)
    monkeypatch.setattr(attention_mod, "_MPS_SDPA_MAX_SCORE_ELEMENTS", 4 * 32 * 128)
    got = attention_mod.attention_pytorch(q, k, v, h, skip_reshape=True, skip_output_reshape=True)
    assert torch.allclose(got, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_vae_pytorch_attention_mps_chunked_matches_full(monkeypatch):
    torch.manual_seed(4)
    b, c, h, w = 1, 32, 16, 16
    q = torch.randn(b, c, h, w, device="mps", dtype=torch.float16) * 0.1
    k = torch.randn(b, c, h, w, device="mps", dtype=torch.float16) * 0.1
    v = torch.randn(b, c, h, w, device="mps", dtype=torch.float16) * 0.1

    ref = vae_model_mod.pytorch_attention(q, k, v)
    monkeypatch.setattr(attention_mod, "_MPS_SDPA_MAX_SCORE_ELEMENTS", 64 * 256)
    got = vae_model_mod.pytorch_attention(q, k, v)
    assert torch.allclose(got, ref, atol=1e-3, rtol=1e-3)
