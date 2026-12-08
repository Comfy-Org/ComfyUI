import pytest
import torch

import comfy.ldm.modules.attention as attention_mod
import comfy.model_management as mm


def test_mps_sdpa_chunked_matches_full_unmasked():
    torch.manual_seed(0)
    b, h, seq_q, seq_k, dh = 2, 4, 37, 29, 16
    q = torch.randn(b, h, seq_q, dh)
    k = torch.randn(b, h, seq_k, dh)
    v = torch.randn(b, h, seq_k, dh)

    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    orig_limit = attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS
    try:
        # Force multiple query chunks (max_q = 1000 // (2*4*29) = 4)
        attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS = 1000
        got = attention_mod._mps_sdpa_chunked(q, k, v, mask=None, sdpa_extra={})
    finally:
        attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS = orig_limit

    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mask_q_dim", [1, 37])
def test_mps_sdpa_chunked_matches_full_masked(mask_q_dim):
    torch.manual_seed(1)
    b, h, seq_q, seq_k, dh = 2, 4, 37, 29, 16
    q = torch.randn(b, h, seq_q, dh)
    k = torch.randn(b, h, seq_k, dh)
    v = torch.randn(b, h, seq_k, dh)
    mask = torch.zeros(b, 1, mask_q_dim, seq_k)
    mask[..., -5:] = -1e4

    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    orig_limit = attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS
    try:
        attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS = 1000
        got = attention_mod._mps_sdpa_chunked(q, k, v, mask=mask, sdpa_extra={})
    finally:
        attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS = orig_limit

    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_mps_default_enables_pytorch_attention():
    if mm.torch_version_numeric >= (2, 5) and mm.cpu_state == mm.CPUState.MPS:
        assert mm.pytorch_attention_enabled() is True


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_attention_pytorch_mps_chunked_matches_full():
    torch.manual_seed(2)
    b, h, seq_q, seq_k, dh = 1, 4, 128, 128, 64
    q = torch.randn(b, h, seq_q, dh, device="mps", dtype=torch.float16) * 0.1
    k = torch.randn(b, h, seq_k, dh, device="mps", dtype=torch.float16) * 0.1
    v = torch.randn(b, h, seq_k, dh, device="mps", dtype=torch.float16) * 0.1

    ref = attention_mod.attention_pytorch(q, k, v, h, skip_reshape=True, skip_output_reshape=True)
    orig_limit = attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS
    try:
        attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS = 4 * 32 * 128
        got = attention_mod.attention_pytorch(q, k, v, h, skip_reshape=True, skip_output_reshape=True)
    finally:
        attention_mod._MPS_SDPA_MAX_SCORE_ELEMENTS = orig_limit

    assert torch.allclose(got, ref, atol=1e-3, rtol=1e-3)
