import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops


def _reference(q, k, v, attn_mask=None, is_causal=False, scale=None, enable_gqa=False):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)


@pytest.mark.parametrize("score_elems", [1, 6 * 17 * 3, comfy.ops._SDPA_MATH_SCORE_ELEMS])
def test_scores_match_sdpa_for_every_chunk_size(monkeypatch, score_elems):
    monkeypatch.setattr(comfy.ops, "_SDPA_MATH_SCORE_ELEMS", score_elems)
    torch.manual_seed(0)
    q = torch.randn(2, 3, 13, 8)
    k = torch.randn(2, 3, 17, 8)
    v = torch.randn(2, 3, 17, 8)

    actual = comfy.ops._npu_sdpa_math_fallback(q, k, v)
    torch.testing.assert_close(actual, _reference(q, k, v))


def test_matches_sdpa_for_causal_and_rectangular(monkeypatch):
    monkeypatch.setattr(comfy.ops, "_SDPA_MATH_SCORE_ELEMS", 1)
    torch.manual_seed(1)
    for length, key_length in [(12, 12), (8, 12), (15, 10)]:
        q = torch.randn(2, 3, length, 8)
        k = torch.randn(2, 3, key_length, 8)
        v = torch.randn(2, 3, key_length, 8)
        actual = comfy.ops._npu_sdpa_math_fallback(q, k, v, is_causal=True)
        expected = _reference(q, k, v, is_causal=True)
        torch.testing.assert_close(actual, expected)


def test_matches_sdpa_for_bool_mask_and_zeroes_fully_masked_rows(monkeypatch):
    monkeypatch.setattr(comfy.ops, "_SDPA_MATH_SCORE_ELEMS", 1)
    torch.manual_seed(2)
    q = torch.randn(2, 3, 13, 8)
    k = torch.randn(2, 3, 17, 8)
    v = torch.randn(2, 3, 17, 8)
    mask = torch.rand(2, 1, 13, 17) > 0.3
    mask[0, 0, 4, :] = False

    actual = comfy.ops._npu_sdpa_math_fallback(q, k, v, attn_mask=mask)
    expected = _reference(q, k, v, attn_mask=mask)
    expected[0, :, 4, :] = 0
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual[0, :, 4, :], torch.zeros_like(actual[0, :, 4, :]))


def test_matches_sdpa_for_float_mask_and_gqa(monkeypatch):
    monkeypatch.setattr(comfy.ops, "_SDPA_MATH_SCORE_ELEMS", 1)
    torch.manual_seed(3)
    q = torch.randn(2, 4, 9, 8)
    k = torch.randn(2, 2, 11, 8)
    v = torch.randn(2, 2, 11, 8)
    mask = torch.randn(2, 1, 9, 11) * 0.5

    actual = comfy.ops._npu_sdpa_math_fallback(q, k, v, attn_mask=mask, enable_gqa=True)
    torch.testing.assert_close(actual, _reference(q, k, v, attn_mask=mask, enable_gqa=True))
    torch.testing.assert_close(comfy.ops._npu_sdpa_math_fallback(q, k, v, enable_gqa=True), _reference(q, k, v, enable_gqa=True))


def test_preserves_rank_scale_and_fp16_dtype(monkeypatch):
    monkeypatch.setattr(comfy.ops, "_SDPA_MATH_SCORE_ELEMS", 1)
    torch.manual_seed(4)
    q = torch.randn(3, 7, 8)
    k = torch.randn(3, 5, 8)
    v = torch.randn(3, 5, 8)

    actual = comfy.ops._npu_sdpa_math_fallback(q, k, v, scale=0.3)
    assert actual.shape == (3, 7, 8)
    torch.testing.assert_close(actual, _reference(q, k, v, scale=0.3))

    q, k, v = q.half(), k.half(), v.half()
    actual = comfy.ops._npu_sdpa_math_fallback(q, k, v)
    expected = _reference(q.float(), k.float(), v.float()).to(torch.float16)
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
