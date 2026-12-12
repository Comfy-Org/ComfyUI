"""Attention masks in the split and sub-quadratic paths, against scaled_dot_product_attention."""
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ldm.modules.attention as attention  # noqa: E402
from comfy.ldm.modules.sub_quadratic_attention import efficient_dot_product_attention  # noqa: E402


def _qkv(batch=2, heads=4, q_tokens=6, k_tokens=24, dim_head=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = lambda t: (batch, t, heads * dim_head)  # noqa: E731
    return (torch.randn(shape(q_tokens), generator=g), torch.randn(shape(k_tokens), generator=g),
            torch.randn(shape(k_tokens), generator=g))


def _padding_mask(batch, k_tokens, valid):
    mask = torch.zeros(batch, k_tokens, dtype=torch.bool)
    for i, n in enumerate(valid):
        mask[i, :n] = True
    return mask[:, None, None, :]           # [B, 1, 1, T], as SAM 3 passes its text mask


@pytest.mark.parametrize("function", [attention.attention_basic, attention.attention_split, attention.attention_sub_quad])
def test_boolean_mask_masks(function):
    q, k, v = _qkv()
    mask = _padding_mask(2, 24, (3, 10))
    expected = attention.attention_pytorch(q, k, v, 4, mask=mask)
    torch.testing.assert_close(function(q, k, v, 4, mask=mask), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("function", [attention.attention_split, attention.attention_sub_quad])
def test_float_mask_is_added(function):
    q, k, v = _qkv(seed=1)
    bias = torch.randn(2, 1, 6, 24, generator=torch.Generator().manual_seed(2))
    expected = attention.attention_pytorch(q, k, v, 4, mask=bias)
    torch.testing.assert_close(function(q, k, v, 4, mask=bias), expected, rtol=1e-5, atol=1e-5)


def _chunked(query, key, value, mask, dtype, upcast=False, kv_chunk_size=1):
    return efficient_dot_product_attention(query.to(dtype), key.transpose(1, 2).to(dtype), value.to(dtype),
                                           kv_chunk_size=kv_chunk_size, use_checkpoint=False,
                                           upcast_attention=upcast, mask=mask).float()


@pytest.mark.parametrize("upcast", [False, True])
def test_masked_key_with_the_highest_fp16_score_gets_no_weight(upcast):
    # one key per chunk, scores [-32, 65504], only the first key attended: the
    # masked key must not set the maximum (with a -65504 bias its score would be 0)
    query = torch.ones(1, 1, 1)
    key = torch.tensor([[[-32.0], [65504.0]]])
    value = torch.tensor([[[0.0], [1.0]]])
    mask = torch.tensor([[[True, False]]])
    out = _chunked(query, key, value, mask, torch.float16, upcast)
    assert out.item() == 0.0


@pytest.mark.parametrize("dtype,upcast", [(torch.float32, False), (torch.float16, False), (torch.float16, True)])
def test_chunked_keys_with_fully_masked_chunks(dtype, upcast):
    g = torch.Generator().manual_seed(3)
    query, key, value = torch.randn(2, 4, 16, generator=g), torch.randn(2, 32, 16, generator=g), torch.randn(2, 32, 16, generator=g)
    key[:, 3] = query.mean(1) * 30          # a masked key with a very high score
    keep = torch.zeros(2, 1, 32, dtype=torch.bool)
    keep[:, :, 18] = True                   # chunks 0 and 1 (of 8 keys) fully masked
    keep[:, :, 20:] = True
    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=keep)
    out = _chunked(query, key, value, keep, dtype, upcast, kv_chunk_size=8)
    assert not out.isnan().any()
    tolerance = 1e-5 if dtype == torch.float32 else 5e-3
    torch.testing.assert_close(out, expected, rtol=tolerance, atol=tolerance)


def test_fully_masked_chunk_of_a_float_mask_at_minus_inf():
    query = torch.ones(1, 2, 8)
    key = torch.randn(1, 16, 8, generator=torch.Generator().manual_seed(4))
    value = torch.randn(1, 16, 8, generator=torch.Generator().manual_seed(5))
    bias = torch.zeros(1, 1, 16)
    bias[..., :8] = float("-inf")            # chunk 0 fully masked
    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=bias)
    out = _chunked(query, key, value, bias, torch.float32, kv_chunk_size=8)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("upcast", [False, True])
def test_masked_chunk_does_not_tie_an_allowed_key_at_the_lowest_fp16_score(upcast):
    # one key per chunk, scores [-65504, 1], only the first key attended: the
    # masked chunk must get no weight (masked with -65504 it would tie: 0.5)
    query = torch.ones(1, 1, 1)
    key = torch.tensor([[[-65504.0], [1.0]]])
    value = torch.tensor([[[0.0], [1.0]]])
    mask = torch.tensor([[[True, False]]])
    out = _chunked(query, key, value, mask, torch.float16, upcast)
    assert out.item() == 0.0


@pytest.mark.parametrize("kv_chunk_size", [4, 16])    # chunked keys, and one chunk (no key chunking)
def test_fully_masked_rows_give_zero_as_sdpa(kv_chunk_size):
    g = torch.Generator().manual_seed(6)
    query, key, value = torch.randn(2, 3, 8, generator=g), torch.randn(2, 16, 8, generator=g), torch.randn(2, 16, 8, generator=g)
    keep = torch.ones(2, 3, 16, dtype=torch.bool)
    keep[0, 1] = False                       # one query row attends to nothing
    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=keep)
    out = _chunked(query, key, value, keep, torch.float32, kv_chunk_size=kv_chunk_size)
    assert not out.isnan().any()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("function", [attention.attention_split, attention.attention_sub_quad])
def test_fully_masked_rows_give_zero_as_sdpa_through_attention(function):
    q, k, v = _qkv(batch=1, q_tokens=4, k_tokens=8, seed=7)
    mask = torch.ones(1, 1, 4, 8, dtype=torch.bool)
    mask[..., 2, :] = False
    expected = attention.attention_pytorch(q, k, v, 4, mask=mask)
    out = function(q, k, v, 4, mask=mask)
    assert not out.isnan().any()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("function", [attention.attention_split, attention.attention_sub_quad])
@pytest.mark.parametrize("fully_masked_row", [False, True])
def test_boolean_mask_keeps_backward_working(function, fully_masked_row):
    q, k, v = (t.requires_grad_() for t in _qkv(batch=1, q_tokens=4, k_tokens=8, seed=8))
    mask = torch.ones(1, 1, 4, 8, dtype=torch.bool)
    mask[..., 5:] = False
    if fully_masked_row:
        mask[..., 1, :] = False
    function(q, k, v, 4, mask=mask).sum().backward()
    qr, kr, vr = (t.detach().clone().requires_grad_() for t in (q, k, v))
    attention.attention_pytorch(qr, kr, vr, 4, mask=mask).sum().backward()
    for got, want in ((q.grad, qr.grad), (k.grad, kr.grad), (v.grad, vr.grad)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
