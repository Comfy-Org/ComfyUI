"""Boolean attention masks in the split and sub-quadratic paths, against scaled_dot_product_attention."""
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ldm.modules.attention as attention  # noqa: E402
from comfy.ldm.modules.sub_quadratic_attention import efficient_dot_product_attention  # noqa: E402

BACKENDS = [attention.attention_split, attention.attention_sub_quad]


def _qkv(q_tokens=6, k_tokens=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(2, t, 32, generator=g) for t in (q_tokens, k_tokens, k_tokens)]  # 4 heads of 8


def _padding_mask(valid, k_tokens=24):
    mask = torch.zeros(len(valid), 1, 1, k_tokens, dtype=torch.bool)  # as SAM 3 passes its text mask
    for i, n in enumerate(valid):
        mask[i, ..., :n] = True
    return mask


def _chunked(query, key, value, mask, dtype, upcast=False, kv_chunk_size=1):
    return efficient_dot_product_attention(query.to(dtype), key.transpose(1, 2).to(dtype), value.to(dtype),
                                           kv_chunk_size=kv_chunk_size, use_checkpoint=False,
                                           upcast_attention=upcast, mask=mask).float()


@pytest.mark.parametrize("function", BACKENDS)
def test_boolean_mask(function):
    q, k, v = _qkv()
    mask = _padding_mask((3, 10))
    torch.testing.assert_close(function(q, k, v, 4, mask=mask), attention.attention_pytorch(q, k, v, 4, mask=mask))


@pytest.mark.parametrize("function", BACKENDS)
def test_float_mask(function):
    q, k, v = _qkv(seed=1)
    bias = torch.randn(2, 1, 6, 24, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(function(q, k, v, 4, mask=bias), attention.attention_pytorch(q, k, v, 4, mask=bias))


@pytest.mark.parametrize("upcast", [False, True])
@pytest.mark.parametrize("scores", [[-32.0, 65504.0], [-65504.0, 1.0]])
def test_masked_key_gets_no_weight_in_fp16_chunks(scores, upcast):
    # one key per chunk, only the first attended: the masked key must neither set the
    # maximum (65504) nor tie the attended one at the lowest fp16 score (-65504)
    query = torch.ones(1, 1, 1)
    key = torch.tensor(scores).reshape(1, 2, 1)
    value = torch.tensor([0.0, 1.0]).reshape(1, 2, 1)
    mask = attention.bool_mask_to_bias(torch.tensor([[[True, False]]]), torch.float16)
    assert _chunked(query, key, value, mask, torch.float16, upcast).item() == 0.0


@pytest.mark.parametrize("upcast", [False, True])
def test_masked_key_overflowing_fp16_in_a_chunk_with_an_attended_key(upcast):
    # chunks of 2 keys: 65504 - (-32) overflows fp16 in the first chunk, and must still get no weight
    query = torch.ones(1, 1, 1)
    key = torch.tensor([-32.0, 65504.0, -32.0]).reshape(1, 3, 1)
    value = torch.tensor([0.0, 1.0, 1.0]).reshape(1, 3, 1)
    mask = attention.bool_mask_to_bias(torch.tensor([[[True, False, False]]]), torch.float16)
    assert _chunked(query, key, value, mask, torch.float16, upcast, kv_chunk_size=2).item() == 0.0


@pytest.mark.parametrize("upcast", [False, True])
@pytest.mark.parametrize("kv_chunk_size", [1, 2])
def test_small_float_bias_on_large_fp16_scores(kv_chunk_size, upcast):
    # scores of 4096, where fp16 steps by 4: 4096 - 1 rounds to 4096 if the bias is added to the
    # score before the maximum is subtracted, and both keys would get the same weight (0.5)
    query = torch.ones(1, 1, 1)
    key = torch.full((1, 3, 1), 4096.0)
    value = torch.tensor([0.0, 1.0, 1.0]).reshape(1, 3, 1)
    bias = torch.tensor([0.0, -1.0, float("-inf")], dtype=torch.float16).reshape(1, 1, 3)
    out = _chunked(query, key, value, bias, torch.float16, upcast, kv_chunk_size=kv_chunk_size)
    torch.testing.assert_close(out.item(), torch.tensor(-1.0).sigmoid().item(), rtol=0, atol=1e-3)


@pytest.mark.parametrize("upcast", [False, True])
def test_masked_maximum_rounding_does_not_overflow_fp16(upcast):
    # 65504 - 20 rounds to 65472 in fp16: a maximum taken in fp16 would leave the second key at
    # 65504 - 65472 - 20 = 12, and exp(12) overflows fp16 (nan); the values are all 1
    query = torch.ones(1, 1, 1)
    key = torch.full((1, 2, 1), 65504.0)
    value = torch.ones(1, 2, 1)
    bias = torch.tensor([0.0, -20.0], dtype=torch.float16).reshape(1, 1, 2)
    assert _chunked(query, key, value, bias, torch.float16, upcast).item() == 1.0


@pytest.mark.parametrize("upcast", [False, True])
def test_fp32_bias_on_fp16_scores_does_not_round_through_fp16(upcast):
    # 0 - (-65012) rounds to 65024 if the shifted score is stored in fp16: with the fp32 bias added
    # that leaves 12, and exp(12) overflows fp16 (nan); the values are all 1
    query = torch.ones(1, 1, 1)
    key = torch.zeros(1, 2, 1)
    value = torch.ones(1, 2, 1)
    bias = torch.tensor([0.0, -65012.0]).reshape(1, 1, 2)
    assert _chunked(query, key, value, bias, torch.float16, upcast).item() == 1.0


def test_fp64_scores_keep_fp64_with_a_mask():
    # as --fp64_unet runs them: 1e8 and 1e8 + 1 are the same in fp32, and the result would be 0.5
    query = torch.ones(1, 1, 1, dtype=torch.float64)
    key = torch.tensor([1e8, 1e8 + 1], dtype=torch.float64).reshape(1, 1, 2)
    value = torch.tensor([0.0, 1.0], dtype=torch.float64).reshape(1, 2, 1)
    args = dict(kv_chunk_size=1, use_checkpoint=False, upcast_attention=False)
    masked = efficient_dot_product_attention(query, key, value, mask=torch.zeros(1, 1, 2, dtype=torch.float64), **args)
    assert masked.item() == efficient_dot_product_attention(query, key, value, mask=None, **args).item()
    assert masked.item() == pytest.approx(torch.tensor(1.0, dtype=torch.float64).sigmoid().item(), abs=1e-12)


def test_fp64_bias_on_fp32_scores_does_not_round_through_fp32():
    # 0 - (-1e10 - 518) rounds in fp32 (steps of 1024), and adding the fp64 bias then leaves a shifted
    # score far above 0, whose exp overflows fp32 (nan); the values are all 1
    query = torch.ones(1, 1, 1)
    key = torch.zeros(1, 2, 1)
    value = torch.ones(1, 2, 1)
    bias = torch.tensor([0.0, -1e10 - 518], dtype=torch.float64).reshape(1, 1, 2)
    assert _chunked(query, key, value, bias, torch.float32).item() == 1.0


def test_masked_maximum_rounding_up_does_not_zero_a_chunk():
    # fp32 steps by 4096 at 3.8e10: a maximum of score + bias rounds back to the score, and the key's
    # exp(-1600) would underflow, leaving no weight in any chunk (0 / 0)
    query = torch.ones(1, 1, 1)
    key = torch.tensor([-14239315968.0, 38248660992.0]).reshape(1, 2, 1)
    value = torch.tensor([0.0, 1.0]).reshape(1, 2, 1)
    bias = torch.tensor([0.0, -1600.0]).reshape(1, 1, 2)
    assert _chunked(query, key, value, bias, torch.float32).item() == 1.0


def test_small_float_bias_across_key_chunks_on_large_fp32_scores():
    # in fp32 1e8 - 1 rounds to 1e8: the chunks' maxima and the bias are combined apart, so the key keeps
    # its bias of -1 against the other chunk's key
    query = torch.ones(1, 1, 1)
    key = torch.full((1, 2, 1), 1e8)
    value = torch.tensor([0.0, 1.0]).reshape(1, 2, 1)
    bias = torch.tensor([0.0, -1.0]).reshape(1, 1, 2)
    expected = torch.softmax(torch.tensor([0.0, -1.0]), 0)[1]
    torch.testing.assert_close(_chunked(query, key, value, bias, torch.float32).reshape(()), expected)


@pytest.mark.parametrize("dtype,upcast", [(torch.float32, False), (torch.float16, False), (torch.float16, True)])
def test_fully_masked_key_chunks(dtype, upcast):
    g = torch.Generator().manual_seed(3)
    query, key, value = (torch.randn(2, n, 16, generator=g) for n in (4, 32, 32))
    key[:, 3] = query.mean(1) * 30          # a masked key with a very high score
    keep = torch.zeros(2, 1, 32, dtype=torch.bool)
    keep[:, :, 18] = True                   # key chunks 0 and 1 (of 8 keys) fully masked
    keep[:, :, 20:] = True
    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=keep)
    out = _chunked(query, key, value, attention.bool_mask_to_bias(keep, dtype), dtype, upcast, kv_chunk_size=8)
    tolerance = 1e-5 if dtype == torch.float32 else 5e-3
    torch.testing.assert_close(out, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("function", BACKENDS)
def test_query_with_no_key_to_attend_is_not_nan(function):
    q, k, v = _qkv(q_tokens=4, k_tokens=8, seed=4)
    mask = torch.ones(2, 1, 4, 8, dtype=torch.bool)
    mask[..., 5:] = False
    mask[..., 2, :] = False
    out = function(q, k, v, 4, mask=mask)
    assert not out.isnan().any()
    keep = slice(None), [0, 1, 3]
    torch.testing.assert_close(out[keep], attention.attention_pytorch(q, k, v, 4, mask=mask)[keep])


@pytest.mark.parametrize("function", BACKENDS)
def test_boolean_mask_backward(function):
    q, k, v = (t.requires_grad_() for t in _qkv(q_tokens=4, k_tokens=8, seed=5))
    mask = _padding_mask((5, 8), k_tokens=8)
    function(q, k, v, 4, mask=mask).sum().backward()
    qr, kr, vr = (t.detach().clone().requires_grad_() for t in (q, k, v))
    attention.attention_pytorch(qr, kr, vr, 4, mask=mask).sum().backward()
    for got, want in ((q.grad, qr.grad), (k.grad, kr.grad), (v.grad, vr.grad)):
        torch.testing.assert_close(got, want)
