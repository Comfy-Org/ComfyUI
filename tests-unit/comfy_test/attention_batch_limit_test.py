import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.ldm.modules import attention as comfy_attn


def test_attention_pytorch_sdp_batch_limit_skip_output_reshape(monkeypatch):
    """attention_pytorch must honor skip_output_reshape=True when b > SDP_BATCH_LIMIT."""
    limit = 4
    monkeypatch.setattr(comfy_attn, "SDP_BATCH_LIMIT", limit)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(0)

    b, heads, seq, dim_head = 9, 2, 5, 16
    # skip_reshape=False, skip_output_reshape=True
    q = torch.randn(b, seq, heads * dim_head, device=device, dtype=dtype)
    k = torch.randn(b, seq, heads * dim_head, device=device, dtype=dtype)
    v = torch.randn(b, seq, heads * dim_head, device=device, dtype=dtype)
    out = comfy_attn.attention_pytorch(
        q, k, v, heads, skip_reshape=False, skip_output_reshape=True
    )
    assert out.shape == (b, heads, seq, dim_head)
    ref = F.scaled_dot_product_attention(
        q.view(b, seq, heads, dim_head).transpose(1, 2),
        k.view(b, seq, heads, dim_head).transpose(1, 2),
        v.view(b, seq, heads, dim_head).transpose(1, 2),
    )
    torch.testing.assert_close(out, ref)

    # skip_reshape=False, skip_output_reshape=False (existing behavior preserved)
    out_reshaped = comfy_attn.attention_pytorch(
        q, k, v, heads, skip_reshape=False, skip_output_reshape=False
    )
    assert out_reshaped.shape == (b, seq, heads * dim_head)
    torch.testing.assert_close(out_reshaped, ref.transpose(1, 2).reshape(b, seq, heads * dim_head))

    # skip_reshape=True, skip_output_reshape=True, with per-batch mask & enable_gqa
    q4 = torch.randn(b, 4, seq, dim_head, device=device, dtype=dtype)
    k4 = torch.randn(b, 2, seq, dim_head, device=device, dtype=dtype)
    v4 = torch.randn(b, 2, seq, dim_head, device=device, dtype=dtype)
    mask = torch.randn((b, 1, seq, seq), device=device, dtype=dtype) * 0.5
    out_gqa = comfy_attn.attention_pytorch(
        q4, k4, v4, 4, mask=mask, skip_reshape=True, skip_output_reshape=True, enable_gqa=True
    )
    assert out_gqa.shape == (b, 4, seq, dim_head)
    ref_gqa = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=mask, enable_gqa=True)
    torch.testing.assert_close(out_gqa, ref_gqa)


@pytest.mark.parametrize(
    "kwargs,expected_scale",
    [
        ({}, None),
        ({"scale": None}, None),
        ({"scale": 0.125}, 0.125),
        ({"scale": -1.0}, -1.0),
        ({"scale": 0.0}, 0.0),
    ],
)
def test_attention_flash_optional_scale(monkeypatch, kwargs, expected_scale):
    """flash_attn_wrapper custom_op accepts Optional[float] so scale=None and scale=-1.0 round-trip."""
    captured = []

    def fake_flash_attn(q, k, v, dropout_p=0.0, causal=False, softmax_scale=None):
        captured.append(softmax_scale)
        return q.clone()

    # Re-registering custom_op isn't needed: monkeypatch flash_attn_func if wrapper exists.
    if hasattr(comfy_attn, "FLASH_ATTN_ERROR"):
        pytest.skip(f"comfy::flash_attn custom_op unavailable: {comfy_attn.FLASH_ATTN_ERROR}")

    monkeypatch.setattr(comfy_attn, "flash_attn_func", fake_flash_attn, raising=False)
    b, heads, seq, dim_head = 2, 4, 8, 16
    q = torch.randn(b, seq, heads * dim_head)
    k = torch.randn(b, seq, heads * dim_head)
    v = torch.randn(b, seq, heads * dim_head)
    out = comfy_attn.attention_flash(q, k, v, heads, **kwargs)
    assert out.shape == (b, seq, heads * dim_head)
    assert captured == [expected_scale]
