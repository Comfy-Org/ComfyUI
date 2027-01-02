import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.ldm.modules import attention  # noqa: E402


@pytest.mark.parametrize("free_memory", [0, 1024 * 1024])
@pytest.mark.parametrize("scale", [None, 1.0, 0.0])
def test_sub_quad_scale_with_fp16_queries(monkeypatch, free_memory, scale):
    # Force both the chunked and unchunked KV paths.
    monkeypatch.setattr(attention.model_management, "get_free_memory", lambda *args: (free_memory, 0))
    q = torch.zeros(1, 1, 2, 64, dtype=torch.float16)
    q[..., 0] = 16384
    k = torch.zeros(1, 1, 4, 64, dtype=torch.float16)
    k[..., 0] = torch.arange(4) / 16384
    v = torch.arange(4, dtype=torch.float16).view(1, 1, 4, 1).expand_as(k)

    actual = attention.attention_sub_quad(
        q, k, v, 1, skip_reshape=True, skip_output_reshape=True,
        attn_precision=torch.float32, scale=scale,
    )
    expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=scale)
    torch.testing.assert_close(actual, expected.half(), atol=2e-3, rtol=1e-3)
