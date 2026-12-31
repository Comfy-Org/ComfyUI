from unittest.mock import patch

import torch

import comfy.model_management
from comfy.weight_adapter.boft import BOFTAdapter
from comfy.weight_adapter.oft import OFTAdapter


def test_oft_calculate_weight_applies_rescale():
    torch.manual_seed(0)
    block_num, block_size = 4, 4
    out_dim, in_dim = block_num * block_size, 8
    weight = torch.randn(out_dim, in_dim, dtype=torch.float32)
    blocks = torch.randn(block_num, block_size, block_size, dtype=torch.float32) * 0.05
    rescale = torch.full((out_dim, 1), 1.25, dtype=torch.float32)

    adapter_no_rescale = OFTAdapter(set(), (blocks, None, 0.0, None))
    adapter_with_rescale = OFTAdapter(set(), (blocks, rescale, 0.0, None))

    out_no_rescale = adapter_no_rescale.calculate_weight(
        weight.clone(), "test.weight", 1.0, 1.0, None, lambda x: x
    )
    out_with_rescale = adapter_with_rescale.calculate_weight(
        weight.clone(), "test.weight", 1.0, 1.0, None, lambda x: x
    )

    assert torch.allclose(out_with_rescale, out_no_rescale * rescale, atol=1e-5)


def test_oft_calculate_weight_scales_linearly_with_strength():
    torch.manual_seed(1)
    block_num, block_size = 4, 4
    out_dim, in_dim = block_num * block_size, 8
    weight = torch.randn(out_dim, in_dim, dtype=torch.float32)
    blocks = torch.randn(block_num, block_size, block_size, dtype=torch.float32) * 0.05
    rescale = torch.full((out_dim, 1), 1.2, dtype=torch.float32)

    adapter = OFTAdapter(set(), (blocks, rescale, 0.0, None))
    out_full = adapter.calculate_weight(
        weight.clone(), "test.weight", 1.0, 1.0, None, lambda x: x
    )
    out_half = adapter.calculate_weight(
        weight.clone(), "test.weight", 0.5, 1.0, None, lambda x: x
    )
    out_zero = adapter.calculate_weight(
        weight.clone(), "test.weight", 0.0, 1.0, None, lambda x: x
    )

    assert torch.allclose(out_zero, weight, atol=1e-6)
    assert torch.allclose(out_half - weight, 0.5 * (out_full - weight), atol=1e-5)


def test_boft_calculate_weight_casts_rescale_to_weight_dtype():
    torch.manual_seed(2)
    boft_m, block_num, boft_b = 2, 2, 4
    out_dim, in_dim = block_num * boft_b, 8
    weight = torch.randn(out_dim, in_dim, dtype=torch.bfloat16)
    blocks = torch.randn(boft_m, block_num, boft_b, boft_b, dtype=torch.float32) * 0.05
    rescale = torch.full((out_dim, 1), 1.1, dtype=torch.float32)

    adapter = BOFTAdapter(set(), (blocks, rescale, 0.0, None))
    orig_cast = comfy.model_management.cast_to_device
    cast_input_dtypes = []

    def spy_cast(tensor, device, dtype, *args, **kwargs):
        cast_input_dtypes.append(tensor.dtype)
        return orig_cast(tensor, device, dtype, *args, **kwargs)

    with patch.object(comfy.model_management, "cast_to_device", side_effect=spy_cast):
        out = adapter.calculate_weight(
            weight.clone(),
            "test.weight",
            1.0,
            1.0,
            None,
            lambda x: x,
            intermediate_dtype=torch.float32,
        )

    assert cast_input_dtypes[-1] == torch.bfloat16
    assert out.dtype == torch.bfloat16
    assert not torch.equal(out, weight)
