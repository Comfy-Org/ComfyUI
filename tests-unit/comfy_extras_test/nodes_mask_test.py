import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available() and not torch.backends.mps.is_available():
    args.cpu = True

from comfy_extras.nodes_mask import GrowMask


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("cpu", torch.float32),
        ("cpu", torch.float16),
        ("cpu", torch.bfloat16),
        ("cpu", torch.float64),
        ("cuda", torch.float32),
        ("cuda", torch.float16),
        ("cuda", torch.bfloat16),
        ("cuda", torch.float64),
        ("mps", torch.float32),
        ("mps", torch.float16),
    ],
)
@pytest.mark.parametrize("tapered_corners", [True, False])
@pytest.mark.parametrize("expand", [-1, 0, 1])
def test_grow_mask_preserves_values_dtype_and_device(device, dtype, tapered_corners, expand):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA bfloat16 is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")

    mask = torch.zeros((2, 5, 5), dtype=dtype, device=device)
    mask[0, 2, 2] = 0.5
    mask[1].fill_(1)
    mask[1, 2, 2] = 0.25

    footprint = torch.ones((3, 3), dtype=dtype, device=device)
    if tapered_corners:
        footprint[0, 0] = footprint[0, 2] = footprint[2, 0] = footprint[2, 2] = 0

    expected = mask.clone()
    if expand > 0:
        expected[0, 1:4, 1:4] = footprint * 0.5
        expected[1].fill_(1)
    elif expand < 0:
        expected[0].zero_()
        expected[1, 1:4, 1:4] = 1 - footprint * 0.75

    (result,) = GrowMask.execute(mask, expand, tapered_corners).result

    torch.testing.assert_close(result, expected, rtol=0, atol=0)
