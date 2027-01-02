import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_extras.nodes_images import ImageMergeTileList


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_merge_blends_each_image_without_modifying_tiles(dtype):
    left = torch.eye(3, dtype=dtype)[:, None, None, :].expand(-1, 65, 65, -1)
    right = torch.tensor([[[[0.25, 0.5, 0.75]]]], dtype=dtype).expand(1, 65, 65, 3)
    before = [left.clone(), right.clone()]

    result = ImageMergeTileList.execute([left, right], [97], [65], [33])[0]

    assert result.dtype == dtype and result.device == left.device
    assert result.shape == (3, 65, 97, 3)
    fraction = 2 ** -0.5
    expected = before[0][:, 32, 40] * fraction + before[1][:, 32, 8] * (1 - fraction)
    torch.testing.assert_close(result[:, 32, 40], expected)
    assert torch.equal(left, before[0])
    assert torch.equal(right, before[1])


def test_merge_integer_tiles_at_shifted_edge():
    left = torch.full((1, 64, 64, 3), 20, dtype=torch.uint8)
    right = torch.full_like(left, 80)

    # The last tile shifts left to fit the image, so one column overlaps.
    result = ImageMergeTileList.execute([left, right], [127], [64], [0])[0]

    assert torch.all(result[:, :, 63] == 50)
