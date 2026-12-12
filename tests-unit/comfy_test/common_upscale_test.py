import pytest
import torch
import torch.nn.functional as F

from comfy.utils import common_upscale


@pytest.mark.parametrize("height, width, rows, cols", [
    (16, 512, slice(7, 9), slice(None)),
    (512, 16, slice(None), slice(7, 9)),
    (8, 16, slice(4, 12), slice(None)),
])
def test_common_upscale_center_crop(height, width, rows, cols):
    image = torch.arange(16 * 16, dtype=torch.float32).reshape(1, 1, 16, 16)
    expected = F.interpolate(image[:, :, rows, cols], size=(height, width), mode="bilinear")

    result = common_upscale(image, width, height, "bilinear", "center")

    torch.testing.assert_close(result, expected)
