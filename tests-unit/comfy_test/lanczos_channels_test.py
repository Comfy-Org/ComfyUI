import pytest
import torch

import comfy.utils


@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("method", ["bilinear", "lanczos"])
def test_common_upscale_keeps_channel_dim(channels, method):
    out = comfy.utils.common_upscale(torch.rand(2, channels, 32, 48), 64, 40, method, "disabled")
    assert out.shape == (2, channels, 40, 64)
