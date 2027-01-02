import numpy as np
import pytest
import torch

from comfy_extras.nodes_dataset import CenterCropImagesNode, RandomCropImagesNode


@pytest.mark.parametrize("node, kwargs, top, left", [
    (CenterCropImagesNode, {}, 1, 1),
    (RandomCropImagesNode, {"seed": 42}, 0, 2),
])
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_crop_preserves_pixel_values_across_frames(node, kwargs, top, left, channels):
    images = torch.linspace(-0.1, 1.1, 2 * 4 * 4 * channels).reshape(2, 4, 4, channels)
    result = node.execute(images, width=2, height=2, **kwargs).args[0]
    assert torch.equal(result, images[:, top:top + 2, left:left + 2, :])
    assert result.is_contiguous()
    assert result.untyped_storage().data_ptr() != images.untyped_storage().data_ptr()


@pytest.mark.parametrize("node, kwargs", [
    (CenterCropImagesNode, {}),
    (RandomCropImagesNode, {"seed": 42}),
])
def test_oversized_crop_keeps_available_pixels(node, kwargs):
    image = torch.full((1, 3, 5, 3), 0.5, dtype=torch.float16)
    result = node.execute(image, width=6, height=4, **kwargs).args[0]
    assert result.dtype == image.dtype
    assert torch.equal(result, image)


def test_random_crop_does_not_reseed_numpy():
    state = np.random.get_state()
    try:
        RandomCropImagesNode.execute(torch.zeros(1, 5, 5, 3), width=3, height=3, seed=42)
        np.testing.assert_equal(np.random.get_state(), state)
    finally:
        np.random.set_state(state)
