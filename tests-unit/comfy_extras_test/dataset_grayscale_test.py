import pytest
import torch
from PIL import Image

from comfy_extras.nodes_dataset import pil_to_tensor, save_images_to_folder, tensor_to_pil


@pytest.mark.parametrize("channels, mode", [(1, "L"), (3, "RGB"), (4, "RGBA")])
def test_dataset_image_round_trip(channels, mode, tmp_path):
    image = torch.arange(6 * channels).reshape(1, 2, 3, channels).float() / 255
    converted = tensor_to_pil(image)
    assert converted.mode == mode
    assert torch.equal(pil_to_tensor(converted), image)

    [filename] = save_images_to_folder([image], str(tmp_path))
    with Image.open(tmp_path / filename) as saved:
        assert saved.mode == mode
        assert torch.equal(pil_to_tensor(saved), image)


def test_save_channel_first_grayscale_image(tmp_path):
    image = torch.full((1, 6, 8), 0.5)
    [filename] = save_images_to_folder([image], str(tmp_path))
    with Image.open(tmp_path / filename) as saved:
        assert saved.mode == "L"
        assert saved.size == (8, 6)
        assert saved.getpixel((0, 0)) == 127
