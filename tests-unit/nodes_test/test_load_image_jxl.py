import sys

import numpy as np
import pytest
import torch
from PIL import Image

import folder_paths
from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from nodes import LoadImage, LoadImageMask
from utils.mime_types import init_mime_types


@pytest.fixture
def input_dir(tmp_path, monkeypatch):
    init_mime_types()
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    return tmp_path


def test_jxl_requires_plugin_for_selection_and_validation(input_dir, monkeypatch):
    monkeypatch.setitem(sys.modules, "pillow_jxl", None)
    (input_dir / "sample.JXL").touch()
    (input_dir / "other.png").touch()
    assert LoadImage.INPUT_TYPES()["required"]["image"][0] == ["other.png"]
    assert LoadImage.VALIDATE_INPUTS("other.png") is True
    assert "pillow-jxl-plugin" in LoadImage.VALIDATE_INPUTS("sample.JXL [input]")
    with pytest.raises(RuntimeError, match="pillow-jxl-plugin"):
        LoadImage().load_image("sample.JXL")


@pytest.mark.parametrize("channels", [3, 4])
def test_load_lossless_jxl(input_dir, channels):
    pytest.importorskip("pillow_jxl")
    pixels = np.arange(8 * 8 * channels, dtype=np.uint8).reshape(8, 8, channels)
    Image.fromarray(pixels).save(input_dir / "sample.JXL", format="JXL", lossless=True)

    assert "sample.JXL" in LoadImage.INPUT_TYPES()["required"]["image"][0]
    assert LoadImage.VALIDATE_INPUTS("sample.JXL [input]") is True
    image, mask = LoadImage().load_image("sample.JXL [input]")
    torch.testing.assert_close(image.cpu(), torch.from_numpy(pixels[None, ..., :3]).float() / 255)
    if channels == 4:
        torch.testing.assert_close(mask.cpu(), 1 - torch.from_numpy(pixels[None, ..., 3]).float() / 255)
        torch.testing.assert_close(LoadImageMask().load_image_mask("sample.JXL", "alpha")[0], mask)
    else:
        assert mask.shape == (1, 64, 64)
        assert not mask.any()
