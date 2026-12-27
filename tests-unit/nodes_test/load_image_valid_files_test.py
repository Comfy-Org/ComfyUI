"""Exercise real image decoding, annotated paths and content hashing on CPU."""

import hashlib

import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args

if not (
    torch.cuda.is_available()
    or torch.backends.mps.is_available()
    or (hasattr(torch, "xpu") and torch.xpu.is_available())
):
    args.cpu = True

import folder_paths  # noqa: E402
from nodes import LoadImage  # noqa: E402


@pytest.fixture
def input_directory(tmp_path):
    """Point the input directory at a temporary folder and restore it after the test."""
    original = folder_paths.get_input_directory()
    folder_paths.set_input_directory(str(tmp_path))
    try:
        yield tmp_path
    finally:
        folder_paths.set_input_directory(original)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("spaced_name", [False, True])
def test_real_png_pixels_mask_hash_and_replacement(input_directory, mode, annotated, spaced_name):
    """Real PNG decode: pixels, mask inversion, cache hash and same-file replacement."""
    name = " image with spaces.png " if spaced_name else "image.png"
    path = input_directory / name
    rgb = np.array(
        [[[0, 64, 255], [255, 0, 32], [20, 40, 60]],
         [[255, 255, 255], [100, 150, 200], [7, 11, 13]]],
        dtype=np.uint8,
    )
    alpha = np.array([[0, 128, 255], [255, 64, 192]], dtype=np.uint8)
    pixels = rgb if mode == "RGB" else np.concatenate((rgb, alpha[..., None]), axis=-1)
    Image.fromarray(pixels).save(path, format="PNG")
    selection = name + " [input]" if annotated else name

    assert LoadImage.VALIDATE_INPUTS(selection) is True
    first_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    assert LoadImage.IS_CHANGED(selection) == first_hash
    images, mask = LoadImage().load_image(selection)
    assert images.device.type == mask.device.type == "cpu"
    assert images.dtype == mask.dtype == torch.float32
    assert images.shape == (1, 2, 3, 3)
    torch.testing.assert_close(images[0], torch.from_numpy(rgb.astype(np.float32) / 255), rtol=0, atol=1e-7)
    if mode == "RGBA":
        assert mask.shape == (1, 2, 3)
        expected_mask = 1 - torch.from_numpy(alpha.astype(np.float32) / 255)
        torch.testing.assert_close(mask[0], expected_mask, rtol=0, atol=1e-7)
    else:
        assert mask.shape == (1, 64, 64)
        assert torch.count_nonzero(mask).item() == 0

    # Replace the same real filename: the cache key and loaded pixels must change.
    changed = pixels.copy()
    changed[0, 0, 0] = 173
    Image.fromarray(changed).save(path, format="PNG")
    second_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    assert second_hash != first_hash
    assert LoadImage.IS_CHANGED(selection) == second_hash
    replacement, _ = LoadImage().load_image(selection)
    assert replacement[0, 0, 0, 0].item() == pytest.approx(173 / 255, abs=1e-7)
