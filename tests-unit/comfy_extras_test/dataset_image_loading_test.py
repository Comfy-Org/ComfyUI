import pytest
import torch
from PIL import Image, ExifTags

import folder_paths
from comfy_extras.nodes_dataset import LoadImageDataSetFromFolderNode, LoadImageTextDataSetFromFolderNode


@pytest.mark.parametrize("loader", [LoadImageDataSetFromFolderNode, LoadImageTextDataSetFromFolderNode])
def test_dataset_applies_exif_orientation(loader, tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    folder = tmp_path / "photos"
    folder.mkdir()
    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6  # Rotate 90 degrees clockwise.
    image.save(folder / "portrait.png", exif=exif)

    images = loader.execute("photos").args[0]

    assert images[0].shape == (1, 2, 1, 3)
    assert torch.equal(images[0][0, :, 0, 0], torch.tensor([1.0, 0.0]))
