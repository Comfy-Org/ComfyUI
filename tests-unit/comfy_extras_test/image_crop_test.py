import os

import torch
from PIL import Image

import folder_paths
from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import nodes  # noqa: E402
from comfy_extras import nodes_images  # noqa: E402


def test_crop_previews_both_the_crop_and_the_first_input_image(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(nodes_images, "nodes", nodes)
    image = torch.cat([torch.zeros(1, 48, 80, 3), torch.ones(1, 48, 80, 3)])

    output = nodes_images.ImageCropV2.execute(image, {"x": 10, "y": 5, "width": 20, "height": 16})

    assert torch.equal(output.args[0], image[:, 5:21, 10:30, :])
    assert [entry["type"] for entry in output.ui["images"]] == ["temp", "temp"]
    assert output.ui["animated"] == (False,)
    [entry] = output.ui["input_images"]
    assert entry["type"] == "temp"
    with Image.open(os.path.join(str(tmp_path), entry["subfolder"], entry["filename"])) as saved:
        assert saved.size == (80, 48)
        assert saved.getpixel((0, 0)) == (0, 0, 0)
