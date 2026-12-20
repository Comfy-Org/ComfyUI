import torch

from comfy_extras import nodes_dataset


def test_save_captions_preserves_image_stem(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "output_directory", str(tmp_path))
    image = torch.zeros(1, 8, 8, 3)
    for prefix, caption in [("cat.txt", "first"), ("cat.png", "second")]:
        nodes_dataset.SaveImageTextDataSetToFolderNode.execute(
            [image], ["dataset"], [prefix], ["overwrite"], [caption]
        )

    folder = tmp_path / "dataset"
    assert (folder / "cat.txt_00000.txt").read_text() == "first"
    assert (folder / "cat.png_00000.txt").read_text() == "second"
