import torch

from comfy_extras import nodes_dataset


def test_dataset_captions_round_trip_with_extensions_in_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "output_directory", str(tmp_path))
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    for prefix, caption, value in [("cat.txt", "first", 0.0), ("cat.png", "second", 1.0)]:
        image = torch.full((1, 8, 8, 3), value)
        nodes_dataset.SaveImageTextDataSetToFolderNode.execute(
            [image], ["dataset"], [prefix], ["overwrite"], [caption]
        )

    folder = tmp_path / "dataset"
    assert (folder / "cat.txt_00000.txt").read_text() == "first"
    assert (folder / "cat.png_00000.txt").read_text() == "second"

    images, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute("dataset").result
    assert sorted((image.mean().item(), caption) for image, caption in zip(images, captions)) == [
        (0.0, "first"),
        (1.0, "second"),
    ]
