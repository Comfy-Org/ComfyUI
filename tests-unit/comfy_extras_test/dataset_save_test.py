import pytest
import torch
from PIL import Image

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


def test_legacy_caption_only_used_for_unambiguous_images(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    folder = tmp_path / "dataset.png" / "2_examples"
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(folder / "cat.png_00000.png")
    (folder / "cat.txt_00000.txt").write_text("legacy")

    def load_captions():
        return nodes_dataset.LoadImageTextDataSetFromFolderNode.execute("dataset.png").result[1]

    assert load_captions() == ["legacy", "legacy"]
    (folder / "cat.png_00000.txt").write_text("current")
    assert load_captions() == ["current", "current"]


def test_skip_ambiguous_legacy_captions(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    for name in ("cat.png_00000.png", "cat.txt_00000.jpg", "dog.png.txt_00000.png", "dog.txt.png_00000.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    (tmp_path / "cat.txt_00000.txt").write_text("cat")
    (tmp_path / "dog.txt.txt_00000.txt").write_text("ambiguous")

    _, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute(".").result
    assert sorted(captions) == ["", "", "", "cat"]


def test_uppercase_png_in_another_stem_does_not_claim_legacy_caption(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    Image.new("RGB", (8, 8), "black").save(tmp_path / "cat.png_00000.png")
    Image.new("RGB", (8, 8), "white").save(tmp_path / "cat.PNG_00000.jpg")
    (tmp_path / "cat.txt_00000.txt").write_text("legacy")

    images, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute(".").result
    assert sorted((image.mean().item(), caption) for image, caption in zip(images, captions)) == [
        (0.0, "legacy"),
        (1.0, ""),
    ]


@pytest.mark.parametrize("jpg_caption", ["", "jpg"])
def test_png_and_jpg_with_the_same_stem_keep_separate_captions(tmp_path, monkeypatch, jpg_caption):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    Image.new("RGB", (8, 8), "black").save(tmp_path / "cat.png_00000.png")
    Image.new("RGB", (8, 8), "white").save(tmp_path / "cat.png_00000.jpg")
    (tmp_path / "cat.txt_00000.txt").write_text("png")
    if jpg_caption:
        (tmp_path / "cat.png_00000.txt").write_text(jpg_caption)

    images, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute(".").result
    assert sorted((image.mean().item(), caption) for image, caption in zip(images, captions)) == [
        (0.0, "png"),
        (1.0, jpg_caption),
    ]


def test_legacy_caption_matching_follows_filesystem_case_sensitivity(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    for name, color in [("cat.png_00000.png", "black"), ("CAT.txt_00000.jpg", "white")]:
        Image.new("RGB", (8, 8), color).save(tmp_path / name)
    (tmp_path / "cat.txt_00000.txt").write_text("legacy")

    images, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute(".").result
    owner = 1 if (tmp_path / "CAT.txt_00000.txt").exists() else 0
    assert [(image.mean().item(), caption) for image, caption in zip(images, captions) if caption] == [
        (float(owner), "legacy")
    ]


@pytest.mark.parametrize("hardlink", [False, True])
def test_distinct_legacy_caption_names_can_share_contents(tmp_path, monkeypatch, hardlink):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    for name in ("cat.png_00000.png", "dog.png_00000.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    cat = tmp_path / "cat.txt_00000.txt"
    dog = tmp_path / "dog.txt_00000.txt"
    cat.write_text("shared")
    if hardlink:
        dog.hardlink_to(cat)
    else:
        dog.write_text("shared")

    _, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute(".").result
    assert captions == ["shared", "shared"]


def test_case_distinct_hardlinks_keep_separate_caption_names(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    cat = tmp_path / "cat.txt_00000.txt"
    cat.write_text("shared")
    other = tmp_path / "CAT.txt_00000.txt"
    if other.exists():
        pytest.skip("Requires a case-sensitive filesystem")
    other.hardlink_to(cat)
    for name in ("cat.png_00000.png", "CAT.txt_00000.jpg"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)

    _, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute(".").result
    assert captions == ["shared", "shared"]


def test_inaccessible_caption_does_not_interrupt_legacy_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(nodes_dataset.folder_paths, "input_directory", str(tmp_path))
    for name in ("cat.png_00000.png", "dog.jpg"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    (tmp_path / "cat.txt_00000.txt").write_text("legacy")
    try:
        (tmp_path / "dog.txt").symlink_to("dog.txt")
    except OSError:
        pytest.skip("Cannot create symlinks on this system")

    _, captions = nodes_dataset.LoadImageTextDataSetFromFolderNode.execute(".").result
    assert sorted(captions) == ["", "legacy"]
