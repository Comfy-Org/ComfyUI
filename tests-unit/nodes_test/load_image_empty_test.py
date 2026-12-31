"""Tests for LoadImage handling of an empty (unset) file selection."""

import sys

import pytest
import torch

from comfy.cli_args import args as cli_args

_HAS_ACCELERATOR = (
    torch.cuda.is_available()
    or torch.backends.mps.is_available()
    or (hasattr(torch, "xpu") and torch.xpu.is_available())
)

if not _HAS_ACCELERATOR:
    cli_args.cpu = True

import folder_paths  # noqa: E402
from nodes import LoadImage, _LOADIMAGE_NO_SELECTION_MSG  # noqa: E402

EMPTY_SELECTIONS = ["", " ", "\t"]


class TestLoadImageEmptySelection:
    @pytest.mark.parametrize("image", EMPTY_SELECTIONS)
    def test_validate_inputs_reports_actionable_message(self, image):
        result = LoadImage.VALIDATE_INPUTS(image)
        assert result == _LOADIMAGE_NO_SELECTION_MSG

    @pytest.mark.parametrize("image", EMPTY_SELECTIONS)
    def test_is_changed_is_safe(self, image):
        assert LoadImage.IS_CHANGED(image) == ""

    @pytest.mark.parametrize("image", EMPTY_SELECTIONS)
    def test_load_image_raises_actionable_error(self, image):
        with pytest.raises(ValueError, match="no image file selected"):
            LoadImage().load_image(image)

    def test_validate_inputs_still_rejects_missing_file(self):
        result = LoadImage.VALIDATE_INPUTS("definitely_not_a_real_file.png")
        assert result.startswith("Invalid image file")


class TestLoadImageWhitespaceOnlyFilename:
    """A whitespace-only name is legal on some filesystems: keep it when the file exists."""

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows strips trailing spaces from file names")
    def test_existing_whitespace_only_file_passes_validation(self, tmp_path, monkeypatch):
        blank = tmp_path / " "
        blank.write_bytes(b"not really an image")
        monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))
        assert LoadImage.VALIDATE_INPUTS(" ") is True
        assert LoadImage.IS_CHANGED(" ") != ""

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows strips trailing spaces from file names")
    def test_whitespace_only_directory_is_not_a_selection(self, tmp_path, monkeypatch):
        (tmp_path / " ").mkdir()
        monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))
        assert LoadImage.VALIDATE_INPUTS(" ") == _LOADIMAGE_NO_SELECTION_MSG
        assert LoadImage.IS_CHANGED(" ") == ""

    def test_missing_whitespace_only_name_still_reports_no_selection(self, tmp_path, monkeypatch):
        monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))
        assert LoadImage.VALIDATE_INPUTS(" ") == _LOADIMAGE_NO_SELECTION_MSG
        assert LoadImage.IS_CHANGED(" ") == ""
