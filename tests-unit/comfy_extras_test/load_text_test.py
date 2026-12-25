import os
from codecs import BOM_UTF8

import pytest

import folder_paths
from comfy_extras.nodes_text import LoadTextNode


@pytest.fixture
def input_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    return tmp_path


def test_picker_lists_text_files_in_input_and_subfolders(input_dir):
    (input_dir / "prompt.txt").touch()
    (input_dir / "notes").mkdir()
    (input_dir / "notes" / "translation.TXT").touch()
    (input_dir / "photo.png").touch()
    (input_dir / "folder.txt").mkdir()

    schema = LoadTextNode.define_schema()
    assert schema.node_id == "LoadText"
    (file_input,) = schema.inputs
    assert file_input.id == "file"
    assert file_input.options == ["notes/translation.TXT", "prompt.txt"]


@pytest.mark.parametrize("filename", ["missing.txt", "notes.md"])
def test_unavailable_text_file(input_dir, filename):
    (input_dir / "notes.md").write_text("notes", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid input text file"):
        LoadTextNode.execute(file=filename)


@pytest.mark.parametrize(("signature", "text"), [
    (b"", ""),
    (b"", "  안녕하세요\r\n\r\n\tCafé\n마지막 줄  \n"),
    (BOM_UTF8, "é\r\n"),
])
def test_reads_the_entire_utf8_file(input_dir, signature, text):
    (input_dir / "notes").mkdir()
    (input_dir / "notes" / "prompt.txt").write_bytes(signature + text.encode("utf-8"))

    assert LoadTextNode.execute(file="notes/prompt.txt").result == (text,)


def test_editing_a_selected_file_invalidates_its_cached_output(input_dir):
    path = input_dir / "prompt.txt"
    path.write_bytes(b"first")
    before = LoadTextNode.fingerprint_inputs(file=path.name)
    assert LoadTextNode.fingerprint_inputs(file=path.name) == before

    stat = path.stat()
    path.write_bytes(b"other")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert LoadTextNode.fingerprint_inputs(file=path.name) != before
    assert LoadTextNode.execute(file=path.name).result == ("other",)
