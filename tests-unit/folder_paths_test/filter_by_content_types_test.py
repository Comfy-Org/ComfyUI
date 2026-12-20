import pytest
import os
import tempfile
from folder_paths import filter_files_content_types, extension_mimetypes_cache
from unittest.mock import patch




@pytest.fixture(scope="module")
def file_extensions():
    return {
        'image': ['gif', 'heif', 'ico', 'jpeg', 'jpg', 'png', 'pnm', 'ppm', 'svg', 'tiff', 'webp', 'xbm', 'xpm'],
        'audio': ['aif', 'aifc', 'aiff', 'au', 'flac', 'm4a', 'mp2', 'mp3', 'ogg', 'snd', 'wav'],
        'video': ['avi', 'm4v', 'mkv', 'mov', 'mp4', 'mpeg', 'mpg', 'ogv', 'qt', 'webm', 'wmv'],
        'model': ['gltf', 'glb', 'obj', 'fbx', 'stl']
    }


@pytest.fixture(scope="module")
def mock_dir(file_extensions):
    with tempfile.TemporaryDirectory() as directory:
        for content_type, extensions in file_extensions.items():
            for extension in extensions:
                with open(f"{directory}/sample_{content_type}.{extension}", "w") as f:
                    f.write(f"Sample {content_type} file in {extension} format")
        yield directory


@pytest.fixture
def patched_mimetype_cache(file_extensions):
    # Mock model file extensions since they may not be in the test-runner system's mimetype cache
    new_cache = extension_mimetypes_cache.copy()
    for extension in file_extensions["model"]:
        new_cache[extension] = "model"

    with patch("folder_paths.extension_mimetypes_cache", new_cache):
        yield


def test_categorizes_all_correctly(mock_dir, file_extensions, patched_mimetype_cache):
    files = os.listdir(mock_dir)
    for content_type, extensions in file_extensions.items():
        filtered_files = filter_files_content_types(files, [content_type])
        for extension in extensions:
            assert f"sample_{content_type}.{extension}" in filtered_files


def test_categorizes_all_uniquely(mock_dir, file_extensions, patched_mimetype_cache):
    files = os.listdir(mock_dir)
    for content_type, extensions in file_extensions.items():
        filtered_files = filter_files_content_types(files, [content_type])
        assert len(filtered_files) == len(extensions)


def test_handles_bad_extensions():
    files = ["file1.txt", "file2.py", "file3.example", "file4.pdf", "file5.ini", "file6.doc", "file7.md"]
    assert filter_files_content_types(files, ["image", "audio", "video"]) == []


def test_handles_no_extension():
    files = ["file1", "file2", "file3", "file4", "file5", "file6", "file7"]
    assert filter_files_content_types(files, ["image", "audio", "video"]) == []


def test_extensionless_names_do_not_match_cached_extensions():
    assert filter_files_content_types(["fbx", "webp"], ["model", "image"]) == []


def test_compressed_files_do_not_share_a_media_type():
    with patch("folder_paths.extension_mimetypes_cache", {}):
        files = ["photo.png.gz", "music.wav.gz", "notes.txt.gz"]
        assert filter_files_content_types(files, ["image"]) == ["photo.png.gz"]
        assert filter_files_content_types(files, ["audio"]) == ["music.wav.gz"]


def test_handles_no_files():
    files = []
    assert filter_files_content_types(files, ["image", "audio", "video"]) == []



def test_exr_is_listed_as_an_image_once_registered():
    # LoadImage decodes EXR through PyAV, so registering .exr makes it selectable.
    from utils.mime_types import init_mime_types

    init_mime_types()
    with patch("folder_paths.extension_mimetypes_cache", extension_mimetypes_cache.copy()):
        assert filter_files_content_types(["a.exr", "b.png"], ["image"]) == ["a.exr", "b.png"]
