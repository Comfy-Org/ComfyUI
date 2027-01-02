"""Previews for model filenames that carry glob metacharacters (issue #18543).

``get_model_previews`` selected the companion image with an unescaped glob,
so a bracketed tag in the name - ``model [v1].safetensors`` - was read as a
character class: the bracket made the model's own companion invisible, and
made another file match instead (``model v.safetensors`` for the class
``[v1]``), whose metadata was then read as this model's.
"""
import base64
import json
import struct

import pytest
from aiohttp import web
from PIL import Image
from unittest.mock import patch
from app.model_manager import ModelFileManager


def _write_safetensors(path, metadata=None):
    """A minimal but structurally valid safetensors file: the 8-byte header
    length, then the header JSON (an empty model, an optional metadata map)."""
    header = json.dumps({"__metadata__": metadata or {}}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header)


@pytest.fixture
def model_manager():
    return ModelFileManager()


@pytest.fixture
def app(model_manager):
    app = web.Application()
    routes = web.RouteTableDef()
    model_manager.add_routes(routes)
    app.add_routes(routes)
    return app


def test_get_model_previews_matches_the_bracketed_companion(tmp_path):
    """Unit level, no HTTP: the escaped glob finds exactly this model's image."""
    img = Image.new('RGB', (8, 8), color=(0, 255, 0))
    img.save(tmp_path / "model [v1].png", format='PNG')
    _write_safetensors(tmp_path / "model [v1].safetensors")

    previews = ModelFileManager().get_model_previews(
        str(tmp_path / "model [v1].safetensors")
    )

    assert previews == [str(tmp_path / "model [v1].png")]


def test_get_model_previews_does_not_adopt_another_models_file(tmp_path):
    """The wrong-file side of the same bug: the character class ``[v1]`` used
    to match ``model v.safetensors``, so its EMBEDDED cover image was read as
    this model's (and served under this model's name)."""
    cover = base64.b64encode(b"not this model's image").decode("ascii")
    _write_safetensors(tmp_path / "model [v1].safetensors")
    _write_safetensors(tmp_path / "model v.safetensors", metadata={"ssmd_cover_images": json.dumps([cover])})
    img = Image.new('RGB', (8, 8), color=(255, 0, 0))
    img.save(tmp_path / "model v.png", format='PNG')

    previews = ModelFileManager().get_model_previews(
        str(tmp_path / "model [v1].safetensors")
    )

    assert previews == [], "the other file's embedded cover image must not be adopted"


@pytest.mark.asyncio
async def test_a_bracketed_filename_gets_its_companion_preview(aiohttp_client, app, tmp_path):
    """End to end through the route: the bracketed model serves its own
    companion image (percent-encoded path, as a browser sends it)."""
    img = Image.new('RGB', (16, 16), color=(255, 0, 128))
    img.save(tmp_path / "model [v1].png", format='PNG')
    _write_safetensors(tmp_path / "model [v1].safetensors")

    with patch('folder_paths.folder_names_and_paths', {
        'test_folder': ([str(tmp_path)], None)
    }):
        client = await aiohttp_client(app)
        response = await client.get(
            '/experiment/models/preview/test_folder/0/model%20%5Bv1%5D.safetensors'
        )

        assert response.status == 200
        assert response.content_type == 'image/webp'
