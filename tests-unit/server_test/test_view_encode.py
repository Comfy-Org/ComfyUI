"""/view re-encodes images for previews and for the mask editor; that must not stop the server from answering."""
import asyncio
import threading
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from comfy.cli_args import args

args.cpu = True
import server  # noqa: E402

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client(tmp_path):
    Image.new("RGBA", (8, 6), (255, 0, 0, 128)).save(tmp_path / "rgba.png")
    Image.new("RGB", (8, 6), (255, 0, 0)).save(tmp_path / "rgb.png")
    prompt_server = server.PromptServer(None, MagicMock(enabled=False))
    app = web.Application()
    app.add_routes([r for r in prompt_server.routes if isinstance(r, web.RouteDef) and r.path in ("/view", "/prompt")])
    with patch("folder_paths.get_output_directory", return_value=str(tmp_path)):
        async with TestClient(TestServer(app)) as test_client:
            yield test_client


@pytest.mark.parametrize("name,query,image_format,mode,pixel", [
    ("rgba.png", "channel=rgb", "PNG", "RGB", (255, 0, 0)),
    ("rgb.png", "channel=rgb", "PNG", "RGB", (255, 0, 0)),
    ("rgba.png", "channel=a", "PNG", "RGBA", (0, 0, 0, 128)),
    ("rgb.png", "channel=a", "PNG", "RGBA", (0, 0, 0, 255)),
    ("rgba.png", "preview=webp;90", "WEBP", "RGBA", None),
    ("rgba.png", "preview=jpeg;90", "JPEG", "RGB", None),
    ("rgba.png", "preview=jpeg;90&channel=a", "WEBP", "RGBA", None),
    ("rgba.png", "preview=webp;90&channel=rgb", "WEBP", "RGB", None),
])
async def test_view_encoding(client, name, query, image_format, mode, pixel):
    resp = await client.get(f"/view?filename={name}&{query}")
    assert resp.status == 200
    assert resp.content_type == f"image/{image_format.lower()}"
    image = Image.open(BytesIO(await resp.read()))
    assert (image.format, image.mode, image.size) == (image_format, mode, (8, 6))
    if pixel is not None:
        assert image.getpixel((0, 0)) == pixel


@pytest.mark.parametrize("query", ["channel=rgb", "channel=a", "preview=webp"])
async def test_server_answers_while_an_image_is_encoded(client, query):
    encoding, finish = threading.Event(), threading.Event()
    real_save = Image.Image.save

    def slow_save(*args, **kwargs):
        encoding.set()
        finish.wait(5)
        return real_save(*args, **kwargs)

    with patch.object(Image.Image, "save", slow_save):
        view = asyncio.create_task(client.get(f"/view?filename=rgba.png&{query}"))
        await asyncio.to_thread(encoding.wait, 5)
        resp = await client.get("/prompt")
        assert resp.status == 200
        assert not view.done()
        finish.set()
        assert (await view).status == 200
