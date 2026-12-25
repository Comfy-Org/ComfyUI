import base64
import io
import sys
from itertools import product
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
from yarl import URL

import folder_paths
from comfy.cli_args import args
from utils.mime_types import init_mime_types


JXL = base64.b64decode(
    "AAAADEpYTCANCocKAAAAFGZ0eXBqeGwgAAAAAGp4bCAAAAASanhscAAAAAD/CgAQEAk"
    "AAAAcanhscIAAAAEIAAEAKABLGIsVwklBTn8A"
)
ORIGINAL = {
    "filename": "sample #1.JXL",
    "type": "output",
    "subfolder": "nested & folder",
}
PREVIEW = dict(ORIGINAL, preview="webp;70", prefer_original="jxl")


@pytest_asyncio.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(args, "cpu", True)
    monkeypatch.setattr(args, "front_end_root", str(tmp_path))
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path))
    import server

    init_mime_types()
    nested = tmp_path / ORIGINAL["subfolder"]
    nested.mkdir()
    (nested / ORIGINAL["filename"]).write_bytes(JXL)
    Image.new("RGB", (2, 3), "red").save(nested / "sample.png")
    (nested / "truncated.jxl").write_bytes(JXL[:32])
    (nested / "corrupt.jxl").write_bytes(b"not a JPEG XL")
    prompt_server = server.PromptServer(None, MagicMock(enabled=False))
    route = next(route for route in prompt_server.routes if route.path == "/view")
    prompt_server.app.router.add_get("/api/view", route.handler)
    async with TestClient(TestServer(prompt_server.app)) as client:
        yield client


async def assert_original(client, response, expected=ORIGINAL, data=JXL):
    assert response.status == 302
    assert response.headers["Vary"] == "Accept"
    assert response.headers["Cache-Control"] == "no-store"
    destination = URL(response.headers["Location"])
    assert destination.path == "/api/view"
    assert dict(destination.query) == expected
    async with client.get(destination, allow_redirects=False) as original:
        assert original.status == 200
        assert original.content_type == "image/jxl"
        assert await original.read() == data


# Effective wildcard policy and separate wire encodings. The model consumes
# policy values, not the parser's inputs or implementation.
WILDCARDS = [
    ("unspecified", True, []),
    ("reject-all", False, ["*/*;q=0"]),
    ("reject-images", False, ["*/*", "image/*;q=0"]),
    ("allow-images", True, ["*/*;q=0", "image/*"]),
]


def expected_preview(native, webp, wildcard_allows, codec, valid):
    if native is True:
        return 302
    webp_allowed = wildcard_allows if webp is None else webp
    native_allowed = wildcard_allows if native is None else native
    if webp_allowed and codec:
        return 200 if valid else 422
    if webp_allowed and native_allowed:
        return 302
    return 406


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native,webp,wildcards,codec,valid",
    [
        pytest.param(native, webp, wildcards, codec, valid, id=f"jxl={native}-webp={webp}-{wildcards[0]}-codec={codec}-valid={valid}")
        for native, webp, wildcards, codec, valid in product(
            [None, False, True], [None, False, True], WILDCARDS, [False, True], [False, True]
        )
    ],
)
async def test_negotiated_preview_model(client, monkeypatch, native, webp, wildcards, codec, valid):
    if codec:
        pytest.importorskip("pillow_jxl")
    else:
        monkeypatch.setitem(sys.modules, "pillow_jxl", None)
    _, wildcard_allows, ranges = wildcards
    ranges = list(ranges)
    if native is not None:
        ranges.append("image/jxl;q=0.35" if native else "image/jxl;q=0")
    if webp is not None:
        ranges.append("image/webp;q=1" if webp else "image/webp;q=0")
    accepted = [[("Accept", ",".join(ranges))]] if ranges else [[]]
    if len(ranges) > 1:
        accepted.extend([
            [("Accept", value) for value in ranges],
            [("Accept", value) for value in reversed(ranges)],
        ])
    raw = ORIGINAL if valid else dict(ORIGINAL, filename="truncated.jxl")
    data = JXL if valid else JXL[:32]
    params = dict(PREVIEW, filename=raw["filename"])
    status = expected_preview(native, webp, wildcard_allows, codec, valid)
    for headers in accepted:
        async with client.get("/api/view", params=params, headers=headers, allow_redirects=False) as response:
            assert response.status == status
            assert response.headers["Vary"] == "Accept"
            if status == 302:
                await assert_original(client, response, raw, data)
            elif status == 200:
                assert response.content_type == "image/webp"
                with Image.open(io.BytesIO(await response.read())) as preview:
                    assert preview.format == "WEBP"
                    assert preview.size == (1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [
    "image/jxl,image/webp",
    "IMAGE/JXL; Q = 0.35, image/webp;q=1",
    "image/jxl;q=.8",
])
async def test_native_accept_bypasses_decoder(client, monkeypatch, accept):
    import node_helpers

    require_jxl = MagicMock(side_effect=AssertionError("unexpected decoder request"))
    monkeypatch.setattr(node_helpers, "require_jxl", require_jxl)
    async with client.get("/api/view", params=PREVIEW, headers={"Accept": accept}, allow_redirects=False) as response:
        await assert_original(client, response)
    require_jxl.assert_not_called()


@pytest.mark.asyncio
async def test_malformed_accept_quality_does_not_enable_native_preview(client):
    pytest.importorskip("pillow_jxl")
    async with client.get("/api/view", params=PREVIEW, headers={"Accept": "image/jxl;q=bad,image/webp"}, allow_redirects=False) as response:
        assert response.status == 200
        assert response.content_type == "image/webp"
        assert response.headers["Vary"] == "Accept"
        with Image.open(io.BytesIO(await response.read())) as preview:
            assert preview.format == "WEBP"
            assert preview.size == (1, 1)


@pytest.mark.asyncio
async def test_explicit_jxl_webp_preview_ignores_accept(client):
    pytest.importorskip("pillow_jxl")
    async with client.get("/api/view", params=dict(ORIGINAL, preview="webp"), headers={"Accept": "image/jxl"}, allow_redirects=False) as response:
        assert response.status == 200
        assert response.content_type == "image/webp"
        assert "Vary" not in response.headers


@pytest.mark.asyncio
async def test_explicit_jxl_webp_preview_without_decoder_is_unsupported(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "pillow_jxl", None)
    async with client.get("/api/view", params=dict(ORIGINAL, preview="webp"), allow_redirects=False) as response:
        assert response.status == 415
        assert "pillow-jxl-plugin" in await response.text()


@pytest.mark.asyncio
async def test_png_preview_ignores_jxl_negotiation(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "pillow_jxl", None)
    params = dict(PREVIEW, filename="sample.png", preview="jpeg;70")
    async with client.get("/api/view", params=params, headers={"Accept": "image/jxl"}, allow_redirects=False) as response:
        assert response.status == 200
        assert response.content_type == "image/jpeg"
        assert "Vary" not in response.headers
        with Image.open(io.BytesIO(await response.read())) as preview:
            assert preview.size == (2, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("name, data", [("truncated.jxl", JXL[:32]), ("corrupt.jxl", b"not a JPEG XL")])
async def test_invalid_jxl_preview_does_not_change_original_download(client, name, data):
    pytest.importorskip("pillow_jxl")
    async with client.get("/api/view", params=dict(PREVIEW, filename=name), headers={"Accept": "image/webp"}, allow_redirects=False) as response:
        assert response.status == 422
        assert response.headers["Vary"] == "Accept"
    async with client.get("/api/view", params=dict(ORIGINAL, filename=name)) as response:
        assert response.status == 200
        assert response.content_type == "image/jxl"
        assert await response.read() == data
