from pathlib import Path
from unittest.mock import MagicMock

import pytest
from aiohttp import web

from app.extension_content import (
    ExtensionContentManifest,
    ExtensionContentIndex,
    IMMUTABLE_PRIVATE_CACHE,
    REFUSAL_CACHE,
    content_scoped_extension_handler,
    content_scoped_pack,
    extension_content_revision,
    parse_content_scoped_pack,
)
from middleware.cache_middleware import cache_control


def write(root: Path, relative: str, body: str) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body)


@pytest.mark.asyncio
async def test_extension_manifest_defaults_to_legacy_paths(aiohttp_client, tmp_path, monkeypatch):
    from comfy.cli_args import args

    monkeypatch.setattr(args, "cpu", True)
    import server

    root = tmp_path / "pack"
    write(root, "main.js", "import './nested/extra.js'")
    write(root, "nested/extra.js", "export {}")
    monkeypatch.setattr(server.nodes, "EXTENSION_WEB_DIRS", {"test pack": str(root)})
    monkeypatch.setattr(args, "front_end_root", str(tmp_path))
    prompt_server = server.PromptServer(None, MagicMock(enabled=False))
    prompt_server.add_routes()
    client = await aiohttp_client(prompt_server.app)

    legacy = await client.get("/api/extensions")
    assert legacy.status == 200
    assert legacy.headers["Vary"] == "Accept"
    assert set(await legacy.json()) == {
        "/extensions/test%20pack/main.js",
        "/extensions/test%20pack/nested/extra.js",
    }

    scoped = await client.get(
        "/api/extensions", headers={"Accept": "application/json; extensions=content-scoped-v1"}
    )
    assert scoped.status == 200
    assert scoped.headers["Vary"] == "Accept"
    prefix = "/extensions/" + content_scoped_pack("test pack", extension_content_revision(root))
    assert set(await scoped.json()) == {prefix + "/main.js", prefix + "/nested/extra.js"}


def test_revision_is_deterministic_and_covers_the_whole_pack(tmp_path):
    write(tmp_path, "main.js", "import './nested/module.js'")
    write(tmp_path, "nested/module.js", "export const value = 1")
    write(tmp_path, "styles/panel.css", "body { color: red }")
    original = extension_content_revision(tmp_path)

    assert extension_content_revision(tmp_path) == original
    write(tmp_path, "styles/panel.css", "body { color: tan }")
    assert extension_content_revision(tmp_path) != original


def test_revision_matches_cross_server_contract_vector(tmp_path):
    write(tmp_path, "main.js", "import './nested/module.js'")
    write(tmp_path, "nested/module.js", "export const value = 1")

    assert extension_content_revision(tmp_path) == "c481f41d1f3df96fe71a0421774b13a3"


@pytest.mark.parametrize("relative", ["new.json", "nested/new.wasm", "image.png"])
def test_revision_changes_when_a_served_file_is_added(tmp_path, relative):
    write(tmp_path, "main.js", "export {}")
    original = extension_content_revision(tmp_path)
    write(tmp_path, relative, "asset")
    assert extension_content_revision(tmp_path) != original


def test_content_scope_reserves_raw_at_while_encoding_pack_names():
    revision = "a" * 32
    segment = content_scoped_pack("author@pack name", revision)
    assert segment == f"author%40pack%20name@v1-{revision}"
    # aiohttp exposes a decoded match segment to the handler.
    assert parse_content_scoped_pack(f"author@pack name@v1-{revision}") == (
        "author@pack name",
        revision,
    )


def test_revision_refuses_symlink_escape(tmp_path):
    root = tmp_path / "pack"
    root.mkdir()
    outside = tmp_path / "secret.js"
    outside.write_text("secret")
    (root / "linked.js").symlink_to(outside)

    with pytest.raises(ValueError, match="escapes its web root"):
        extension_content_revision(root)


def test_index_throttles_refresh_and_keeps_last_complete_manifest(tmp_path):
    write(tmp_path, "main.js", "export const value = 1")
    index = ExtensionContentIndex({"pack": str(tmp_path)})
    original = index.refresh("pack")

    write(tmp_path, "other.js", "export const value = 2")
    assert index.refresh_if_stale("pack", minimum_interval=60) is original
    updated = index.refresh_if_stale(
        "pack", minimum_interval=0, content_recheck_interval=60
    )
    assert updated is not original

    outside = tmp_path.parent / "outside.js"
    outside.write_text("secret")
    (tmp_path / "escape.js").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes its web root"):
        index.refresh("pack")
    assert index.get("pack") is updated


def test_manifest_casefold_lookup_is_unique(tmp_path):
    write(tmp_path, "Panel.js", "one")
    index = ExtensionContentIndex({"pack": str(tmp_path)})
    manifest = index.refresh("pack")

    assert manifest.digest_for("panel.js") == manifest.files["Panel.js"]

    ambiguous = ExtensionContentManifest(
        revision=manifest.revision,
        files={"Panel.js": b"one", "panel.js": b"two"},
    )
    assert ambiguous.digest_for("PANEL.JS") is None


@pytest.mark.asyncio
async def test_content_scoped_asset_is_immutable_and_wrong_revision_is_not_cached(
    aiohttp_client, tmp_path, monkeypatch
):
    write(tmp_path, "nested/main.js", "export const value = 1")
    revision = extension_content_revision(tmp_path)
    index = ExtensionContentIndex({"test-pack": str(tmp_path)})
    index.refresh("test-pack")
    app = web.Application(middlewares=[cache_control])
    app.router.add_get(
        r"/extensions/{pack_scope:.+@v1-[0-9a-f]{32}}/{path:.*}",
        content_scoped_extension_handler(index),
    )
    client = await aiohttp_client(app)
    monkeypatch.setattr(
        "app.extension_content.mimetypes.guess_type",
        lambda _name: ("text/javascript; charset=utf-8", None),
    )

    response = await client.get(f"/extensions/test-pack@v1-{revision}/nested/main.js")
    assert response.status == 200
    assert response.headers["Cache-Control"] == IMMUTABLE_PRIVATE_CACHE
    assert response.headers["Content-Type"] == "text/javascript; charset=utf-8"
    assert await response.text() == "export const value = 1"

    reads = 0
    original_read_bytes = Path.read_bytes

    def tracked_read_bytes(path):
        nonlocal reads
        reads += 1
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)
    refused = await client.get(f"/extensions/test-pack@v1-{'0' * 32}/nested/main.js")
    assert refused.status == 404
    assert refused.headers["Cache-Control"] == REFUSAL_CACHE
    assert reads == 0


@pytest.mark.asyncio
async def test_content_scoped_asset_preserves_content_encoding(
    aiohttp_client, tmp_path
):
    (tmp_path / "asset.svgz").write_bytes(b"compressed")
    revision = extension_content_revision(tmp_path)
    index = ExtensionContentIndex({"pack": str(tmp_path)})
    index.refresh("pack")
    app = web.Application(middlewares=[cache_control])
    app.router.add_get(
        r"/extensions/{pack_scope:.+@v1-[0-9a-f]{32}}/{path:.*}",
        content_scoped_extension_handler(index),
    )
    client = await aiohttp_client(app, auto_decompress=False)

    response = await client.get(f"/extensions/pack@v1-{revision}/asset.svgz")

    assert response.status == 200
    assert response.headers["Content-Encoding"] == "gzip"


@pytest.mark.asyncio
async def test_content_scoped_asset_round_trips_encoded_pack_name(
    aiohttp_client, tmp_path
):
    write(tmp_path, "main.js", "export {}")
    revision = extension_content_revision(tmp_path)
    app = web.Application(middlewares=[cache_control])
    app.router.add_get(
        r"/extensions/{pack_scope:.+@v1-[0-9a-f]{32}}/{path:.*}",
        content_scoped_extension_handler(
            ExtensionContentIndex({"author@pack name": str(tmp_path)})
        ),
    )
    client = await aiohttp_client(app)

    response = await client.get(
        f"/extensions/{content_scoped_pack('author@pack name', revision)}/main.js"
    )
    assert response.status == 200
    assert response.headers["Cache-Control"] == IMMUTABLE_PRIVATE_CACHE


@pytest.mark.asyncio
async def test_content_scoped_asset_preserves_head_and_range_semantics(
    aiohttp_client, tmp_path
):
    write(tmp_path, "asset.bin", "0123456789")
    revision = extension_content_revision(tmp_path)
    app = web.Application(middlewares=[cache_control])
    app.router.add_get(
        r"/extensions/{pack_scope:.+@v1-[0-9a-f]{32}}/{path:.*}",
        content_scoped_extension_handler(
            ExtensionContentIndex({"pack": str(tmp_path)})
        ),
    )
    client = await aiohttp_client(app)
    url = f"/extensions/pack@v1-{revision}/asset.bin"

    head = await client.head(url)
    assert head.status == 200
    assert head.headers["Accept-Ranges"] == "bytes"
    assert await head.read() == b""

    partial = await client.get(url, headers={"Range": "bytes=2-5"})
    assert partial.status == 206
    assert partial.headers["Content-Range"] == "bytes 2-5/10"
    assert partial.headers["Cache-Control"] == IMMUTABLE_PRIVATE_CACHE
    assert await partial.read() == b"2345"

    suffix = await client.get(url, headers={"Range": "bytes=-3"})
    assert suffix.status == 206
    assert await suffix.read() == b"789"

    refused = await client.get(url, headers={"Range": "bytes=20-30"})
    assert refused.status == 416
    assert refused.headers["Content-Range"] == "bytes */10"
    assert refused.headers["Cache-Control"] == REFUSAL_CACHE


@pytest.mark.asyncio
async def test_old_revision_refuses_changed_bytes_even_with_restored_metadata(
    aiohttp_client, tmp_path
):
    target = tmp_path / "main.js"
    write(tmp_path, "main.js", "export const value = 1")
    original_stat = target.stat()
    index = ExtensionContentIndex({"pack": str(tmp_path)})
    revision = index.refresh("pack").revision
    app = web.Application(middlewares=[cache_control])
    app.router.add_get(
        r"/extensions/{pack_scope:.+@v1-[0-9a-f]{32}}/{path:.*}",
        content_scoped_extension_handler(index),
    )
    client = await aiohttp_client(app)

    target.write_text("export const value = 2")
    target.touch()
    # Restore timestamps and keep the same byte count: metadata validators can
    # miss this mutation, while the stored content digest must not.
    import os

    os.utime(target, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    response = await client.get(f"/extensions/pack@v1-{revision}/main.js")
    assert response.status == 404
    assert response.headers["Cache-Control"] == REFUSAL_CACHE

    refreshed = index.refresh("pack")
    assert refreshed.revision != revision
    current = await client.get(f"/extensions/pack@v1-{refreshed.revision}/main.js")
    assert current.status == 200
    assert await current.text() == "export const value = 2"


@pytest.mark.asyncio
async def test_content_scoped_asset_refuses_traversal(aiohttp_client, tmp_path):
    root = tmp_path / "pack"
    root.mkdir()
    write(root, "main.js", "export {}")
    write(tmp_path, "secret.js", "secret")
    revision = extension_content_revision(root)
    app = web.Application(middlewares=[cache_control])
    app.router.add_get(
        r"/extensions/{pack_scope:.+@v1-[0-9a-f]{32}}/{path:.*}",
        content_scoped_extension_handler(ExtensionContentIndex({"pack": str(root)})),
    )
    client = await aiohttp_client(app)

    response = await client.get(f"/extensions/pack@v1-{revision}/%2e%2e/secret.js")
    assert response.status == 404
    # The client/router may normalize the dot segment before route matching.
    # Either way, the request must never receive the immutable success policy.
    assert response.headers.get("Cache-Control") != IMMUTABLE_PRIVATE_CACHE
