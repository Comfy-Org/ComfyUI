"""Tests for the deprecation warning on API routes used without the /api prefix"""

import logging
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import server


async def ok(request):
    return web.Response(text="ok")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(server, "_unprefixed_api_routes", {"/prompt", "/view_metadata/{folder_name}"})
    monkeypatch.setattr(server, "_deprecated_paths_warned", set())
    app = web.Application(middlewares=[server.deprecation_warning])
    for path in ("/prompt", "/api/prompt", "/view_metadata/{folder_name}", "/api/view_metadata/{folder_name}", "/ws"):
        app.router.add_get(path, ok)
    return app


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if "without the /api prefix" in r.getMessage()]


@pytest.mark.asyncio
async def test_unprefixed_route_warns_once(app, caplog):
    caplog.set_level(logging.WARNING)
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/prompt")).status == 200
        assert (await client.get("/prompt")).status == 200
        assert (await client.get("/view_metadata/loras")).status == 200
        assert (await client.get("/view_metadata/checkpoints")).status == 200
    assert warnings(caplog) == [
        "[DEPRECATION WARNING] GET /prompt was called without the /api prefix. "
        "Unprefixed API routes are deprecated and will be removed; use /api/prompt instead.",
        "[DEPRECATION WARNING] GET /view_metadata/{folder_name} was called without the /api prefix. "
        "Unprefixed API routes are deprecated and will be removed; use /api/view_metadata/{folder_name} instead.",
    ]


@pytest.mark.asyncio
async def test_prefixed_and_exempt_routes_do_not_warn(app, caplog):
    caplog.set_level(logging.WARNING)
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/api/prompt")).status == 200
        assert (await client.get("/api/view_metadata/loras")).status == 200
        assert (await client.get("/ws")).status == 200
        assert (await client.get("/missing")).status == 404
    assert warnings(caplog) == []


def test_add_routes_records_canonical_unprefixed_paths(monkeypatch):
    monkeypatch.setattr(server, "_unprefixed_api_routes", set())
    prompt_server = server.PromptServer(None, MagicMock(enabled=False))
    prompt_server.add_routes()
    assert "/prompt" in server._unprefixed_api_routes
    assert "/experiment/models/preview/{folder}/{path_index}/{filename}" in server._unprefixed_api_routes
    assert not {"/", "/ws"} & server._unprefixed_api_routes
    assert not any(path.startswith("/api/") for path in server._unprefixed_api_routes)
