import asyncio
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
import torch
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from server import PromptServer


@pytest_asyncio.fixture
async def prompt_server(monkeypatch, tmp_path):
    """Create a prompt server without starting a listener or loading the frontend."""
    monkeypatch.setattr(args, "front_end_root", str(tmp_path))
    monkeypatch.setattr(PromptServer, "instance", None, raising=False)
    return PromptServer(asyncio.get_running_loop(), MagicMock(enabled=False))


@pytest.mark.asyncio
async def test_replacement_sends_status_while_old_socket_closes(monkeypatch, prompt_server):
    """Keep the close handshake pending until the replacement has sent status."""
    client_id = "reconnecting-client"
    stale_socket = MagicMock(spec=web.WebSocketResponse)
    replacement_socket = MagicMock(spec=web.WebSocketResponse)
    close_started = asyncio.Event()
    finish_close = asyncio.Event()

    async def close_stale_socket():
        close_started.set()
        await finish_close.wait()

    stale_socket.close.side_effect = close_stale_socket
    prompt_server.sockets[client_id] = stale_socket
    monkeypatch.setattr(web, "WebSocketResponse", lambda: replacement_socket)

    handler = next(route.handler for route in prompt_server.routes if route.path == "/ws")
    request = make_mocked_request("GET", f"/ws?clientId={client_id}")
    reconnect = asyncio.create_task(handler(request))
    try:
        await asyncio.wait_for(asyncio.shield(reconnect), timeout=5)
        await asyncio.wait_for(close_started.wait(), timeout=5)
        replacement_socket.send_json.assert_awaited_once_with({
            "type": "status",
            "data": {"status": prompt_server.get_queue_info(), "sid": client_id},
        })
    finally:
        finish_close.set()
        await reconnect


@pytest.mark.asyncio
async def test_displaced_socket_does_not_send_executing_after_status(monkeypatch, prompt_server):
    """Transfer ownership while sending status for a client with a running prompt."""
    client_id = "reconnecting-client"
    prompt_server.client_id = client_id
    prompt_server.last_node_id = "42"

    stale_socket = MagicMock(spec=web.WebSocketResponse)
    replacement_socket = MagicMock(spec=web.WebSocketResponse)
    replacement_metadata = {"feature_flags": {"supports_preview_metadata": True}}

    async def replace_during_status(message):
        assert message["type"] == "status"
        prompt_server.sockets[client_id] = replacement_socket
        prompt_server.sockets_metadata[client_id] = replacement_metadata

    stale_socket.send_json.side_effect = replace_during_status
    monkeypatch.setattr(web, "WebSocketResponse", lambda: stale_socket)

    handler = next(route.handler for route in prompt_server.routes if route.path == "/ws")
    request = make_mocked_request("GET", f"/ws?clientId={client_id}")
    assert await handler(request) is stale_socket

    replacement_socket.send_json.assert_not_awaited()
    assert prompt_server.sockets[client_id] is replacement_socket
    assert prompt_server.sockets_metadata[client_id] is replacement_metadata
