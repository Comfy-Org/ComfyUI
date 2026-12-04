import asyncio
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes.util import client
from comfy_api_nodes.util.client import ApiEndpoint, sync_op_raw
from comfy_api_nodes.util.common_exceptions import ApiServerError


class ThrottleThenDrop:
    """Answers 429 for the first ``throttled`` calls, then drops every later connection."""

    def __init__(self, throttled: int):
        self.throttled = throttled
        self.calls = 0

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.calls += 1
        if self.calls <= self.throttled:
            return web.json_response({"message": "slow down"}, status=429, headers={"Retry-After": "0"})
        request.transport.close()
        return web.Response(status=500)


async def _run(handler, monkeypatch, max_retries_on_rate_limit: int):
    app = web.Application()
    app.router.add_post("/proxy/partner/generate", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    monkeypatch.setattr(args, "comfy_api_base", f"http://127.0.0.1:{port}")

    async def internet_ok():
        return {"internet_accessible": True, "api_accessible": False}

    monkeypatch.setattr(client, "diagnose_connectivity", internet_ok)
    hidden = SimpleNamespace(
        auth_token_comfy_org=None, api_key_comfy_org=None, comfy_usage_source=None, unique_id="1"
    )
    node = type("FakeApiNode", (), {"hidden": hidden})
    try:
        return await sync_op_raw(
            node,
            ApiEndpoint("/proxy/partner/generate", "POST"),
            data={"prompt": "fennec ears"},
            monitor_progress=False,
            max_retries=0,
            retry_delay=0.01,
            max_retries_on_rate_limit=max_retries_on_rate_limit,
        )
    finally:
        await runner.cleanup()


def test_dropped_connection_after_rate_limiting_is_reported_as_rate_limit(monkeypatch):
    server = ThrottleThenDrop(throttled=2)
    with pytest.raises(ApiServerError, match=r"rate-limited this request \(2 rate-limit retries\)") as err:
        asyncio.run(_run(server.handle, monkeypatch, max_retries_on_rate_limit=5))
    assert str(err.value).startswith("Rate Limit Exceeded:")
    assert "Run fewer API nodes at the same time" in str(err.value)
    assert "currently unreachable" not in str(err.value)
    assert server.calls == 3


def test_dropped_connection_without_rate_limiting_is_still_unreachable(monkeypatch):
    server = ThrottleThenDrop(throttled=0)
    with pytest.raises(ApiServerError, match="currently unreachable"):
        asyncio.run(_run(server.handle, monkeypatch, max_retries_on_rate_limit=5))
    assert server.calls == 1
