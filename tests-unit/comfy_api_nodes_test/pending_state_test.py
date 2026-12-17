import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiohttp import web

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes.util import client
from comfy_api_nodes.util.client import router_op_raw
from comfy_execution.utils import async_pending_callback


def _node(node_id="1", token=None, api_key="test-key"):
    return type("PartnerNode", (), {"hidden": SimpleNamespace(
        unique_id=node_id, auth_token_comfy_org=token, api_key_comfy_org=api_key, comfy_usage_source=None,
    )})


@asynccontextmanager
async def _server(monkeypatch, handler):
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    monkeypatch.setattr(args, "comfy_api_base", url)
    try:
        yield url
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("initial_status", ["IN_QUEUE", "IN_PROGRESS"])
def test_router_queue_stays_pending_until_processing_without_resubmission(monkeypatch, initial_status):
    async def run():
        polls = [asyncio.Event() for _ in range(3)]
        release = [asyncio.Event() for _ in range(3)]
        requests = Counter()
        states = []

        def pending_changed(task, pending):
            if not states or states[-1] != pending:
                states.append(pending)

        async def handler(request):
            if request.method == "POST":
                requests["submit"] += 1
                return web.json_response({"request_id": "job", "status": initial_status}, status=201)
            if request.path.endswith("/status"):
                index = requests["poll"]
                requests["poll"] += 1
                polls[index].set()
                await release[index].wait()
                return web.json_response({"status": ["IN_QUEUE", "IN_PROGRESS", "COMPLETED"][index]})
            requests["result"] += 1
            return web.json_response({"ok": True})

        monkeypatch.setattr(client.PromptServer, "instance", Mock(), raising=False)
        monkeypatch.setattr(client, "_ROUTER_POLL_INTERVAL", 0)
        monkeypatch.setattr(client, "_ROUTER_MAX_POLL_INTERVAL", 0)
        async with _server(monkeypatch, handler):
            token = async_pending_callback.set(pending_changed)
            task = asyncio.create_task(router_op_raw(_node(), "test", data={}))
            async_pending_callback.reset(token)
            try:
                await asyncio.wait_for(polls[0].wait(), 5)
                assert states == [initial_status == "IN_QUEUE"]
                release[0].set()
                await asyncio.wait_for(polls[1].wait(), 5)
                assert states[-1] is True
                release[1].set()
                await asyncio.wait_for(polls[2].wait(), 5)
                assert states[-1] is False
                release[2].set()
                assert await asyncio.wait_for(task, 5) == {"ok": True}
                assert states == ([True, False] if initial_status == "IN_QUEUE" else [False, True, False])
                assert requests == {"submit": 1, "poll": 3, "result": 1}
            finally:
                for event in release:
                    event.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
