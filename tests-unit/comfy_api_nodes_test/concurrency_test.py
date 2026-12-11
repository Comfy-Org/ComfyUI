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

from comfy_api_nodes.util import _concurrency, _helpers, client
from comfy_api_nodes.util.client import ApiEndpoint, router_op_raw, sync_op_raw
from comfy_api_nodes.util.common_exceptions import ProcessingInterrupted
from comfy_execution.utils import async_pending_callback
import execution
import nodes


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


async def _until(predicate):
    async def check():
        while not predicate():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(check(), 5)


def _submit(node, path="/proxy/partner/generate", **kwargs):
    return sync_op_raw(
        node, ApiEndpoint(path, "POST"), data={"id": node.hidden.unique_id},
        monitor_progress=False, max_retries=0, **kwargs,
    )


def _retry_now(queue):
    queue.retry_at = 0
    queue.changed.set()


@pytest.fixture(autouse=True)
def _empty_queues():
    assert not _concurrency._queues
    yield
    assert not _concurrency._queues


def test_unthrottled_submissions_remain_concurrent(monkeypatch):
    async def run():
        arrived = set()
        release = asyncio.Event()

        async def handler(request):
            arrived.add((await request.json())["id"])
            await release.wait()
            return web.json_response({"ok": True})

        async with _server(monkeypatch, handler):
            tasks = [asyncio.create_task(_submit(_node(str(i)))) for i in range(3)]
            try:
                await _until(lambda: len(arrived) == 3)
            finally:
                release.set()
                await asyncio.gather(*tasks)

    asyncio.run(run())


def test_429s_share_one_fifo_retry_and_gate_new_submissions(monkeypatch):
    async def run():
        counts = Counter()
        retries = []
        keys = []
        initial = {str(i): asyncio.Event() for i in range(3)}
        releases = {str(i): asyncio.Event() for i in range(4)}
        active = 0
        peak = 0

        async def handler(request):
            nonlocal active, peak
            node_id = (await request.json())["id"]
            counts[node_id] += 1
            keys.append((node_id, request.headers["Idempotency-Key"]))
            if node_id != "3" and counts[node_id] == 1:
                await initial[node_id].wait()
                return web.json_response({}, status=429)
            retries.append(node_id)
            if node_id == "0" and counts[node_id] == 2:
                return web.json_response({}, status=429)
            active += 1
            peak = max(peak, active)
            try:
                await releases[node_id].wait()
                return web.json_response({"id": node_id})
            finally:
                active -= 1

        async with _server(monkeypatch, handler):
            tasks = []
            try:
                for i in range(3):
                    tasks.append(asyncio.create_task(_submit(_node(str(i)))))
                    await _until(lambda: counts[str(i)] == 1)
                queue = next(iter(_concurrency._queues.values()))
                # Responses arrive in reverse order; admission stays in submission order.
                for i in reversed(range(3)):
                    initial[str(i)].set()
                    await _until(lambda: queue.requests[i].queued)
                tasks.append(asyncio.create_task(_submit(_node("3"))))
                await _until(lambda: len(queue.requests) == 4)
                assert counts["3"] == 0

                _retry_now(queue)
                await _until(lambda: counts["0"] == 2 and queue.probe is None)
                assert retries == ["0"]
                _retry_now(queue)
                for i in range(4):
                    await _until(lambda: active == 1 and retries[-1] == str(i))
                    assert retries == ["0", *map(str, range(i + 1))]
                    releases[str(i)].set()
                    assert await tasks[i] == {"id": str(i)}
                assert peak == 1
                assert len({key for node_id, key in keys if node_id == "0"}) == 1
            finally:
                for event in initial.values():
                    event.set()
                for event in releases.values():
                    event.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_only_retry_probe_leaves_pending_state(monkeypatch):
    async def run():
        attempts = Counter()
        release_probe = asyncio.Event()
        release = asyncio.Event()

        async def handler(request):
            node_id = (await request.json())["id"]
            attempts[node_id] += 1
            if node_id == "head" and attempts[node_id] == 1:
                return web.json_response({}, status=429)
            if node_id == "head" and attempts[node_id] == 2:
                await release_probe.wait()
                return web.json_response({}, status=429)
            await release.wait()
            return web.json_response({"ok": True})

        class PartnerOutput:
            RETURN_TYPES = ()
            FUNCTION = "execute"
            OUTPUT_NODE = True

            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"node_id": ("STRING",)}}

            async def execute(self, node_id):
                await _submit(_node(node_id))
                return ()

        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestPartnerOutput", PartnerOutput)
        executor = execution.PromptExecutor(
            Mock(last_node_id=None, sockets_metadata={}),
            cache_type=execution.CacheType.NONE, cache_args={"ram": 0, "ram_inactive": 0},
        )
        states = {}
        executor.on_pending = lambda prompt_id, pending: states.__setitem__(prompt_id, pending)

        def submit(prompt_id):
            prompt = {"1": {"class_type": "TestPartnerOutput", "inputs": {"node_id": prompt_id}}}
            return asyncio.create_task(executor.execute_async(prompt, prompt_id, execute_outputs=["1"]))

        async with _server(monkeypatch, handler):
            tasks = [submit("head")]
            try:
                await _until(lambda: states.get("head") is True)
                tasks.append(submit("tail"))
                await _until(lambda: states.get("tail") is True)
                assert attempts == {"head": 1}
                queue = next(iter(_concurrency._queues.values()))
                _retry_now(queue)
                await _until(lambda: attempts["head"] == 2)
                assert states == {"head": False, "tail": True}
                assert all(run.blocked for run in executor.runs)
                release_probe.set()
                await _until(lambda: states["head"] is True)
                assert states == {"head": True, "tail": True}
                _retry_now(queue)
                await _until(lambda: attempts["head"] == 3)
                assert states == {"head": False, "tail": True}
                release.set()
                assert all(run.success for run in await asyncio.gather(*tasks))
                assert states == {"head": False, "tail": False}
                assert attempts == {"head": 3, "tail": 1}
            finally:
                release_probe.set()
                release.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_cancelling_429_wait_clears_pending_yield(monkeypatch):
    async def run():
        states = []

        async def handler(request):
            return web.json_response({}, status=429)

        async with _server(monkeypatch, handler):
            token = async_pending_callback.set(lambda task, pending: states.append(pending))
            task = asyncio.create_task(_submit(_node()))
            async_pending_callback.reset(token)
            try:
                await _until(lambda: states == [True])
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert states == [True, False]
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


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


def test_backoff_is_shared_and_capped_at_five_seconds(monkeypatch):
    async def run():
        monkeypatch.setattr(_concurrency, "time", SimpleNamespace(monotonic=lambda: 100.0))
        headers = {"X-API-KEY": "key"}
        with _concurrency.retry_slot("api", headers) as first, _concurrency.retry_slot("api", headers) as second:
            queue = first.queue
            for expected in (1, 2, 4, 5, 5):
                first.defer(None)
                assert queue.retry_at == 100 + expected
                second.defer(None)
                assert queue.retry_at == 100 + expected
                _retry_now(queue)
                await first.wait()
                assert queue.probe is first
            first.defer("120")
            assert queue.retry_at == 105

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["cancel", "interrupt", "error"])
def test_failed_queue_head_releases_the_next_waiter(monkeypatch, failure):
    async def run():
        headers = {"Authorization": "Bearer token"}
        head_entered = asyncio.Event()
        tail_entered = asyncio.Event()
        interrupted = set()
        monkeypatch.setattr(_concurrency, "is_processing_interrupted", lambda: asyncio.current_task() in interrupted)

        async def head():
            with _concurrency.retry_slot("api", headers) as slot:
                slot.defer(None)
                head_entered.set()
                await slot.wait()
                raise ValueError("submission failed")

        async def tail():
            with _concurrency.retry_slot("api", headers) as slot:
                tail_entered.set()
                await slot.wait()

        first = asyncio.create_task(head())
        await head_entered.wait()
        second = asyncio.create_task(tail())
        await tail_entered.wait()
        queue = next(iter(_concurrency._queues.values()))
        try:
            if failure == "cancel":
                first.cancel()
                expected = asyncio.CancelledError
            elif failure == "interrupt":
                interrupted.add(first)
                expected = ProcessingInterrupted
                queue.changed.set()
            else:
                _retry_now(queue)
                expected = ValueError
            with pytest.raises(expected):
                await first
            _retry_now(queue)
            await asyncio.wait_for(second, 1)
        finally:
            first.cancel()
            second.cancel()
            await asyncio.gather(first, second, return_exceptions=True)

    asyncio.run(run())


def test_other_credentials_and_control_requests_bypass_blocked_queue(monkeypatch):
    async def run():
        paths = []
        rejected = asyncio.Event()

        async def handler(request):
            paths.append(request.path)
            if request.path == "/proxy/partner/generate" and request.headers.get("X-API-KEY") == "blocked":
                rejected.set()
                return web.json_response({}, status=429)
            return web.json_response({"ok": True})

        async with _server(monkeypatch, handler) as url:
            blocked = asyncio.create_task(_submit(_node(api_key="blocked")))
            try:
                await rejected.wait()
                await _until(lambda: any(q.blocked for q in _concurrency._queues.values()))
                assert await _submit(_node(api_key="other")) == {"ok": True}
                assert await _submit(_node(token="other", api_key="blocked")) == {"ok": True}
                node = _node(api_key="blocked")
                assert await _submit(node, "/proxy/partner/status", idempotent=False) == {"ok": True}
                assert await _submit(node, "/proxy/partner/cancel", idempotent=False) == {"ok": True}
                assert await _submit(node, "/customers/storage") == {"ok": True}
                assert await _submit(node, url + "/external") == {"ok": True}
                assert await _submit(_node(api_key=None)) == {"ok": True}
                assert all("concurrency" not in path for path in paths)
            finally:
                blocked.cancel()
                await asyncio.gather(blocked, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("path", ["/proxy/partner/generate", "/v2/models/partner-test/requests"])
def test_queued_429_does_not_exhaust_retry_budget(monkeypatch, path):
    async def run():
        attempts = 0
        keys = []
        defer = _concurrency._RetrySlot.defer

        def retry_immediately(slot, retry_after):
            defer(slot, retry_after)
            _retry_now(slot.queue)

        monkeypatch.setattr(_concurrency._RetrySlot, "defer", retry_immediately)

        async def handler(request):
            nonlocal attempts
            attempts += 1
            keys.append(request.headers["Idempotency-Key"])
            if attempts <= 20:
                return web.json_response({}, status=429, headers={"Idempotent-Replayed": "true"} if attempts == 1 else {})
            return web.json_response({"ok": True})

        async with _server(monkeypatch, handler):
            assert await _submit(_node(), path, max_retries_on_rate_limit=1) == {"ok": True}
        assert attempts == 21
        assert keys[0] != keys[1]
        assert len(set(keys[1:])) == 1

    asyncio.run(run())


def test_credential_keys_preserve_token_lineage_and_api_origin(monkeypatch):
    async def run():
        monkeypatch.setitem(_helpers._partner_token_lineages, "renewed-token", "original-token")
        with _concurrency.retry_slot("api", {"Authorization": "Bearer original-token"}) as original:
            original.defer(None)
            with _concurrency.retry_slot("api", {"authorization": "Bearer renewed-token"}) as renewed:
                assert renewed.queue is original.queue
            with _concurrency.retry_slot("other-api", {"Authorization": "Bearer original-token"}) as other:
                assert other.queue is not original.queue
            with _concurrency.retry_slot("api", {"X-API-KEY": "original-token"}) as api_key:
                assert api_key.queue is not original.queue
            with _concurrency.retry_slot("api", {}) as anonymous:
                assert anonymous is None
        assert not _concurrency._queues

    asyncio.run(run())
