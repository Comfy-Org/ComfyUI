import asyncio
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from comfy.cli_args import args
from server import PromptServer


@pytest_asyncio.fixture
async def prompt_server(monkeypatch, tmp_path):
    monkeypatch.setattr(args, "front_end_root", str(tmp_path))
    monkeypatch.setattr(PromptServer, "instance", None, raising=False)
    server = PromptServer(asyncio.get_running_loop(), MagicMock(enabled=False))
    server.app.add_routes(server.routes)
    async with TestClient(TestServer(server.app)) as client:
        yield server.prompt_queue, client


@pytest.mark.asyncio
async def test_change_pending_job_priority(prompt_server):
    queue, client = prompt_server
    first, second, moved = (str(uuid4()) for _ in range(3))
    queue.put((10, first, {}, {}, [], {}))
    queue.put((11, second, {}, {}, [], {}))
    job = (12, moved, {"graph": {}}, {"create_time": 123}, ["1"], {"private": "value"})
    queue.put(job)

    path = f"/api/jobs/{moved}"
    before = await (await client.get(path)).json()
    response = await client.patch(path, json={"priority": 10.5})

    assert response.status == 200
    updated = await response.json()
    assert updated == before | {"priority": 10.5}
    assert updated == await (await client.get(path)).json()
    assert queue.get(timeout=0)[0][1] == first
    assert queue.get(timeout=0)[0] == (10.5, *job[1:])
    assert queue.get(timeout=0)[0][1] == second


@pytest.mark.asyncio
@pytest.mark.parametrize(("state", "status"), [("running", 409), ("finished", 409), ("missing", 404)])
async def test_reject_priority_change_for_non_pending_job(prompt_server, state, status):
    queue, client = prompt_server
    job_id = str(uuid4())
    job = (10, job_id, {}, {}, [], {})
    if state != "missing":
        queue.put(job)
        _, item_id = queue.get(timeout=0)
        if state == "finished":
            queue.task_done(item_id, {}, None)

    response = await client.patch(f"/api/jobs/{job_id}", json={"priority": 1})

    assert response.status == status
    assert queue.get_current_queue() == ([job] if state == "running" else [], [])


@pytest.mark.asyncio
async def test_reject_priority_change_for_duplicate_pending_ids(prompt_server):
    queue, client = prompt_server
    job_id = str(uuid4())
    queue.put((10, job_id, {"first": {}}, {}, [], {}))
    queue.put((20, job_id, {"second": {}}, {}, [], {}))

    response = await client.patch(f"/api/jobs/{job_id}", json={"priority": 20})

    assert response.status == 409
    assert queue.get(timeout=0)[0][0] == 10
    assert queue.get(timeout=0)[0][0] == 20


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    "{",
    "[]",
    "{}",
    '{"number": 2}',
    '{"priority": 2, "status": "completed"}',
    '{"priority": true}',
    '{"priority": "2"}',
    '{"priority": NaN}',
    '{"priority": 1e309}',
])
async def test_reject_invalid_priority(prompt_server, body):
    queue, client = prompt_server
    job_id = str(uuid4())
    queue.put((10, job_id, {}, {}, [], {}))

    response = await client.patch(
        f"/api/jobs/{job_id}", data=body, headers={"Content-Type": "application/json"}
    )

    assert response.status == 400
    assert queue.get(timeout=0)[0][0] == 10
