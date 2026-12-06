"""The cancel and targeted-interrupt routes must not deep-copy the pending queue.

PromptQueue.get_current_queue() runs copy.deepcopy over every pending item
(full prompt + extra_data such as the UI workflow) while holding the queue
mutex. The cancel paths only read ids, so they use the shallow
get_current_queue_volatile() snapshot, and /interrupt with a prompt_id uses the
atomic interrupt_if_running() check.
"""

from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

import execution
import nodes
import server

RUNNING_ID = "aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa"
PENDING_A = "bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb"
PENDING_B = "cccccccc-cccc-4ccc-cccc-cccccccccccc"
UNKNOWN_ID = "ffffffff-ffff-4fff-ffff-ffffffffffff"


class NoDeepCopyQueue(execution.PromptQueue):
    """Real PromptQueue that fails the test if the deep-copy snapshot is used."""

    def get_current_queue(self):
        raise AssertionError("route deep-copied the whole queue via get_current_queue()")


class QuietServer:
    def queue_updated(self):
        pass


def item(number, prompt_id):
    return (number, prompt_id, {"1": {"class_type": "Noop", "inputs": {}}}, {"extra_pnginfo": {"workflow": {}}}, ["1"], {})


@pytest.fixture
def interrupts(monkeypatch):
    calls = []
    monkeypatch.setattr(nodes, "interrupt_processing", lambda value=True: calls.append(value))
    return calls


@pytest_asyncio.fixture
async def client_and_queue():
    prompt_server = server.PromptServer(None, MagicMock(enabled=False))
    queue = NoDeepCopyQueue(QuietServer())
    prompt_server.prompt_queue = queue
    queue.put(item(0, RUNNING_ID))
    queue.get(timeout=1)  # moves RUNNING_ID into currently_running
    queue.put(item(1, PENDING_A))
    queue.put(item(2, PENDING_B))
    prompt_server.add_routes()
    async with TestClient(TestServer(prompt_server.app)) as client:
        yield client, queue


def pending_ids(queue):
    return sorted(x[1] for x in queue.queue)


@pytest.mark.asyncio
async def test_single_cancel_dequeues_pending_without_deep_copy(client_and_queue, interrupts):
    client, queue = client_and_queue
    resp = await client.post(f"/api/jobs/{PENDING_A}/cancel")
    assert resp.status == 200
    assert await resp.json() == {"cancelled": True}
    assert pending_ids(queue) == [PENDING_B]
    assert interrupts == []


@pytest.mark.asyncio
async def test_single_cancel_interrupts_running_without_deep_copy(client_and_queue, interrupts):
    client, queue = client_and_queue
    resp = await client.post(f"/api/jobs/{RUNNING_ID}/cancel")
    assert await resp.json() == {"cancelled": True}
    assert len(interrupts) == 1
    assert pending_ids(queue) == [PENDING_A, PENDING_B]


@pytest.mark.asyncio
async def test_batch_cancel_without_deep_copy(client_and_queue, interrupts):
    client, queue = client_and_queue
    resp = await client.post("/api/jobs/cancel", json={"job_ids": [PENDING_A, PENDING_B, UNKNOWN_ID]})
    assert resp.status == 200
    assert await resp.json() == {"cancelled": True}
    assert pending_ids(queue) == []
    assert interrupts == []


@pytest.mark.asyncio
async def test_interrupt_running_prompt_id_without_deep_copy(client_and_queue, interrupts):
    client, _ = client_and_queue
    resp = await client.post("/interrupt", json={"prompt_id": RUNNING_ID})
    assert resp.status == 200
    assert len(interrupts) == 1


@pytest.mark.asyncio
async def test_interrupt_other_prompt_id_is_a_noop(client_and_queue, interrupts):
    client, _ = client_and_queue
    resp = await client.post("/interrupt", json={"prompt_id": PENDING_A})
    assert resp.status == 200
    assert interrupts == []


@pytest.mark.asyncio
async def test_interrupt_without_prompt_id_is_global(client_and_queue, interrupts):
    client, _ = client_and_queue
    resp = await client.post("/interrupt", json={})
    assert resp.status == 200
    assert len(interrupts) == 1
