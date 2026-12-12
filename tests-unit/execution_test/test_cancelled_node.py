import asyncio

import pytest

import nodes
from execution import CacheType, PromptExecutor


class Server:
    client_id = None

    def send_sync(self, *args, **kwargs):
        pass


class Constant:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("INT",)}}

    RETURN_TYPES = ("INT",)
    FUNCTION = "execute"
    OUTPUT_NODE = True

    def execute(self, value):
        return (value,)


class RaiseCancelled(Constant):
    def execute(self, value):
        raise asyncio.CancelledError()


class RaiseCancelledAsync(Constant):
    async def execute(self, value):
        await asyncio.sleep(0)
        raise asyncio.CancelledError()


class FingerprintCancelled(Constant):
    @classmethod
    def IS_CHANGED(cls, value):
        raise asyncio.CancelledError()


@pytest.fixture(autouse=True)
def register_nodes(monkeypatch):
    for name, node in {"TestRaiseCancelled": RaiseCancelled, "TestRaiseCancelledAsync": RaiseCancelledAsync, "TestFingerprintCancelled": FingerprintCancelled}.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, node)


@pytest.mark.parametrize("class_type", ["TestRaiseCancelled", "TestRaiseCancelledAsync"])
def test_a_node_raising_cancelled_error_fails_its_prompt_with_an_execution_error(class_type):
    executor = PromptExecutor(Server(), cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})

    run = executor.execute({"1": {"class_type": class_type, "inputs": {"value": 1}}}, "cancelled", execute_outputs=["1"])

    errors = [data for event, data in run.status_messages if event == "execution_error"]
    assert not run.success
    assert [(error["node_id"], error["exception_type"]) for error in errors] == [("1", "asyncio.exceptions.CancelledError")]


def test_a_fingerprint_raising_cancelled_error_runs_the_node():
    executor = PromptExecutor(Server(), cache_type=CacheType.CLASSIC, cache_args={"ram": 0, "ram_inactive": 0})

    run = executor.execute({"1": {"class_type": "TestFingerprintCancelled", "inputs": {"value": 1}}}, "fingerprint", execute_outputs=["1"])

    assert run.success
