import asyncio

import pytest

import nodes
from execution import PromptExecutor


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


@pytest.fixture(autouse=True)
def register_nodes(monkeypatch):
    for name, node in {"TestConstant": Constant, "TestRaiseCancelled": RaiseCancelled, "TestRaiseCancelledAsync": RaiseCancelledAsync}.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, node)


@pytest.mark.parametrize("class_type", ["TestRaiseCancelled", "TestRaiseCancelledAsync"])
def test_a_node_raising_cancelled_error_fails_its_prompt_and_the_next_prompt_runs(class_type):
    executor = PromptExecutor(Server(), cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})

    failed = executor.execute({"1": {"class_type": class_type, "inputs": {"value": 1}}}, "cancelled", execute_outputs=["1"])
    after = executor.execute({"1": {"class_type": "TestConstant", "inputs": {"value": 2}}}, "after", execute_outputs=["1"])

    errors = [data for event, data in failed.status_messages if event == "execution_error"]
    assert not failed.success
    assert [(error["node_id"], error["exception_type"]) for error in errors] == [("1", "asyncio.exceptions.CancelledError")]
    assert after.success, "the executor stopped running prompts after the cancelled one"
