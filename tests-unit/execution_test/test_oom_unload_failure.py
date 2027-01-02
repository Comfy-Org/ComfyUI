import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
import nodes  # noqa: E402
from execution import PromptExecutor  # noqa: E402


class _Server:
    client_id = None
    last_node_id = None

    def send_sync(self, event, data, sid=None):
        pass


class _OOMNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"

    def run(self):
        raise torch.OutOfMemoryError("original OOM")


def test_failing_unload_after_oom_still_reports_the_node_error(monkeypatch):
    def failing_unload():
        raise RuntimeError("cannot offload")

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "OOMNode", _OOMNode)
    monkeypatch.setattr(comfy.model_management, "unload_all_models", failing_unload)
    executor = PromptExecutor(_Server(), cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})

    executor.execute({"1": {"class_type": "OOMNode", "inputs": {}}}, "prompt", {}, ["1"])

    assert executor.success is False
    event, error = executor.status_messages[-1]
    assert event == "execution_error"
    assert "original OOM" in error["exception_message"]
