import asyncio
from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args
from comfy_execution.jobs import CANCEL_RUNNING, cancel_job, get_all_jobs, get_job
from comfy_execution.utils import set_async_pending

# Must precede the import: comfy.model_management picks its device at import time, and a CUDA
# build with no driver raises there.
_original_cpu = args.cpu
if not torch.cuda.is_available():
    args.cpu = True
try:
    import main
finally:
    args.cpu = _original_cpu

class LoopEscape(Exception):
    pass


class Queue:
    def __init__(
        self,
        completion_error: RuntimeError | None = None,
        queued_after_first: int = 1,
        on_second_get=None,
    ) -> None:
        self.completion_error = completion_error
        # Prompts still waiting once the first is taken; tests opt in to an idle queue.
        self.queued = queued_after_first
        self.running = 0
        self.on_second_get = on_second_get
        self.get_calls = 0

    def get(self, timeout=None):
        self.get_calls += 1
        if self.get_calls > 1:
            if self.on_second_get is not None:
                self.on_second_get()
            raise LoopEscape("prompt worker requested a second item")
        self.running = 1
        return (0, "prompt-id", {}, {}, [], {}), 1

    def get_tasks_remaining(self) -> int:
        # Like PromptQueue: queued plus running, and the running prompt only leaves in task_done.
        return self.queued + self.running

    def task_done(self, *args, **kwargs) -> None:
        if self.completion_error is not None:
            raise self.completion_error
        self.running = 0

    def get_flags(self):
        return {}

    def set_pending(self, prompt_id, pending):
        pass


class Server:
    last_prompt_id = None
    client_id = None

    def __init__(self) -> None:
        self.workflow_metadata = {}


class AssetManager:
    def __init__(self, resume_error: RuntimeError | None = None) -> None:
        self.paused = False
        self.resume_error = resume_error

    def pause_background_scan(self) -> None:
        self.paused = True

    def resume_background_scan(self) -> None:
        self.paused = False
        if self.resume_error is not None:
            raise self.resume_error


class Run:
    history_result = {}
    success = True
    status_messages = []
    client_id = None


class Executor:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def interrupt(self, prompt_id=None) -> None:
        pass

    async def wait_for_start(self) -> None:
        pass

    async def execute_async(self, *args, **kwargs) -> Run:
        return Run()


class ExecuteFailureExecutor(Executor):
    async def execute_async(self, *args, **kwargs) -> Run:
        raise RuntimeError("forced execute failure")


def test_prompt_worker_resumes_background_scan_when_execute_raises(monkeypatch) -> None:
    monkeypatch.setattr(main.execution, "PromptExecutor", ExecuteFailureExecutor)
    asset_manager = AssetManager()

    with pytest.raises(RuntimeError, match="^forced execute failure$"):
        main.prompt_worker(Queue(), Server(), asset_manager)

    assert asset_manager.paused is False


def test_prompt_worker_resumes_background_scan_when_completion_raises(monkeypatch) -> None:
    monkeypatch.setattr(main.execution, "PromptExecutor", Executor)
    asset_manager = AssetManager()

    with pytest.raises(RuntimeError, match="^forced completion failure$"):
        main.prompt_worker(
            Queue(completion_error=RuntimeError("forced completion failure")),
            Server(),
            asset_manager,
        )

    assert asset_manager.paused is False


def test_prompt_worker_preserves_execute_error_when_resume_raises(monkeypatch) -> None:
    monkeypatch.setattr(main.execution, "PromptExecutor", ExecuteFailureExecutor)
    asset_manager = AssetManager(resume_error=RuntimeError("forced resume failure"))

    with pytest.raises(RuntimeError, match="^forced execute failure$"):
        main.prompt_worker(Queue(), Server(), asset_manager)

    assert asset_manager.paused is False


def test_prompt_worker_resumes_scan_when_later_iteration_raises_before_gc(monkeypatch) -> None:
    monkeypatch.setattr(main.execution, "PromptExecutor", Executor)
    clock = iter((1.0, 2.0, 2.0))
    monkeypatch.setattr(main.time, "perf_counter", lambda: next(clock))
    asset_manager = AssetManager()
    queue = Queue()

    with pytest.raises(LoopEscape, match="^prompt worker requested a second item$"):
        main.prompt_worker(queue, Server(), asset_manager)

    assert queue.get_calls == 2
    assert asset_manager.paused is False


def _paused_when_the_worker_asks_for_the_next_prompt(monkeypatch, queued_after_first: int) -> list[bool]:
    monkeypatch.setattr(main.execution, "PromptExecutor", Executor)
    # The clock never reaches the 10 s GC interval, so only the idle check can resume the scan.
    monkeypatch.setattr(main.time, "perf_counter", lambda: 1.0)
    asset_manager = AssetManager()
    seen: list[bool] = []
    queue = Queue(queued_after_first=queued_after_first, on_second_get=lambda: seen.append(asset_manager.paused))

    with pytest.raises(LoopEscape, match="^prompt worker requested a second item$"):
        main.prompt_worker(queue, Server(), asset_manager)

    return seen


def test_prompt_worker_resumes_scan_once_the_queue_is_empty(monkeypatch) -> None:
    assert _paused_when_the_worker_asks_for_the_next_prompt(monkeypatch, queued_after_first=0) == [False]


def test_prompt_worker_keeps_scan_paused_while_prompts_are_queued(monkeypatch) -> None:
    assert _paused_when_the_worker_asks_for_the_next_prompt(monkeypatch, queued_after_first=1) == [True]


def test_final_executing_event_has_workflow_metadata(monkeypatch):
    server = Mock(workflow_metadata={})
    queue = main.execution.PromptQueue(server)
    queue.put((0, "prompt-id", {}, {"workflow_metadata": {"workflow_id": "workflow"}}, [], {}))
    monkeypatch.setattr(main.execution, "PromptExecutor", Executor)
    monkeypatch.setattr(Run, "client_id", "client")

    def send(event, data, sid):
        assert (event, data, sid) == ("executing", {"node": None, "prompt_id": "prompt-id"}, "client")
        assert server.workflow_metadata[data["prompt_id"]] == {"workflow_id": "workflow"}
        raise LoopEscape

    server.send_sync.side_effect = send
    with pytest.raises(LoopEscape):
        main.prompt_worker(queue, server, AssetManager())
    assert server.workflow_metadata == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error"])
async def test_blocked_run_reports_pending_and_resumes(monkeypatch, outcome):
    ready = asyncio.Event()
    blocked = asyncio.Event()
    calls = []

    class AsyncOutput:
        RETURN_TYPES = ()
        FUNCTION = "execute"
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        async def execute(self):
            calls.append("async")
            set_async_pending(True)
            try:
                await ready.wait()
            finally:
                set_async_pending(False)
            if outcome == "error":
                raise ValueError("async failure")
            return ()

    class ImmediateOutput(AsyncOutput):
        def execute(self):
            assert not queue.pending_runs
            calls.append("immediate")
            return ()

    monkeypatch.setitem(main.nodes.NODE_CLASS_MAPPINGS, "TestAsyncOutput", AsyncOutput)
    monkeypatch.setitem(main.nodes.NODE_CLASS_MAPPINGS, "TestImmediateOutput", ImmediateOutput)
    server = Mock(last_node_id=None, sockets_metadata={})
    queue = main.execution.PromptQueue(server)
    executor = main.execution.PromptExecutor(
        server, cache_type=main.execution.CacheType.NONE, cache_args={"ram": 0, "ram_inactive": 0}
    )
    executor.on_pending = queue.set_pending
    queue.interrupt_prompt = executor.interrupt
    prompt = {
        "1": {"class_type": "TestAsyncOutput", "inputs": {}},
        "2": {"class_type": "TestImmediateOutput", "inputs": {}},
    }
    queue.put((0, "blocked-job", prompt, {}, ["1", "2"], {}))
    _, item_id = queue.get()
    queue.put((1, "queued-job", {}, {}, [], {}))

    def snapshot():
        running, pending = queue.get_current_queue_status()
        return [item[:5] for item in running], [item[:5] for item in pending]

    states = []

    def queue_updated():
        states.append(get_job("blocked-job", *snapshot(), {})["status"])
        if queue.pending_runs:
            assert "immediate" in calls
            blocked.set()

    server.queue_updated.side_effect = queue_updated
    task = asyncio.create_task(executor.execute_async(prompt, "blocked-job", execute_outputs=["1", "2"]))
    try:
        await asyncio.wait_for(blocked.wait(), 5)
        assert states == ["pending"]
        assert get_job("blocked-job", *snapshot(), {})["status"] == "pending"
        jobs, total = get_all_jobs(*snapshot(), {}, status_filter=["pending"])
        assert total == 2
        assert {job["id"] for job in jobs} == {"blocked-job", "queued-job"}
        assert get_all_jobs(*snapshot(), {}, status_filter=["in_progress"]) == ([], 0)
        assert queue.get_tasks_remaining() == 2
        running, queued = queue.get_current_queue()
        assert [item[1] for item in running] == ["blocked-job"]
        assert [item[1] for item in queued] == ["queued-job"]
        ready.set()
        run = await asyncio.wait_for(task, 5)
        assert run.success == (outcome == "success")
        assert states == ["pending", "in_progress"]
        assert calls.count("async") == 1
        assert not queue.pending_runs
        server.queue_updated.side_effect = None
        queue.task_done(item_id, run.history_result, main.execution.PromptQueue.ExecutionStatus(
            "success" if run.success else "error", run.success, run.status_messages
        ), process_item=lambda item: item[:5])
        assert get_job("blocked-job", *snapshot(), queue.get_history())["status"] == {
            "success": "completed", "error": "failed"
        }[outcome]
        assert queue.get_tasks_remaining() == 1
    finally:
        ready.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_cancel_blocked_job_interrupts_and_completion_clears_state():
    queue = main.execution.PromptQueue(Mock())
    queue.interrupt_prompt = Mock()
    queue.put((0, "blocked-job", {}, {}, [], {}))
    _, item_id = queue.get()
    queue.set_pending("blocked-job", True)
    running, queued = queue.get_current_queue()
    assert cancel_job(
        "blocked-job", running, queued, {}, queue.interrupt_if_running,
        lambda prompt_id: queue.delete_queue_item(lambda item: item[1] == prompt_id),
    ) == CANCEL_RUNNING
    queue.interrupt_prompt.assert_called_once_with("blocked-job")
    queue.task_done(item_id, {}, main.execution.PromptQueue.ExecutionStatus(
        "error", False, [("execution_interrupted", {"prompt_id": "blocked-job"})]
    ), process_item=lambda item: item[:5])
    assert not queue.pending_runs
    assert queue.get_current_queue_status() == ([], [])
    assert get_job("blocked-job", [], [], queue.get_history())["status"] == "cancelled"


@pytest.mark.asyncio
async def test_all_batched_async_yields_must_be_pending(monkeypatch):
    start_pending = [asyncio.Event(), asyncio.Event()]
    entered_pending = [asyncio.Event(), asyncio.Event()]
    resume = [asyncio.Event(), asyncio.Event()]
    resumed = [asyncio.Event(), asyncio.Event()]
    finish = [asyncio.Event(), asyncio.Event()]

    class Values:
        RETURN_TYPES = ("INT",)
        OUTPUT_IS_LIST = (True,)
        FUNCTION = "execute"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def execute(self):
            return ([0, 1],)

    class Work:
        RETURN_TYPES = ()
        FUNCTION = "execute"
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"index": ("INT",)}}

        async def execute(self, index):
            await start_pending[index].wait()
            set_async_pending(True)
            try:
                entered_pending[index].set()
                await resume[index].wait()
            finally:
                set_async_pending(False)
            resumed[index].set()
            await finish[index].wait()
            return ()

    monkeypatch.setitem(main.nodes.NODE_CLASS_MAPPINGS, "TestValues", Values)
    monkeypatch.setitem(main.nodes.NODE_CLASS_MAPPINGS, "TestWork", Work)
    executor = main.execution.PromptExecutor(
        Mock(last_node_id=None, sockets_metadata={}),
        cache_type=main.execution.CacheType.NONE, cache_args={"ram": 0, "ram_inactive": 0},
    )
    states = []
    executor.on_pending = lambda prompt_id, pending: states.append(pending)
    prompt = {
        "1": {"class_type": "TestValues", "inputs": {}},
        "2": {"class_type": "TestWork", "inputs": {"index": ["1", 0]}},
    }
    task = asyncio.create_task(executor.execute_async(prompt, "batch", execute_outputs=["2"]))
    try:
        async with asyncio.timeout(5):
            while not executor.runs or not executor.runs[0].blocked:
                await asyncio.sleep(0)
            assert states == []
            start_pending[0].set()
            await entered_pending[0].wait()
            assert states == []
            start_pending[1].set()
            await entered_pending[1].wait()
            assert states == [True]
            resume[0].set()
            await resumed[0].wait()
            assert states == [True, False]
            finish[0].set()
            # A completed active invocation leaves only the pending invocation.
            while not executor.runs[0].pending:
                await asyncio.sleep(0)
            assert states == [True, False, True]
            resume[1].set()
            await resumed[1].wait()
            assert states == [True, False, True, False]
            finish[1].set()
            assert (await task).success
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_queue_delete_interrupts_only_pending_runs():
    queue = main.execution.PromptQueue(Mock())
    queue.interrupt_prompt = Mock()
    for number, prompt_id in enumerate(["blocked-job", "active-job"]):
        queue.put((number, prompt_id, {}, {}, [], {}))
        queue.get()
    queue.put((2, "queued-job", {}, {}, [], {}))
    queue.set_pending("blocked-job", True)

    assert not queue.delete_queue_item(lambda item: item[1] == "active-job")
    queue.interrupt_prompt.assert_not_called()
    assert queue.delete_queue_item(lambda item: item[1] == "queued-job")
    queue.interrupt_prompt.assert_not_called()
    assert queue.delete_queue_item(lambda item: item[1] == "blocked-job")
    queue.interrupt_prompt.assert_called_once_with("blocked-job")
    assert [item[1] for item in queue.get_current_queue()[0]] == ["blocked-job", "active-job"]


@pytest.mark.asyncio
async def test_queue_delete_cancels_blocked_run(monkeypatch):
    ready = asyncio.Event()
    calls = []

    class AsyncValue:
        RETURN_TYPES = ("INT",)
        FUNCTION = "execute"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        async def execute(self):
            set_async_pending(True)
            try:
                await ready.wait()
            finally:
                set_async_pending(False)
            calls.append("async")
            return (1,)

    class LaterOutput:
        RETURN_TYPES = ()
        FUNCTION = "execute"
        OUTPUT_NODE = True

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("INT",)}}

        def execute(self, value):
            calls.append("later")
            return ()

    monkeypatch.setitem(main.nodes.NODE_CLASS_MAPPINGS, "TestAsyncValue", AsyncValue)
    monkeypatch.setitem(main.nodes.NODE_CLASS_MAPPINGS, "TestLaterOutput", LaterOutput)
    server = Mock(last_node_id=None, sockets_metadata={})
    queue = main.execution.PromptQueue(server)
    executor = main.execution.PromptExecutor(
        server, cache_type=main.execution.CacheType.NONE, cache_args={"ram": 0, "ram_inactive": 0}
    )
    executor.on_pending = queue.set_pending
    queue.interrupt_prompt = executor.interrupt
    prompt = {
        "1": {"class_type": "TestAsyncValue", "inputs": {}},
        "2": {"class_type": "TestLaterOutput", "inputs": {"value": ["1", 0]}},
    }
    queue.put((0, "blocked-job", prompt, {}, ["2"], {}))
    queue.get()
    task = asyncio.create_task(executor.execute_async(prompt, "blocked-job", execute_outputs=["2"]))
    try:
        async with asyncio.timeout(5):
            while "blocked-job" not in queue.pending_runs:
                await asyncio.sleep(0)
        # POST /queue {"delete": [...]} and app mode "Cancel this run" both land here.
        assert queue.delete_queue_item(lambda item: item[1] == "blocked-job")
        ready.set()
        run = await asyncio.wait_for(task, 5)
        assert not run.success
        assert "later" not in calls
        assert any(event == "execution_interrupted" for event, _ in run.status_messages)
    finally:
        ready.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
