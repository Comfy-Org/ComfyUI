from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args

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


class FlagQueue(Queue):
    """Receives the flags while the first prompt runs, like a POST /free during a batch."""

    def __init__(self, flags, **kwargs) -> None:
        super().__init__(**kwargs)
        self.pending_flags = dict(flags)
        self.flags = {}

    def task_done(self, *args, **kwargs) -> None:
        super().task_done(*args, **kwargs)
        self.flags, self.pending_flags = self.pending_flags, {}

    def get_flags(self):
        flags, self.flags = self.flags, {}
        return flags


def test_prompt_worker_unloads_models_between_prompts_while_queued(monkeypatch) -> None:
    unloaded: list[bool] = []
    unloaded_during_prompt: list[bool] = []

    class RecordingExecutor(Executor):
        async def execute_async(self, *args, **kwargs) -> Run:
            unloaded_during_prompt.append(bool(unloaded))
            return Run()

    monkeypatch.setattr(main.execution, "PromptExecutor", RecordingExecutor)
    monkeypatch.setattr(main.time, "perf_counter", lambda: 1.0)
    monkeypatch.setattr(main.comfy.model_management, "unload_all_models", lambda: unloaded.append(True))
    seen: list[bool] = []
    queue = FlagQueue({"unload_models": True}, queued_after_first=1, on_second_get=lambda: seen.append(bool(unloaded)))

    with pytest.raises(LoopEscape, match="^prompt worker requested a second item$"):
        main.prompt_worker(queue, Server(), AssetManager())

    # Nothing was unloaded before or during the first prompt; the flag that arrived while it
    # ran is handled before the next queued prompt starts.
    assert unloaded_during_prompt == [False]
    assert seen == [True]


def test_prompt_worker_collects_garbage_between_prompts_while_queued(monkeypatch) -> None:
    monkeypatch.setattr(main.execution, "PromptExecutor", Executor)
    # Past the 10 s GC interval, so the finished prompt triggers a collection.
    monkeypatch.setattr(main.time, "perf_counter", lambda: 100.0)
    collections: list[bool] = []
    monkeypatch.setattr(main.gc, "collect", lambda *args: collections.append(True))
    asset_manager = AssetManager()
    seen: list[tuple[bool, bool]] = []
    queue = Queue(queued_after_first=1, on_second_get=lambda: seen.append((bool(collections), asset_manager.paused)))

    with pytest.raises(LoopEscape, match="^prompt worker requested a second item$"):
        main.prompt_worker(queue, Server(), asset_manager)

    # Collected before the next prompt, while the asset scan stays paused for the queued prompts.
    assert seen == [(True, True)]
