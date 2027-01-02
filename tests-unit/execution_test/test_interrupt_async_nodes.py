import asyncio
import contextvars
import threading
import time

import pytest

import comfy.model_management
import nodes
from execution import PromptExecutor


class Wait:
    waiting = set()
    finish = set()
    cancelled = set()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("STRING",)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    OUTPUT_NODE = True

    async def execute(self, name):
        if name == "invalid":
            raise ValueError("invalid")
        self.waiting.add(name)
        try:
            while name not in self.finish:
                if comfy.model_management.processing_interrupted():
                    raise RuntimeError("Task cancelled")
                await asyncio.sleep(0.005)
        except asyncio.CancelledError:
            self.cancelled.add(name)
            raise
        return (name,)


class Names:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "execute"

    def execute(self):
        return (["a", "invalid"],)


class ThreadWait:
    started = threading.Event()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    OUTPUT_NODE = True

    async def execute(self):
        def work():
            self.started.set()
            deadline = time.monotonic() + 5
            while not comfy.model_management.processing_interrupted() and time.monotonic() < deadline:
                time.sleep(0.005)
        await asyncio.get_running_loop().run_in_executor(None, work)
        raise RuntimeError("Task cancelled")


class InterruptThenThreadWait:
    executor = None
    release = threading.Event()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    OUTPUT_NODE = True

    async def execute(self):
        def work():
            self.release.wait(5)
            deadline = time.monotonic() + 5
            while not comfy.model_management.processing_interrupted() and time.monotonic() < deadline:
                time.sleep(0.005)
        work_done = asyncio.get_running_loop().run_in_executor(None, work)
        self.executor.interrupt("t")
        await work_done
        raise RuntimeError("Task cancelled")


class Fail:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    OUTPUT_NODE = True

    async def execute(self):
        await asyncio.sleep(0.05)
        raise RuntimeError("failed")


class InterruptDuringNode:
    executor = None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt_id": ("STRING",)}}

    RETURN_TYPES = ()
    FUNCTION = "execute"
    OUTPUT_NODE = True

    def execute(self, prompt_id):
        self.executor.interrupt(prompt_id)
        return ()


class Server:
    client_id = None
    last_node_id = None
    last_prompt_id = None

    def send_sync(self, *args, **kwargs):
        pass


@pytest.fixture(autouse=True)
def test_nodes(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestWait", Wait)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestFail", Fail)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestInterruptDuringNode", InterruptDuringNode)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestNames", Names)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestThreadWait", ThreadWait)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestInterruptThenThreadWait", InterruptThenThreadWait)
    Wait.waiting, Wait.finish, Wait.cancelled = set(), set(), set()
    ThreadWait.started.clear()
    InterruptThenThreadWait.release.clear()
    monkeypatch.setattr(comfy.model_management, "interrupt_processing_holder", None)
    monkeypatch.setattr(comfy.model_management, "interrupt_processing", False)


def new_executor():
    return PromptExecutor(Server(), cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})


def start_waiting(executor, name):
    prompt = {"wait": {"class_type": "TestWait", "inputs": {"name": name}}}
    return asyncio.create_task(executor.execute_async(prompt, name, execute_outputs=["wait"]))


async def until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(poll(), 5)


def ended(run):
    return run.status_messages[-1][0]


@pytest.mark.parametrize("prompt_id", ["a", None])
def test_interrupt_stops_a_run_waiting_on_an_async_node(prompt_id):
    async def test():
        executor = new_executor()
        task = start_waiting(executor, "a")
        await until(lambda: "a" in Wait.waiting)
        executor.interrupt(prompt_id)
        return await asyncio.wait_for(task, 5)

    run = asyncio.run(test())
    assert not run.success
    assert ended(run) == "execution_interrupted"


def interrupt_lock_is_free():
    mutex = comfy.model_management.interrupt_processing_mutex
    free = []

    def probe():
        if mutex.acquire(timeout=1):
            mutex.release()
            free.append(True)
    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return bool(free)


@pytest.mark.parametrize("holder", [False, True])
def test_interrupt_calls_wrappers_of_interrupt_current_processing(monkeypatch, holder):
    calls = []
    original = comfy.model_management.interrupt_current_processing

    def wrapper(value=True):
        calls.append((value, interrupt_lock_is_free()))
        original(value)

    monkeypatch.setattr(comfy.model_management, "interrupt_current_processing", wrapper)

    async def test():
        executor = InterruptDuringNode.executor = new_executor()
        if holder:
            prompt = {"last": {"class_type": "TestInterruptDuringNode", "inputs": {"prompt_id": "b"}}}
            return await asyncio.wait_for(executor.execute_async(prompt, "b", execute_outputs=["last"]), 5)
        task = start_waiting(executor, "a")
        await until(lambda: "a" in Wait.waiting)
        executor.interrupt("a")
        return await asyncio.wait_for(task, 5)

    run = asyncio.run(test())
    assert calls == [(True, True)]
    if not holder:
        assert ended(run) == "execution_interrupted"


def test_late_interrupt_wrapper_does_not_set_the_interrupt_flag(monkeypatch):
    executor = new_executor()
    original = comfy.model_management.interrupt_current_processing

    def wrapper(value=True):
        deadline = time.monotonic() + 5
        while executor.runs and time.monotonic() < deadline:
            time.sleep(0.005)
        original(value)

    monkeypatch.setattr(comfy.model_management, "interrupt_current_processing", wrapper)

    async def test():
        task = start_waiting(executor, "a")
        await until(lambda: "a" in Wait.waiting)
        thread = threading.Thread(target=executor.interrupt, args=("a",))
        thread.start()
        run = await asyncio.wait_for(task, 5)
        await asyncio.to_thread(thread.join)
        return run

    run = asyncio.run(test())
    assert ended(run) == "execution_interrupted"
    assert not comfy.model_management.processing_interrupted()


@pytest.mark.parametrize("interrupted,other", [("a", "b"), ("b", "a")])
def test_interrupt_reaches_only_its_own_run(interrupted, other):
    async def test():
        executor = new_executor()
        tasks = {}
        for name in ("a", "b"):
            tasks[name] = start_waiting(executor, name)
            await until(lambda: name in Wait.waiting)
        executor.interrupt(interrupted)
        stopped = await asyncio.wait_for(tasks[interrupted], 5)
        Wait.finish.add(other)
        return stopped, await asyncio.wait_for(tasks[other], 5)

    stopped, finished = asyncio.run(test())
    assert ended(stopped) == "execution_interrupted"
    assert finished.success


def test_interrupt_of_the_turn_holder_does_not_reach_a_waiting_run():
    async def test():
        executor = InterruptDuringNode.executor = new_executor()
        waiting = start_waiting(executor, "a")
        await until(lambda: "a" in Wait.waiting)
        prompt = {"last": {"class_type": "TestInterruptDuringNode", "inputs": {"prompt_id": "b"}}}
        await asyncio.wait_for(executor.execute_async(prompt, "b", execute_outputs=["last"]), 5)
        await asyncio.sleep(0.05)
        Wait.finish.add("a")
        return await asyncio.wait_for(waiting, 5)

    assert asyncio.run(test()).success


def test_failed_run_cancels_its_other_async_nodes():
    async def test():
        executor = new_executor()
        prompt = {
            "wait": {"class_type": "TestWait", "inputs": {"name": "a"}},
            "fail": {"class_type": "TestFail", "inputs": {}},
        }
        run = await asyncio.wait_for(executor.execute_async(prompt, "a", execute_outputs=["wait", "fail"]), 5)
        await until(lambda: Wait.cancelled)
        return run, set(Wait.cancelled)

    run, cancelled = asyncio.run(test())
    assert ended(run) == "execution_error"
    assert cancelled == {"a"}


def test_failed_list_item_cancels_the_items_already_started():
    async def test():
        executor = new_executor()
        prompt = {
            "names": {"class_type": "TestNames", "inputs": {}},
            "wait": {"class_type": "TestWait", "inputs": {"name": ["names", 0]}},
        }
        run = await asyncio.wait_for(executor.execute_async(prompt, "a", execute_outputs=["wait"]), 5)
        await until(lambda: Wait.cancelled)
        return run, set(Wait.cancelled)

    run, cancelled = asyncio.run(test())
    assert ended(run) == "execution_error"
    assert cancelled == {"a"}


def test_interrupt_reaches_a_thread_of_a_waiting_async_node():
    async def test():
        executor = new_executor()
        prompt = {"wait": {"class_type": "TestThreadWait", "inputs": {}}}
        task = asyncio.create_task(executor.execute_async(prompt, "t", execute_outputs=["wait"]))
        await until(ThreadWait.started.is_set)
        started = time.monotonic()
        executor.interrupt("t")
        run = await asyncio.wait_for(task, 10)
        return run, time.monotonic() - started

    run, elapsed = asyncio.run(test())
    assert ended(run) == "execution_interrupted"
    assert elapsed < 2


def test_interrupt_before_turn_release_reaches_a_thread_of_the_async_node():
    async def test():
        executor = InterruptThenThreadWait.executor = new_executor()
        prompt = {"wait": {"class_type": "TestInterruptThenThreadWait", "inputs": {}}}
        task = asyncio.create_task(executor.execute_async(prompt, "t", execute_outputs=["wait"]))
        await until(lambda: executor.runs and executor.runs[0].blocked)
        started = time.monotonic()
        InterruptThenThreadWait.release.set()
        run = await asyncio.wait_for(task, 10)
        return run, time.monotonic() - started

    run, elapsed = asyncio.run(test())
    assert ended(run) == "execution_interrupted"
    assert elapsed < 2


def test_context_of_an_ended_run_interrupts_the_next_one():
    async def test():
        executor = new_executor()
        task = start_waiting(executor, "a")
        await until(lambda: "a" in Wait.waiting)
        context = contextvars.copy_context()
        context.run(comfy.model_management.interrupt_processing_event.set, executor.runs[0].interrupted)
        executor.interrupt("a")
        await asyncio.wait_for(task, 5)
        task = start_waiting(executor, "b")
        await until(lambda: "b" in Wait.waiting)
        before = context.run(comfy.model_management.processing_interrupted)
        context.run(comfy.model_management.interrupt_current_processing)
        await asyncio.wait({task}, timeout=2)
        Wait.finish.add("b")
        await asyncio.wait_for(task, 5)
        return before, task.result().success

    assert asyncio.run(test()) == (False, False)


def test_context_of_an_ended_run_does_not_consume_the_interrupt_of_the_next_one():
    async def test():
        executor = new_executor()
        task = start_waiting(executor, "a")
        await until(lambda: "a" in Wait.waiting)
        context = contextvars.copy_context()
        context.run(comfy.model_management.interrupt_processing_event.set, executor.runs[0].interrupted)
        Wait.finish.add("a")
        await asyncio.wait_for(task, 5)
        comfy.model_management.interrupt_current_processing()
        with pytest.raises(comfy.model_management.InterruptProcessingException):
            context.run(comfy.model_management.throw_exception_if_processing_interrupted)
        return comfy.model_management.processing_interrupted()

    assert asyncio.run(test())
