"""Integration checks for the actual PromptQueue, independent of HTTP fixtures."""

import heapq
import random
from types import SimpleNamespace

import torch
from comfy.cli_args import args
from comfy_execution.jobs import CANCEL_PENDING, CANCEL_RUNNING, cancel_job

if not torch.cuda.is_available():
    args.cpu = True

from execution import PromptQueue


def make_queue():
    updates = []
    interrupts = []
    queue = PromptQueue(
        SimpleNamespace(queue_updated=lambda: updates.append(queue.get_tasks_remaining()))
    )
    queue.interrupt_prompt = interrupts.append
    return queue, updates, interrupts


def test_batch_cancel_no_payload_copy():
    class Payload:
        def __deepcopy__(self, memo):
            raise AssertionError("Cancellation should only read ids")

    queue, updates, interrupts = make_queue()
    queue.queue = [(i, str(i), Payload()) for i in range(10)]
    queue.currently_running = {0: (10, "2", Payload())}
    assert queue.cancel_jobs(["2", "4", "4", "1", "missing"])
    assert updates == [10, 9]
    assert interrupts == ["2"]
    assert not queue.cancel_jobs(["1", "4"])
    assert [heapq.heappop(queue.queue)[0] for _ in range(8)] == [0, 2, 3, 5, 6, 7, 8, 9]


def test_batch_cancel_empty():
    queue, updates, interrupts = make_queue()
    assert not queue.cancel_jobs([])
    assert not queue.cancel_jobs(["unknown"])
    assert not updates and not interrupts


def test_batch_cancel_matches_ordered_requests():
    rng = random.Random(18207)
    for _ in range(1000):
        queue, updates, interrupts = make_queue()
        baseline, _, expected = make_queue()
        ids = [str(i) for i in range(20)]
        jobs = [(i, rng.choice(ids), {"node": i}) for i in range(rng.randrange(36))]
        rng.shuffle(jobs)
        heapq.heapify(jobs)
        for q in (queue, baseline):
            q.queue = list(jobs)
            q.currently_running = {1: (37, "0"), 2: (38, "1")}
            q.history = {"2": {}, "finished": {}}

        requests = rng.choices([*ids, "finished", "unknown"], k=rng.randrange(20))
        cancelled = False

        def remove(prompt_id, baseline=baseline):
            return baseline.delete_queue_item(lambda item: item[1] == prompt_id)

        for prompt_id in requests:
            result = cancel_job(
                prompt_id,
                *baseline.get_current_queue_volatile(),
                baseline.history,
                baseline.interrupt_if_running,
                remove,
            )
            if result in (CANCEL_RUNNING, CANCEL_PENDING):
                cancelled = True

        assert queue.cancel_jobs(requests) == cancelled
        assert interrupts == expected
        assert queue.currently_running == baseline.currently_running
        assert queue.history == baseline.history
        assert queue.queue == baseline.queue
        if updates:
            assert updates[-1] == baseline.get_tasks_remaining()


def test_later_cancel_keeps_the_same_duplicate():
    queue, _, _ = make_queue()
    queue.queue = [(0, "a"), (1, "b"), (4, "dup"), (2, "c"), (3, "dup")]
    assert queue.cancel_jobs(["a", "b"])
    assert queue.cancel_jobs(["dup"])
    assert sorted(queue.queue) == [(2, "c"), (4, "dup")]


def test_duplicate_arrival_after_partial_batch():
    queue, _, _ = make_queue()
    queue.queue = [(i, str(i)) for i in [0, 1, 4, 2, 3]]
    assert queue.cancel_jobs(["0", "1"])
    heapq.heappush(queue.queue, (3.5, "3"))
    assert queue.cancel_jobs(["3"])
    assert sorted(queue.queue) == [(2, "2"), (3.5, "3"), (4, "4")]


def test_full_batch_counts_copies_and_publishes_once():
    queue, updates, interrupts = make_queue()
    queue.queue = [(0, "dup"), (1, "dup"), (2, "b")]
    queue.currently_running = {1: (3, "running")}
    assert queue.cancel_jobs(["running", "dup", "b", "dup", "running"])
    assert not queue.queue
    assert interrupts == ["running", "running"]
    assert updates == [1]
