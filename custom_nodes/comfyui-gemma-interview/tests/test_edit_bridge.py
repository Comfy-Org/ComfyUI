import asyncio
from contextlib import aclosing
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import ClientConnectionError

import test_http_lifecycle


class EditBridgeTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = test_http_lifecycle.HttpLifecycleTests.asyncSetUp
    asyncTearDown = test_http_lifecycle.HttpLifecycleTests.asyncTearDown

    async def collect(self, **options):
        async with aclosing(self.module.edit_events("Fill the plan.", "{}", session_id="planner", **options)) as events:
            return [event async for event in events]

    def configure(self, remote):
        self.remote.stop()
        self.remote = patch.object(self.module.gemma_remote, "settings", return_value={"remote": True} if remote else None)
        self.remote.start()
        self.addCleanup(self.remote.stop)
        self.module.model_names = lambda: [self.module.gemma_remote.MODEL_NAME]
        self.requests = []
        self.module.validate_turn = lambda data: self.requests.append(data) or data
        self.module.PromptServer.instance.prompt_queue = SimpleNamespace(get_tasks_remaining=lambda: 0)

    async def test_local_uses_existing_model_releases_worker_and_preserves_edit_contract(self):
        self.configure(False)
        self.gate.set()
        result = await self.collect()
        self.assertEqual(result[-1]["type"], "result")
        self.assertEqual(self.requests[0]["model"], self.module.gemma_remote.MODEL_NAME)
        self.assertTrue(self.requests[0]["release_after"])
        self.assertEqual(self.requests[0]["draft"]["interview_mode"], "edit")
        self.assertEqual(self.closed, ["planner"])
        self.assertFalse(self.module.turn_lock.locked())
        self.assertIsNone(self.module.active_session)

    async def test_remote_uses_shared_lock_without_unloading_resident_model(self):
        self.configure(True)
        task = asyncio.create_task(self.collect())
        await asyncio.sleep(0)
        self.assertTrue(self.module.turn_lock.locked())
        self.assertEqual(self.module.active_session, "planner")
        self.assertIs(self.module.active_turn, task)
        self.gate.set()
        await task
        self.assertFalse(self.requests[0]["release_after"])
        self.assertEqual(self.closed, [])

    async def test_structured_workflow_rules_are_added_only_after_turn_validation(self):
        self.configure(False)
        self.gate.set()
        captured = []
        original = self.module.runtime.events
        async def events(config, owner, **options):
            captured.append(config)
            async for event in original(config, owner, **options):
                yield event
        self.module.runtime.events = events
        await self.collect(structured_output=True)
        self.assertTrue(captured[0]["draft"]["_workflow_structured_output"])
        self.assertIn("WORKFLOW STRUCTURED OUTPUT", captured[0]["structured_output_rules"])
        self.assertEqual(captured[0]["draft"]["positive_prompt"], "{}")

    async def test_local_queue_activity_prevents_inference(self):
        self.configure(False)
        self.module.PromptServer.instance.prompt_queue.get_tasks_remaining = lambda: 1
        with self.assertRaisesRegex(RuntimeError, "생성"):
            await self.collect()
        self.assertEqual(self.requests, [])
        self.assertFalse(self.module.turn_lock.locked())

    async def test_cpu_phone_write_allowed_beside_busy_queue(self):
        self.configure(False)
        self.gate.set()
        self.module.PromptServer.instance.prompt_queue.get_tasks_remaining = lambda: 1
        result = await self.collect(n_gpu_layers=0, allow_local_fallback=True)
        self.assertEqual(result[-1]["type"], "result")
        self.module.model_management.unload_all_models.assert_not_called()
        self.assertFalse(self.module.turn_lock.locked())

    async def test_existing_interview_is_not_cancelled_or_replaced(self):
        self.configure(True)
        async with self.module.turn_lock:
            with self.assertRaisesRegex(RuntimeError, "인터뷰"):
                await self.collect()
        self.assertEqual(self.requests, [])

    async def test_cancel_releases_local_runtime_and_shared_owner(self):
        self.configure(False)
        task = asyncio.create_task(self.collect())
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.closed, ["planner"])
        self.assertFalse(self.module.turn_lock.locked())
        self.assertIsNone(self.module.active_turn)

    async def test_cancel_closes_remote_stream_without_unloading_the_mac(self):
        self.configure(True)
        entered, closed = asyncio.Event(), asyncio.Event()
        async def events(config, owner):
            try:
                entered.set()
                await asyncio.Future()
                yield {}
            finally:
                closed.set()
        self.module.runtime.events = events
        task = asyncio.create_task(self.collect())
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(self.closed, [])
        self.assertFalse(self.module.turn_lock.locked())
        self.assertIsNone(self.module.active_turn)

    def fallback_fixture(self):
        self.configure(True)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.module.MODEL_DIR = Path(folder.name)
        model = self.module.MODEL_DIR / self.module.gemma_remote.MODEL_NAME
        model.parent.mkdir(parents=True)
        model.touch()
        self.probe = AsyncMock(return_value={"loaded": True})
        self.probe_patch = patch.object(self.module.gemma_remote, "async_status", self.probe)
        self.probe_patch.start()
        self.addCleanup(self.probe_patch.stop)
        self.routes = []
        original = self.module.runtime.events
        async def events(config, owner, *, force_local=False):
            self.routes.append((force_local, config["release_after"]))
            async for event in original(config, owner):
                yield event
        self.module.runtime.events = events
        self.gate.set()
        return model

    async def test_unreachable_mac_uses_local_without_changing_connection(self):
        self.fallback_fixture()
        self.probe.side_effect = TimeoutError()
        result = await self.collect(allow_local_fallback=True)
        self.assertEqual(result[-1]["type"], "result")
        self.assertEqual(self.routes, [(True, True)])
        self.assertEqual(self.closed, ["planner"])
        self.assertTrue(self.module.gemma_remote.settings())
        self.assertFalse(self.module.turn_lock.locked())
        self.module.model_management.unload_all_models.assert_called_once()
        self.module.model_management.soft_empty_cache.assert_called_once()

    async def test_available_mac_is_preferred_and_not_unloaded(self):
        self.fallback_fixture()
        await self.collect(allow_local_fallback=True)
        self.assertEqual(self.routes, [(False, False)])
        self.assertEqual(self.closed, [])
        self.probe.assert_awaited_once()
        self.module.model_management.unload_all_models.assert_not_called()

    async def test_fallback_does_not_start_while_unrelated_generation_runs(self):
        self.fallback_fixture()
        self.probe.side_effect = TimeoutError()
        self.module.PromptServer.instance.prompt_queue.get_tasks_remaining = lambda: 1
        with self.assertRaisesRegex(RuntimeError, "생성"):
            await self.collect(allow_local_fallback=True)
        self.assertEqual(self.routes, [])
        self.module.model_management.unload_all_models.assert_not_called()

    async def test_own_queued_planner_may_use_local(self):
        self.fallback_fixture()
        self.probe.side_effect = TimeoutError()
        self.module.PromptServer.instance.prompt_queue = SimpleNamespace(
            get_tasks_remaining=lambda: 2,
            get_current_queue=lambda: ([(1, "own-prompt", {}, {}, [])], [(2, "next-prompt", {}, {}, [])]),
        )
        await self.collect(allow_local_fallback=True, queued_prompt_id="own-prompt")
        self.assertEqual(self.routes, [(True, True)])
        self.assertEqual(self.closed, ["planner"])

    async def test_other_queued_prompt_cannot_bypass_local_guard(self):
        self.fallback_fixture()
        self.probe.side_effect = TimeoutError()
        self.module.PromptServer.instance.prompt_queue = SimpleNamespace(
            get_tasks_remaining=lambda: 1,
            get_current_queue=lambda: ([(1, "unrelated-prompt", {}, {}, [])], []),
        )
        with self.assertRaisesRegex(RuntimeError, "생성"):
            await self.collect(allow_local_fallback=True, queued_prompt_id="own-prompt")
        self.assertEqual(self.routes, [])

    async def test_cancel_during_mac_probe_never_starts_local(self):
        self.fallback_fixture()
        entered = asyncio.Event()
        async def probe(config):
            entered.set()
            await asyncio.Future()
        self.probe.side_effect = probe
        task = asyncio.create_task(self.collect(allow_local_fallback=True))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.routes, [])
        self.assertFalse(self.module.turn_lock.locked())
        self.assertIsNone(self.module.active_turn)

    async def test_mac_auth_error_does_not_silently_fallback(self):
        self.fallback_fixture()
        self.probe.side_effect = RuntimeError("맥북 Gemma 상태 확인 실패: HTTP 401")
        with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
            await self.collect(allow_local_fallback=True)
        self.assertEqual(self.routes, [])

    async def test_missing_local_model_does_not_launch_worker(self):
        model = self.fallback_fixture()
        model.unlink()
        self.probe.side_effect = TimeoutError()
        with self.assertRaisesRegex(RuntimeError, "기존 Gemma"):
            await self.collect(allow_local_fallback=True)
        self.assertEqual(self.routes, [])

    async def test_connection_failure_before_first_remote_event_retries_once_locally(self):
        self.fallback_fixture()
        original = self.module.runtime.events
        async def events(config, owner, *, force_local=False):
            if not force_local:
                raise ClientConnectionError("connection refused")
            async for event in original(config, owner, force_local=force_local):
                yield event
        self.module.runtime.events = events
        result = await self.collect(allow_local_fallback=True)
        self.assertEqual(result[-1]["type"], "result")
        self.assertEqual(self.routes, [(True, True)])
        self.assertEqual(self.closed, ["planner"])

    async def test_disconnect_after_remote_stream_starts_is_not_replayed_locally(self):
        self.fallback_fixture()
        calls = []
        async def events(config, owner, *, force_local=False):
            calls.append(force_local)
            yield {"type": "draft", "positive_prompt": "partial"}
            raise ClientConnectionError("connection lost")
        self.module.runtime.events = events
        with self.assertRaises(ClientConnectionError):
            await self.collect(allow_local_fallback=True)
        self.assertEqual(calls, [False])
        self.assertEqual(self.closed, [])
        self.assertFalse(self.module.turn_lock.locked())

    async def test_remote_semantic_error_is_not_replayed_locally(self):
        self.fallback_fixture()
        calls = []
        async def events(config, owner, *, force_local=False):
            calls.append(force_local)
            yield {"type": "error", "message": "invalid model output"}
        self.module.runtime.events = events
        result = await self.collect(allow_local_fallback=True)
        self.assertEqual(result[-1]["type"], "error")
        self.assertEqual(calls, [False])
        self.assertEqual(self.closed, [])

    async def test_other_callers_do_not_get_an_unrequested_failover_probe(self):
        self.fallback_fixture()
        await self.collect()
        self.probe.assert_not_awaited()
        self.assertEqual(self.routes, [(False, False)])


if __name__ == "__main__":
    unittest.main()
