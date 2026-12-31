import asyncio

from execution import CacheSet, CacheType, PromptExecutor


class _DummyServer:
    def __init__(self) -> None:
        self.client_id = None
        self.last_node_id = None
        self.sent: list = []

    def send_sync(self, event, payload, client_id) -> None:
        self.sent.append((event, payload))


def test_cache_set_accepts_none_cache_args():
    lru_caches = CacheSet(cache_type=CacheType.LRU, cache_args=None)
    ram_caches = CacheSet(cache_type=CacheType.RAM_PRESSURE, cache_args=None)

    assert len(lru_caches.all) == 2
    assert len(ram_caches.all) == 2


def test_prompt_executor_defaults_and_omitted_ram_keys():
    executor_default = PromptExecutor(_DummyServer())
    run_default = asyncio.run(executor_default.execute_async({}, "prompt-default", {}, []))
    assert run_default.success is True

    executor_lru_none = PromptExecutor(_DummyServer(), cache_type=CacheType.LRU)
    run_lru_none = asyncio.run(executor_lru_none.execute_async({}, "prompt-lru-none", {}, []))
    assert run_lru_none.success is True

    executor_lru_only = PromptExecutor(_DummyServer(), cache_type=CacheType.LRU, cache_args={"lru": 4})
    run_lru_only = asyncio.run(executor_lru_only.execute_async({}, "prompt-lru-only", {}, []))
    assert run_lru_only.success is True
