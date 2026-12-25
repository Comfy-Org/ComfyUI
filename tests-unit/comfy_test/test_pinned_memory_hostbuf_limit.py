"""Tests for pinned_memory avoiding HostBuffer.extend calls past reserved capacity (#18234)."""

from types import SimpleNamespace

import torch
from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.pinned_memory as pinned_memory
import comfy.model_management as model_management
import comfy.memory_management as memory_management


class _FakeHostBuffer:
    def __init__(self, initial_size=0, prewarm=0, max_grow_size=0, fail_at=None):
        self.size = initial_size
        self.prewarm = prewarm
        self.max_grow_size = max_grow_size
        self.extend_calls = []
        self.fail_at = fail_at

    def extend(self, size, reallocate=False, register=True):
        self.extend_calls.append(size)
        if self.fail_at is not None and self.size + size > self.fail_at:
            raise RuntimeError("HostBuffer.extend failed")
        self.size += size
        return 1


def _dummy_module(pin_state):
    return SimpleNamespace(
        weight=SimpleNamespace(nbytes=1024),
        bias=None,
        _pin_state=pin_state,
        __dict__={},
    )


def _patch_pin_env(monkeypatch):
    monkeypatch.setattr(model_management, "DISABLE_PINNED_MEMORY", False)
    monkeypatch.setattr(memory_management, "extra_ram_release", lambda *_: None)
    monkeypatch.setattr(model_management, "ensure_pin_budget", lambda *_, **__: True)
    monkeypatch.setattr(model_management, "ensure_pin_registerable", lambda *_, **__: True)
    monkeypatch.setattr(memory_management, "vram_aligned_size", lambda *_: 1024)


def test_create_pin_state_entry_sets_reserved_limit(monkeypatch):
    fake_instances = []

    def _fake_ctor(size, prewarm=0, max_grow_size=0, mark_cold=True):
        hb = _FakeHostBuffer(size, prewarm, max_grow_size)
        fake_instances.append(hb)
        return hb

    monkeypatch.setattr(pinned_memory.comfy_aimdo.host_buffer, "HostBuffer", _fake_ctor)
    entry = pinned_memory.create_pin_state_entry(8 * 1024, 32 * 1024)
    assert entry[0] is fake_instances[0]
    assert entry[0]._comfy_reserved_limit == 40 * 1024


def test_pin_memory_steals_before_exceeding_reserved_limit(monkeypatch):
    _patch_pin_env(monkeypatch)
    hostbuf = _FakeHostBuffer(initial_size=4096)
    hostbuf._comfy_reserved_limit = 4096
    pin_state = {
        "writable": False,
        "patches-loaded": (hostbuf, [], [-1], [0], [0], {}),
    }
    module = _dummy_module(pin_state)

    steal_calls = []
    monkeypatch.setattr(
        pinned_memory,
        "_steal_pin",
        lambda *args: steal_calls.append(args) or True,
    )

    result = pinned_memory.pin_memory(module, subset="patches-loaded", size=1024)
    assert result is True
    assert hostbuf.extend_calls == []
    assert len(steal_calls) == 1


def test_pin_memory_records_reserved_limit_on_runtime_error(monkeypatch):
    _patch_pin_env(monkeypatch)
    hostbuf = _FakeHostBuffer(initial_size=4096, fail_at=4096)
    pin_state = {
        "writable": False,
        "patches-loaded": (hostbuf, [], [-1], [0], [0], {}),
    }
    steal_calls = []
    monkeypatch.setattr(
        pinned_memory,
        "_steal_pin",
        lambda *args: steal_calls.append(args) or False,
    )

    m1 = _dummy_module(pin_state)
    assert pinned_memory.pin_memory(m1, subset="patches-loaded", size=1024) is False
    assert hostbuf.extend_calls == [1024]
    assert hostbuf._comfy_reserved_limit == 5119

    # Subsequent attempt >= 5120 skips hostbuf.extend cleanly and delegates to _steal_pin.
    m2 = _dummy_module(pin_state)
    assert pinned_memory.pin_memory(m2, subset="patches-loaded", size=1024) is False
    assert hostbuf.extend_calls == [1024]
    assert len(steal_calls) == 2
