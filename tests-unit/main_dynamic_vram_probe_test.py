"""Regression tests for DynamicVRAM ModelVBAR availability probing."""

import logging

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.memory_management
import comfy_aimdo.model_vbar


def test_probe_dynamic_vram_vbar_allocates_and_closes_per_device(monkeypatch):
    events = []

    class _FakeVBAR:
        def __init__(self, size, device_index):
            events.append(("init", size, device_index))

        def close(self):
            events.append(("close",))

    monkeypatch.setattr(comfy_aimdo.model_vbar, "ModelVBAR", _FakeVBAR)
    devices = [torch.device("cuda", 0), torch.device("cuda", 1)]
    assert comfy.memory_management.probe_dynamic_vram_vbar(devices) is True
    assert events == [
        ("init", 32 * 1024 * 1024, 0),
        ("close",),
        ("init", 32 * 1024 * 1024, 1),
        ("close",),
    ]


def test_probe_dynamic_vram_vbar_returns_false_and_warns_on_vmm_failure(monkeypatch, caplog):
    def _failing_vbar(size, device_index):
        raise MemoryError("VBAR allocation failed")

    monkeypatch.setattr(comfy_aimdo.model_vbar, "ModelVBAR", _failing_vbar)
    with caplog.at_level(logging.WARNING):
        result = comfy.memory_management.probe_dynamic_vram_vbar([torch.device("cuda", 0)])

    assert result is False
    assert "VBAR allocation failed" in caplog.text
    assert "Falling back to legacy ModelPatcher" in caplog.text
