"""LTXVScheduler: stretch must not break the single-sigma (steps=1) schedule."""

import sys
from unittest.mock import MagicMock

import pytest
import torch

# Stub nodes/server for the import only, then restore them (same pattern as nodes_lt_test.py).
_stubs = {"nodes": MagicMock(MAX_RESOLUTION=16384), "server": MagicMock()}
_saved = {name: sys.modules.get(name) for name in _stubs}
sys.modules.update(_stubs)
try:
    from comfy_extras.nodes_lt import LTXVScheduler
finally:
    for _name, _original in _saved.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original


def _sigmas(steps, latent_shape=None, stretch=True, terminal=0.1):
    latent = None if latent_shape is None else {"samples": torch.zeros(latent_shape)}
    return LTXVScheduler.execute(steps, 2.05, 0.95, stretch, terminal, latent=latent).result[0]


@pytest.mark.parametrize(
    "latent_shape",
    [None, (1, 128, 1, 16, 16), (1, 128, 13, 32, 32), (1, 128, 7, 68, 120)],
)
def test_single_step_keeps_sigma_max_with_stretch(latent_shape):
    sigmas = _sigmas(1, latent_shape)
    assert torch.isfinite(sigmas).all(), sigmas
    assert sigmas.shape == (2,)
    assert sigmas[0].item() == pytest.approx(1.0, abs=1e-3)
    assert sigmas[-1].item() == 0.0


def test_single_step_matches_unstretched_schedule():
    shape = (1, 128, 1, 16, 16)
    assert torch.equal(_sigmas(1, shape, stretch=True), _sigmas(1, shape, stretch=False))


def test_multi_step_stretch_still_ends_at_terminal():
    sigmas = _sigmas(2, (1, 128, 1, 16, 16))
    assert torch.isfinite(sigmas).all()
    assert sigmas[0].item() == pytest.approx(1.0, abs=1e-3)
    assert sigmas[-2].item() == pytest.approx(0.1, abs=1e-4)
    assert sigmas[-1].item() == 0.0
