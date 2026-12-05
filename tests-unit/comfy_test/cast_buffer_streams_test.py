import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402


class _DummyStream:
    def wait_stream(self, stream):
        pass

    def synchronize(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def legacy_streams(monkeypatch):
    mm = comfy.model_management
    monkeypatch.setattr(args, "cuda_malloc", False)
    monkeypatch.setattr(mm, "new_stream", lambda device: _DummyStream())
    monkeypatch.setattr(mm, "current_stream", lambda device: None)
    monkeypatch.setattr(mm, "sync_stream", lambda device, stream: None)
    monkeypatch.setattr(mm, "STREAMS", {})
    monkeypatch.setattr(mm, "stream_counters", {})
    monkeypatch.setattr(mm, "STREAM_CAST_BUFFERS", {})
    monkeypatch.setattr(mm, "LARGEST_CASTED_WEIGHT", (None, 0))

    def set_streams(n):
        monkeypatch.setattr(mm, "NUM_STREAMS", n)

    return set_streams


@pytest.mark.parametrize("num_streams,layers", [(2, 2), (2, 3), (3, 4), (4, 2), (4, 5), (5, 3), (8, 2), (8, 4)])
def test_largest_weight_cast_with_many_offload_streams(legacy_streams, num_streams, layers):
    legacy_streams(num_streams)
    ops = comfy.ops.disable_weight_init
    modules = [ops.Linear(512, 512)] + [ops.Linear(64, 64) for _ in range(layers - 1)]
    for m in modules:
        m.comfy_cast_weights = True

    device = torch.device("meta")
    for _ in range(4):
        for m in modules:
            weight, bias, _ = comfy.ops.cast_bias_weight(m, None, dtype=torch.float32, device=device,
                                                         bias_dtype=torch.float32, offloadable=True)
            assert weight.shape == m.weight.shape
            assert bias.shape == m.bias.shape
            assert weight.device == device
