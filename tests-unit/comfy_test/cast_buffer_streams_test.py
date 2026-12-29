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


def _scripted_buffers(monkeypatch, num_streams, accept_at):
    """Stream i refuses the cast buffer unless i == accept_at; record every lookup and cast_to's buffer."""
    mm = comfy.model_management
    monkeypatch.setattr(args, "cuda_malloc", False)
    monkeypatch.setattr(mm, "NUM_STREAMS", num_streams)
    monkeypatch.setattr(mm, "sync_stream", lambda device, stream: None)
    streams = [_DummyStream() for _ in range(num_streams)]
    order = iter(streams)
    monkeypatch.setattr(mm, "get_offload_stream", lambda device: next(order))
    lookups, accepted, cast_r = [], [], []

    def get_cast_buffer(stream, device, size, ref):
        lookups.append(streams.index(stream))
        if lookups[-1] == accept_at:
            buf = torch.empty(size, dtype=torch.uint8, device=device)
            accepted.append(buf)
            return buf
        return None

    real_cast_to = mm.cast_to

    def cast_to(weight, *a, r=None, **kw):
        cast_r.append(r)
        return real_cast_to(weight, *a, r=r, **kw)

    monkeypatch.setattr(mm, "get_cast_buffer", get_cast_buffer)
    monkeypatch.setattr(mm, "cast_to", cast_to)
    return lookups, accepted, cast_r


def _cast(m):
    m.comfy_cast_weights = True
    return comfy.ops.cast_bias_weight(m, None, dtype=torch.float32, device=torch.device("meta"),
                                      bias_dtype=torch.float32, offloadable=True)


def test_two_rejections_then_accepted_buffer_is_used(monkeypatch):
    lookups, accepted, cast_r = _scripted_buffers(monkeypatch, num_streams=4, accept_at=2)
    weight, bias, _ = _cast(comfy.ops.disable_weight_init.Linear(64, 64))
    assert lookups == [0, 1, 2]
    assert len(accepted) == 1
    # weight and bias were cast into views of the accepted buffer, not fresh allocations
    assert all(r is not None for r in cast_r)
    # data_ptr() is 0 for every meta tensor, so compare the storages themselves
    assert all(r.untyped_storage()._cdata == accepted[0].untyped_storage()._cdata for r in cast_r)
    assert torch.empty(1, device="meta").untyped_storage()._cdata != accepted[0].untyped_storage()._cdata
    assert weight.shape == (64, 64) and bias.shape == (64,)


def test_all_streams_reject_falls_back_to_normal_allocation(monkeypatch):
    lookups, accepted, cast_r = _scripted_buffers(monkeypatch, num_streams=3, accept_at=None)
    weight, bias, _ = _cast(comfy.ops.disable_weight_init.Linear(64, 64))
    assert lookups == [0, 1, 2]
    assert accepted == []
    assert cast_r == [None, None]
    assert weight.shape == (64, 64) and bias.shape == (64,)
