import contextlib
import threading

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ldm.minimax.vae as vae  # noqa: E402


class Stream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)

    def record_event(self):
        return "ready"


@pytest.fixture
def overlapped(monkeypatch):
    """Run the threaded path with CPU tensors."""
    stream = Stream()
    monkeypatch.setattr(vae.FrameWriter, "_can_overlap", lambda self, frames: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    return stream


def decoder(frames_per_token=4):
    model = vae.MiniMaxH3VideoVAE.__new__(vae.MiniMaxH3VideoVAE)
    torch.nn.Module.__init__(model)
    model.tokens_chunk_size, model.vae_ratio_t, model.vae_ratio = 5, frames_per_token, 2
    model.token_drop, model.token_overlap, model.clip_length = 3, 2, 17
    model.frame_pre_padding, model.frame_overlap = 3, 5
    model.noncausal = False
    model.decoder = type("Decoder", (), {"out_channels": 3})()
    model._adaptive_decode = lambda z: z[:, :3].repeat_interleave(4, 2).repeat_interleave(2, 3).repeat_interleave(2, 4)
    model._finalize_pixels = lambda part: part.float() * 1.0
    return model


def expected_output(model, z):
    """Straightforward version: decode every window, blend the overlaps, concatenate."""
    pad, chunks = model._decode_temporal_chunks(z.shape[2])
    padded = torch.cat([z] + [z[:, :, -1:]] * pad, dim=2)
    parts, tail = [], None
    for i in range(chunks):
        clip = model._adaptive_decode(padded[:, :, i * 5:i * 5 + 7])
        head = clip[:, :, 3:20]
        if tail is not None:
            head = model.blend(tail, head, model.frame_overlap, dim=-3)
        tail = clip[:, :, 23:]
        parts.append(head)
    out = torch.cat(parts + [tail], dim=2)
    return out[:, :, :model.decode_output_shape(z.shape)[2]]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("tokens", [2, 7, 12, 14])
@pytest.mark.parametrize("threaded", [False, True])
def test_decode_temporal_writes_every_frame(tokens, batch, threaded, request):
    if threaded:
        request.getfixturevalue("overlapped")
    model = decoder()
    z = torch.randn(batch, 24, tokens, 3, 4)
    expected = expected_output(model, z)
    with torch.inference_mode():
        out = model.decode_temporal(z)
        buffer = torch.full_like(out, float("nan"))
        assert model.decode_temporal(z, buffer) is buffer
    assert torch.equal(out, expected)
    assert torch.equal(buffer, expected)


def test_copies_run_in_order_outside_the_calling_thread(overlapped, monkeypatch):
    threads = []
    copy = vae.FrameWriter._copy
    monkeypatch.setattr(vae.FrameWriter, "_copy",
                        staticmethod(lambda out, frames: (threads.append(threading.current_thread()), copy(out, frames))))
    output = torch.zeros(1, 3, 6, 2, 2)
    with torch.inference_mode(), vae.FrameWriter(output) as writer:
        writer.write(0, torch.ones(1, 3, 4, 2, 2))
        writer.write(3, torch.full((1, 3, 3, 2, 2), 2.0))
    assert output[0, 0, :, 0, 0].tolist() == [1, 1, 1, 2, 2, 2]
    assert len(set(threads)) == 1 and threads[0] is not threading.current_thread()
    assert overlapped.waited == ["ready", "ready"]


def test_copy_errors_reach_the_caller(overlapped, monkeypatch):
    def fail(output, frames):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(vae.FrameWriter, "_copy", staticmethod(fail))
    with pytest.raises(RuntimeError, match="copy failed"):
        with vae.FrameWriter(torch.zeros(1, 1, 1, 1, 1)) as writer:
            writer.write(0, torch.ones(1, 1, 1, 1, 1))


def test_decode_error_waits_for_the_copy_and_is_not_replaced(overlapped, monkeypatch):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow(output, frames):
        started.set()
        release.wait(5)
        finished.set()

    monkeypatch.setattr(vae.FrameWriter, "_copy", staticmethod(slow))
    with pytest.raises(ValueError, match="decode failed"):
        with vae.FrameWriter(torch.zeros(1, 1, 1, 1, 1)) as writer:
            writer.write(0, torch.ones(1, 1, 1, 1, 1))
            started.wait(5)
            threading.Timer(0.05, release.set).start()
            raise ValueError("decode failed")
    assert finished.is_set()


def test_gradients_disable_the_thread():
    writer = vae.FrameWriter(torch.zeros(1))
    frames = type("Frames", (), {"device": torch.device("cuda")})()
    with torch.enable_grad():
        assert not writer._can_overlap(frames)


def test_prepare_pages_stays_in_channel_slices():
    step = vae.mmap.PAGESIZE // 4
    output = torch.full((2, 3, 5, 1, step + 1), -1.0)
    target = output[:, :, 1:4]
    writer = vae.FrameWriter(output)
    writer._prepare_pages(target)
    assert (output[:, :, [0, 4]] == -1).all()
    assert (target.flatten(2)[:, :, ::step] == 0).all()
    assert (target[:, :, -1, 0, -1] == 0).all()
    assert (target[:, :, 0, 0, 1] == -1).all()
    frames = torch.rand_like(target)
    writer._copy(target, frames)
    assert torch.equal(target, frames)


def test_prepare_pages_skips_strided_channels():
    output = torch.ones(1, 3, 3, 64, 64)
    vae.FrameWriter(output)._prepare_pages(output[..., ::2])
    assert (output == 1).all()
