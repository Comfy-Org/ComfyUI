import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.taesd.taehv import _H3Frames  # noqa: E402


@pytest.mark.parametrize("tokens", [2, 5, 6, 9, 10, 24, 105])
@pytest.mark.parametrize("upscale", [1, 2, 4, 8])
def test_serial_h3_frames(tokens, upscale):
    raw = torch.arange(2 * tokens * upscale * 6).reshape(2, tokens * upscale, 3, 2).transpose(2, 3)
    chunk, trim = 5 * upscale, upscale - 1
    padded = torch.nn.functional.pad(raw, (0, 0, 0, 0, 0, -raw.size(1) % chunk))
    expected = padded.unflatten(1, (-1, chunk))[:, :, trim:].flatten(1, 2)[:, :-3 * upscale]
    sink = _H3Frames(tokens, upscale, trim, "cpu")
    for frame in raw.unbind(1):
        sink.append(frame)
    assert torch.equal(sink.finish(), expected)


def test_incomplete_stream():
    sink = _H3Frames(5, 4, 3, "cpu")
    sink.append(torch.ones(1, 3, 2, 2))
    with pytest.raises(RuntimeError):
        sink.finish()


def test_serial_decode_matches_materialized_prefix(monkeypatch):
    from comfy.taesd import taehv

    monkeypatch.setattr(taehv.comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    model = taehv.TAEHV(latent_channels=24)
    model.decoder = torch.nn.Sequential(taehv.TGrow(24, 2), taehv.TGrow(24, 2), torch.nn.Conv2d(24, 12, 1))
    for param in model.decoder.parameters():
        torch.nn.init.uniform_(param, -0.3, 0.3)
    latent = torch.randn(1, 24, 24, 2, 3)
    with torch.enable_grad():
        expected = model.decode(latent).detach()
    with torch.inference_mode():
        actual = model.decode(latent)
    assert actual.shape == (1, 3, 73, 4, 6)
    assert torch.equal(actual, expected)
