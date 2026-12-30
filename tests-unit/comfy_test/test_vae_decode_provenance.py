from unittest.mock import MagicMock

import pytest
import torch

from comfy.cli_args import args, parser

if not torch.cuda.is_available():
    args.cpu = True

import nodes  # noqa: E402


@pytest.fixture(params=[nodes.VAEDecode, nodes.VAEDecodeTiled])
def decoder(request, monkeypatch):
    monkeypatch.setattr(args, "disable_vae_provenance", False)
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "OPMPixelWatermark", raising=False)
    return request.param()


def decode(decoder, pixels, **kwargs):
    vae = MagicMock()
    vae.decode.return_value = vae.decode_tiled.return_value = pixels
    vae.spacial_compression_decode.return_value = 8
    vae.temporal_compression_decode.return_value = None
    if isinstance(decoder, nodes.VAEDecodeTiled):
        kwargs["tile_size"] = 512
    output, = decoder.decode(vae, {"samples": torch.zeros(2, 4, 8, 8)}, **kwargs)
    return output


def test_no_provider_or_legacy_provider_keeps_stock_decode(decoder, monkeypatch):
    pixels = torch.rand(2, 64, 64, 3)
    assert "optional" not in decoder.INPUT_TYPES()
    assert decode(decoder, pixels) is pixels
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "OPMPixelWatermark", object)
    assert "optional" not in decoder.INPUT_TYPES()
    assert decode(decoder, pixels) is pixels


def test_local_provider_receives_one_complete_batch(decoder, monkeypatch):
    provider = MagicMock()
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "OPMPixelWatermark", provider)
    writer = provider.watermark_vae_decode
    options = decoder.INPUT_TYPES()["optional"]
    assert options["embed_provenance"][1]["default"] is True
    assert options["provenance_action"][0] == ["created", "altered"]
    pixels = torch.rand(2, 320, 320, 3)
    assert decode(decoder, pixels) is writer.return_value
    writer.assert_called_once_with(pixels, action="created")
    writer.reset_mock()
    rgba = torch.rand(2, 320, 320, 4)
    assert decode(decoder, rgba, provenance_action="altered") is writer.return_value
    writer.assert_called_once_with(rgba, action="altered")


def test_workflow_and_server_opt_out(decoder, monkeypatch):
    provider = MagicMock()
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "OPMPixelWatermark", provider)
    pixels = torch.rand(2, 320, 320, 3)
    assert decode(decoder, pixels, embed_provenance=False) is pixels
    cli = parser.parse_args(["--disable-vae-provenance"])
    monkeypatch.setattr(args, "disable_vae_provenance", cli.disable_vae_provenance)
    assert "optional" not in decoder.INPUT_TYPES()
    assert decode(decoder, pixels, embed_provenance=True) is pixels
    provider.watermark_vae_decode.assert_not_called()


def test_videos_and_non_rgb_outputs_are_not_marked(decoder, monkeypatch):
    provider = MagicMock()
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "OPMPixelWatermark", provider)
    video = torch.rand(2, 3, 64, 64, 3)
    assert torch.equal(decode(decoder, video), video.flatten(0, 1))
    depth = torch.rand(2, 64, 64, 1)
    assert decode(decoder, depth) is depth
    half = torch.rand(2, 64, 64, 3, dtype=torch.float16)
    assert decode(decoder, half) is half
    provider.watermark_vae_decode.assert_not_called()
