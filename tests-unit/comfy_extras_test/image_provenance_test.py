import logging
from unittest.mock import MagicMock
from uuid import UUID

import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfyui_version
import nodes
from comfy_extras.image_provenance import embed_batch, read_batch


PROVENANCE = dict(provider="Example", system="Generator", version="2.1", model_id="org/model", action="altered", assistive=True)


@pytest.fixture(params=[nodes.VAEDecode, nodes.VAEDecodeTiled])
def decoder(request):
    vae = MagicMock()
    vae.temporal_compression_decode.return_value = None
    vae.spacial_compression_decode.return_value = 8
    kwargs = {"tile_size": 256} if request.param is nodes.VAEDecodeTiled else {}
    return request.param(), vae, kwargs


def test_decode_embeds_comfyui_defaults(decoder):
    node, vae, kwargs = decoder
    optional = node.INPUT_TYPES()["optional"]
    toggle, options = optional["embed_provenance"]
    assert toggle == "BOOLEAN" and options["default"] is True
    assert optional["provenance"][0] == "IMAGE_PROVENANCE"
    vae.decode.return_value = vae.decode_tiled.return_value = torch.full((1, 320, 320, 3), 0.5)

    (decoded,) = node.decode(vae, {"samples": torch.zeros(1, 4, 40, 40)}, **kwargs)
    (record,) = read_batch(decoded)
    assert record["provider"] == record["system"] == "ComfyUI"
    assert record["version"] == comfyui_version.__version__
    assert record["model_id"] == "unspecified"
    assert record["action"] == "created" and record["assistive"] is False


@pytest.mark.parametrize("provenance", [None, PROVENANCE])
def test_decode_toggle_off_preserves_pixels(decoder, provenance):
    node, vae, kwargs = decoder
    image = torch.full((1, 320, 320, 3), 0.5, dtype=torch.float16)
    vae.decode.return_value = vae.decode_tiled.return_value = image

    (decoded,) = node.decode(vae, {"samples": torch.zeros(1, 4, 40, 40)}, embed_provenance=False, provenance=provenance, **kwargs)
    assert decoded is image
    assert torch.all(decoded == 0.5)


@pytest.mark.parametrize("shape", [(1, 319, 320, 3), (1, 320, 320, 1), (1, 320, 320, 5)])
def test_decode_warns_and_keeps_unsupported_images(decoder, shape, caplog):
    node, vae, kwargs = decoder
    image = torch.zeros(shape)
    vae.decode.return_value = vae.decode_tiled.return_value = image

    with caplog.at_level(logging.WARNING):
        (decoded,) = node.decode(vae, {"samples": torch.zeros(1, 4, 40, 40)}, **kwargs)
    assert decoded is image
    assert "provenance" in caplog.text.lower()


def test_explicit_embed_rejects_small_images():
    images = torch.zeros(1, 319, 320, 3)
    assert read_batch(images) == [None]
    with pytest.raises(ValueError, match="320"):
        embed_batch(images, PROVENANCE)


def test_decode_marks_each_frame_after_assembly(decoder):
    node, vae, kwargs = decoder
    frames = torch.full((1, 2, 384, 384, 3), 0.5)
    vae.decode.return_value = vae.decode_tiled.return_value = frames

    (decoded,) = node.decode(vae, {"samples": torch.zeros(1, 4, 2, 48, 48)}, embed_provenance=True, provenance=PROVENANCE, **kwargs)

    assert decoded.shape == (2, 384, 384, 3)
    records = read_batch(decoded)
    for record in records:
        assert PROVENANCE.items() <= record.items()
        assert UUID(record["uid"]).version == 4
        assert record["timestamp"].endswith("Z")
    assert records[0]["uid"] != records[1]["uid"]


def test_rgba_provenance_survives_save_image_and_crop(tmp_path):
    images = torch.full((2, 384, 384, 4), 0.5)
    images[..., 3] = torch.linspace(0, 1, 384)
    original = images.clone()
    assert read_batch(images) == [None, None]
    marked = embed_batch(images, PROVENANCE)
    assert torch.equal(images, original)
    records = read_batch(marked)
    assert all(records)

    saver = nodes.SaveImage()
    saver.output_dir = str(tmp_path)
    files = saver.save_images(marked)["ui"]["images"]
    for frame, record, file in zip(images, records, files, strict=True):
        with Image.open(tmp_path / file["filename"]) as png:
            pixels = torch.from_numpy(np.array(png))
        assert torch.equal(pixels[..., 3], (frame[..., 3] * 255).byte())
        cropped = pixels[13:-9, 19:-11].float().unsqueeze(0) / 255
        assert read_batch(cropped) == [record]
