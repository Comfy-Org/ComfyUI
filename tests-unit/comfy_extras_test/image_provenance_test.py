import platform
import sys
from unittest.mock import MagicMock
from uuid import UUID

import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import nodes
from comfy_extras.image_provenance import embed_batch, read_batch


native = pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64"), ("win32", "x86_64")},
    reason="Prebuilt provenance library requires Apple Silicon or Windows x64",
)
PROVENANCE = dict(provider="Example", system="Generator", version="2.1", model_id="org/model", action="created", assistive=False)


@pytest.fixture(params=[nodes.VAEDecode, nodes.VAEDecodeTiled])
def decoder(request):
    vae = MagicMock()
    vae.temporal_compression_decode.return_value = None
    vae.spacial_compression_decode.return_value = 8
    kwargs = {"tile_size": 256} if request.param is nodes.VAEDecodeTiled else {}
    return request.param(), vae, kwargs


def test_decode_without_provenance_preserves_pixels(decoder):
    node, vae, kwargs = decoder
    image = torch.full((1, 8, 8, 3), 0.5, dtype=torch.float16)
    vae.decode.return_value = vae.decode_tiled.return_value = image

    assert "provenance" in node.INPUT_TYPES()["optional"]
    (decoded,) = node.decode(vae, {"samples": torch.zeros(1, 4, 1, 1)}, **kwargs)
    assert decoded is image
    assert torch.all(decoded == 0.5)


def test_too_small_to_mark():
    images = torch.zeros(1, 319, 320, 3)
    assert read_batch(images) == [None]
    with pytest.raises(ValueError, match="320"):
        embed_batch(images, PROVENANCE)


@native
def test_decode_marks_each_frame_after_assembly(decoder):
    node, vae, kwargs = decoder
    frames = torch.full((1, 2, 384, 384, 3), 0.5)
    vae.decode.return_value = vae.decode_tiled.return_value = frames

    (decoded,) = node.decode(vae, {"samples": torch.zeros(1, 4, 2, 48, 48)}, provenance=PROVENANCE, **kwargs)

    assert decoded.shape == (2, 384, 384, 3)
    records = read_batch(decoded)
    for record in records:
        assert PROVENANCE.items() <= record.items()
        assert UUID(record["uid"]).version == 4
        assert record["timestamp"].endswith("Z")
    assert records[0]["uid"] != records[1]["uid"]


@native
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
