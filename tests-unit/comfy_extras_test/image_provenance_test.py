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


def test_decode_groups_frames_by_clip_after_assembly(decoder):
    node, vae, kwargs = decoder
    frames = torch.full((2, 2, 384, 384, 3), 0.5)
    vae.decode.return_value = vae.decode_tiled.return_value = frames

    (decoded,) = node.decode(vae, {"samples": torch.zeros(2, 4, 2, 48, 48)}, embed_provenance=True, provenance=PROVENANCE, **kwargs)

    assert decoded.shape == (4, 384, 384, 3)
    records = read_batch(decoded)
    for record in records:
        assert PROVENANCE.items() <= record.items()
        assert UUID(record["uid"]).version == 4
        assert record["timestamp"].endswith("Z")
    assert records[0] == records[1] and records[2] == records[3]
    assert records[0]["uid"] != records[2]["uid"]
    from comfy_extras.image_provenance import read_video
    assert read_video(decoded[:2]) == records[0]
    assert read_video(decoded[2:]) == records[2]
    assert read_video(decoded) is None


def test_rgba_provenance_survives_save_image_and_crop(tmp_path):
    images = torch.full((2, 384, 384, 4), 0.5)
    images[..., 3] = torch.linspace(0, 1, 384)
    original = images.clone()
    assert read_batch(images) == [None, None]
    marked = embed_batch(images, PROVENANCE)
    assert torch.equal(images, original)
    records = read_batch(marked)
    assert all(records) and records[0] != records[1]

    saver = nodes.SaveImage()
    saver.output_dir = str(tmp_path)
    files = saver.save_images(marked)["ui"]["images"]
    for frame, record, file in zip(images, records, files, strict=True):
        with Image.open(tmp_path / file["filename"]) as png:
            pixels = torch.from_numpy(np.array(png))
        assert torch.equal(pixels[..., 3], (frame[..., 3] * 255).byte())
        cropped = pixels[13:-9, 19:-11].float().unsqueeze(0) / 255
        assert read_batch(cropped) == [record]


def export_context(source, transform="ImageScale"):
    from comfy_execution.graph import DynamicPrompt

    execution_list = MagicMock()
    execution_list.dynprompt = DynamicPrompt({
        "1": {"class_type": "VAEDecode", "inputs": {}},
        "2": {"class_type": transform, "inputs": {"image": ["1", 0]}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    })
    execution_list.output_cache.get_local.return_value.outputs = [[source]]
    return execution_list


@pytest.mark.parametrize("saver", [nodes.SaveImage, nodes.PreviewImage])
def test_export_repairs_only_missing_frames(tmp_path, saver, monkeypatch):
    from comfy_execution.utils import CurrentNodeContext

    monkeypatch.setattr(cli_args, "disable_metadata", True)
    assert saver.INPUT_TYPES()["hidden"]["execution_list"] == "EXECUTION_LIST"
    marked = embed_batch(torch.full((2, 376, 376, 3), 0.5), PROVENANCE)
    expected = read_batch(marked)
    edited = marked.clone()
    edited[0].fill_(0.6)
    assert read_batch(edited) == [None, expected[1]]
    node = saver()
    node.output_dir = str(tmp_path)
    with CurrentNodeContext("prompt", "3", 0):
        result = node.save_images(edited, execution_list=export_context(marked))
    output, = result["result"]
    assert read_batch(output) == expected
    assert torch.equal(output[1], edited[1])
    assert torch.all(edited[0] == 0.6)
    for i, file in enumerate(result["ui"]["images"]):
        with Image.open(tmp_path / file["filename"]) as png:
            assert not png.info
            np.testing.assert_array_equal(np.asarray(png), (output[i] * 255).byte().numpy())


def test_export_skips_ambiguous_missing_or_conflicting_sources(caplog):
    from comfy_execution.utils import CurrentNodeContext
    from comfy_extras.image_provenance import restore_for_export

    clean = torch.full((1, 320, 320, 3), 0.5)
    source = embed_batch(clean, PROVENANCE)
    different = embed_batch(clean, PROVENANCE)
    with CurrentNodeContext("prompt", "3", 0):
        assert restore_for_export(clean, export_context(clean)) is clean
        for kind in ("ImageBatch", "ImageFromBatch", "CustomTransform", "LoadImage"):
            assert restore_for_export(clean, export_context(source, kind)) is clean
        context = export_context(source)
        batch = clean.repeat(2, 1, 1, 1)
        assert restore_for_export(batch, context) is batch
        assert restore_for_export(different, context) is different
        assert "Conflicting" in caplog.text
        context.output_cache.get_local.return_value = None
        assert restore_for_export(clean, context) is clean
    with CurrentNodeContext("prompt", "3", 1):
        assert restore_for_export(clean, export_context(source)) is clean


def test_smooth_sky_preserves_block_row_and_column_means():
    sky = torch.linspace(0.61, 0.81, 512).view(1, 512, 1, 1).expand(1, 512, 512, 3)
    marked = embed_batch(sky, PROVENANCE)
    changed = (marked * 255).short() - (sky * 255).short()
    assert changed.abs().max().item() <= 2
    tiles = changed.reshape(64, 8, 64, 8, 3)
    assert not tiles.sum(dim=1).any()
    assert not tiles.sum(dim=3).any()
    assert read_batch(marked)[0] == read_batch(marked[:, 17:470, 29:490])[0] is not None


def test_video_recovers_from_frames_with_a_missing_band():
    import json

    from comfy_extras.nodes_image_provenance import EmbedVideoProvenance, ReadVideoProvenance
    from comfy_extras.image_provenance.watermark import extract

    source = torch.full((12, 320, 320, 3), 0.5)
    frames = EmbedVideoProvenance.execute(source, PROVENANCE)[0]
    expected = read_batch(frames[:1])[0]
    assert expected is not None
    frames[:, :80] = 0
    assert not any(extract((frame * 255).byte().numpy(), search_crop=False) for frame in frames)
    # The reader has no start time, source tensor, metadata or original frame numbers.
    assert json.loads(ReadVideoProvenance.execute(frames[2:].flip(0))[0]) == expected
    assert json.loads(ReadVideoProvenance.execute(source)[0]) is None


def test_video_rejects_single_image():
    from comfy_extras.nodes_image_provenance import EmbedVideoProvenance

    with pytest.raises(ValueError, match="two frames"):
        EmbedVideoProvenance.execute(torch.zeros(1, 320, 320, 3), PROVENANCE)


def test_recovery_nodes_preserve_inputs_and_reject_video_conflicts():
    import json

    from comfy_extras.nodes_image_provenance import ReadImageProvenance, ReadVideoProvenance

    source = torch.full((4, 336, 432, 3), 0.5)
    video = embed_batch(source, PROVENANCE, frames_per_clip=2)
    expected = read_batch(video[:1])[0]
    rotated = video.rot90(1, (1, 2)).flip(2)
    original = rotated.clone()
    assert json.loads(ReadVideoProvenance.execute(rotated[:2], True)[0]) == expected
    assert json.loads(ReadVideoProvenance.execute(rotated, True)[0]) is None
    assert torch.equal(rotated, original)
    marked = embed_batch(source[:1], PROVENANCE)
    expected = read_batch(marked)
    turned = marked.rot90(1, (1, 2)).flip(1)
    assert json.loads(ReadImageProvenance.execute(turned, True)[0]) == expected
    image = Image.fromarray((marked[0] * 255).byte().numpy())
    skewed = torch.from_numpy(np.array(image.rotate(0.5, Image.Resampling.BICUBIC)))
    assert json.loads(ReadImageProvenance.execute(skewed[None].float() / 255, True)[0]) == expected
