import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.model_sampling import EPS  # noqa: E402
from comfy.sample import prepare_noise  # noqa: E402
from comfy.sampler_helpers import prepare_mask  # noqa: E402
from comfy_extras.nodes_post_processing import BatchLatentsNode  # noqa: E402
from comfy_extras.nodes_latent import LatentCutToBatch  # noqa: E402
from nodes import LatentFromBatch, SetLatentNoiseMask  # noqa: E402


def test_cut_keeps_each_source_index_with_its_tiles():
    values = torch.arange(64, dtype=torch.float32).reshape(2, 1, 4, 8)
    source = LatentFromBatch().frombatch({"samples": values}, 0, 2)[0]

    out = LatentCutToBatch.execute(source, "x", 4).result[0]

    torch.testing.assert_close(out["samples"], torch.stack((
        values[0, ..., :4], values[0, ..., 4:],
        values[1, ..., :4], values[1, ..., 4:],
    )))
    noise = prepare_noise(out["samples"], 42, out["batch_index"])
    assert EPS().noise_scaling(torch.ones(1), noise, out["samples"]).shape == out["samples"].shape
    assert out["batch_index"] == [0, 0, 1, 1]
    assert source["batch_index"] == [0, 1]


def test_cut_keeps_explicitly_shared_seed_indices():
    latents = {"latent0": {"samples": torch.zeros(1, 4, 4, 8), "batch_index": [4]},
               "latent1": {"samples": torch.ones(1, 4, 4, 8), "batch_index": [4]}}
    source = BatchLatentsNode.execute(latents).result[0]

    out = LatentCutToBatch.execute(source, "x", 4).result[0]

    assert out["batch_index"] == [4, 4, 4, 4]
    assert "noise_mask" not in out


@pytest.mark.parametrize(("axis", "dim"), [("x", -1), ("y", -2)])
def test_image_mask_tiles_follow_their_input(axis, dim):
    values = torch.zeros(2, 4, 8, 8)
    masks = torch.zeros(2, 8, 8)
    masks[0].narrow(dim, 4, 4).fill_(1)
    masks[1].narrow(dim, 0, 4).fill_(1)
    source = SetLatentNoiseMask().set_mask({"samples": values}, masks)[0]

    out = LatentCutToBatch.execute(source, axis, 4).result[0]

    effective_mask = prepare_mask(out["noise_mask"], out["samples"].shape, "cpu")
    assert effective_mask.mean(dim=(1, 2, 3)).tolist() == [0.0, 1.0, 1.0, 0.0]
    torch.testing.assert_close(source["noise_mask"][:, 0], masks)
    assert "batch_index" not in out


def test_higher_resolution_shared_mask_is_aligned_before_tiling():
    values = torch.zeros(2, 4, 4, 8)
    mask = torch.zeros(1, 1, 8, 16)
    mask[..., 8:] = 1

    out = LatentCutToBatch.execute({"samples": values, "noise_mask": mask}, "x", 4).result[0]

    effective_mask = prepare_mask(out["noise_mask"], out["samples"].shape, "cpu")
    assert effective_mask.mean(dim=(1, 2, 3)).tolist() == [0.0, 1.0, 0.0, 1.0]


def test_temporal_mask_and_indices_follow_video_tiles():
    values = torch.arange(64, dtype=torch.float32).reshape(2, 1, 4, 2, 4)
    mask = torch.zeros(2, 1, 4, 2, 4)
    mask[0, :, 2:] = 1
    mask[1, :, :2] = 1
    source = {"samples": values, "noise_mask": mask, "batch_index": [3, 7]}

    out = LatentCutToBatch.execute(source, "t", 2).result[0]

    torch.testing.assert_close(out["samples"], torch.stack((
        values[0, :, :2], values[0, :, 2:], values[1, :, :2], values[1, :, 2:],
    )))
    assert out["batch_index"] == [3, 3, 7, 7]
    effective_mask = prepare_mask(out["noise_mask"], out["samples"].shape, "cpu")
    assert effective_mask.mean(dim=(1, 2, 3, 4)).tolist() == [0.0, 1.0, 1.0, 0.0]


def test_mask_is_cut_when_only_one_tile_fits():
    values = torch.zeros(1, 4, 4, 7)
    mask = torch.zeros(1, 1, 4, 7)
    mask[..., 4:] = 1
    source = {"samples": values, "noise_mask": mask, "batch_index": [2]}

    out = LatentCutToBatch.execute(source, "x", 4).result[0]

    assert out["samples"].shape == (1, 4, 4, 4)
    assert out["batch_index"] == [2]
    assert not torch.any(prepare_mask(out["noise_mask"], out["samples"].shape, "cpu"))


@pytest.mark.parametrize(("axis", "size"), [("x", 8), ("x", 9), ("t", 1)])
def test_no_cut_preserves_existing_metadata(axis, size):
    values = torch.zeros(2, 4, 4, 8)
    mask = torch.zeros(1, 1, 8, 16)
    source = {"samples": values, "noise_mask": mask, "batch_index": [2, 5]}

    out = LatentCutToBatch.execute(source, axis, size).result[0]

    torch.testing.assert_close(out["samples"], values)
    assert out["noise_mask"] is mask
    assert out["batch_index"] == [2, 5]
