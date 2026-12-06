import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_mask import LatentCompositeMasked  # noqa: E402


@pytest.mark.parametrize("resize_source", [False, True])
def test_video_latent_composite_clips_spatially(resize_source):
    source = torch.arange(36, dtype=torch.float32).reshape(1, 2, 3, 2, 3)
    destination = torch.zeros(1, 2, 3, 4, 5)

    result = LatentCompositeMasked.execute(
        {"samples": destination}, {"samples": source}, x=24, y=16, resize_source=resize_source,
    ).result[0]["samples"]

    if resize_source:
        source = torch.stack([
            torch.nn.functional.interpolate(frame, size=(4, 5), mode="bilinear")
            for frame in source.unbind(dim=2)
        ], dim=2)
    expected = torch.zeros_like(destination)
    expected[..., 2:, 3:] = source[..., :2, :2]
    torch.testing.assert_close(result, expected)
