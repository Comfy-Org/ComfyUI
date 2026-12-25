import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_ideogram4 import Ideogram46Snapback  # noqa: E402


@pytest.mark.parametrize("image_channels, reference_channels", [(3, 4), (4, 3), (4, 4)])
def test_snapback_matches_rgb_and_keeps_edited_alpha(image_channels, reference_channels):
    reference = torch.full((1, 32, 32, reference_channels), 0.2)
    image = torch.full((1, 32, 32, image_channels), 0.22)
    image[:, 10:22, 10:22, :3] = 0.8
    image[..., 3:] = 0.9
    # The changed square leaves a large enough ring to exercise Lab shade matching.
    options = dict(change_threshold=15, blur=0, feather=4, shade_match=True)

    expected = Ideogram46Snapback.execute(image[..., :3], reference[..., :3], **options).result[0]
    out = Ideogram46Snapback.execute(image, reference, **options).result[0]

    torch.testing.assert_close(out[..., :3], expected)
    torch.testing.assert_close(out[..., 3:], image[..., 3:])
