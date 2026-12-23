import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_images import ImageMergeTileList, SplitImageToTileList  # noqa: E402


@pytest.mark.parametrize("height,width,overlap", [(67, 87, 0), (64, 64, 16), (119, 153, 16), (37, 173, 16)])
def test_hann_preserves_borders_and_shifted_last_tile(height, width, overlap):
    image = torch.rand(2, height, width, 4)
    tiles = SplitImageToTileList.execute(image, 64, 64, overlap)[0]
    merged = ImageMergeTileList.execute(tiles, [width], [height], [overlap], ["hann"])[0]
    torch.testing.assert_close(merged, image)


def test_hann_weights_at_image_edge_and_overlap():
    dark = torch.zeros(1, 64, 64, 3)
    light = torch.ones_like(dark)
    result = ImageMergeTileList.execute([dark, light], [80], [64], [48], ["hann"])[0]
    # At x=24 the left tile faces the image edge, so its horizontal weight is 1.
    weight = torch.hann_window(64)[8]
    torch.testing.assert_close(result[0, :, 24, 0], (weight / (1 + weight)).expand(64))
    torch.testing.assert_close(result[0, :, 40, 0], torch.full((64,), 0.5))


def test_hann_narrow_overlap_half_precision():
    image = torch.ones(1, 511, 511, 3, dtype=torch.float16)
    tiles = SplitImageToTileList.execute(image, 256, 256, 1)[0]
    result = ImageMergeTileList.execute(tiles, [511], [511], [1], ["hann"])[0]
    torch.testing.assert_close(result, image)


def test_legacy_merge_defaults_to_sine():
    tiles = [torch.rand(1, 64, 64, 3) for _ in range(2)]
    args = (tiles, [112], [64], [16])
    default = ImageMergeTileList.execute(*args)[0]
    sine = ImageMergeTileList.execute(*args, ["sine"])[0]
    assert torch.equal(default, sine)
    assert not torch.equal(default, ImageMergeTileList.execute(*args, ["hann"])[0])
