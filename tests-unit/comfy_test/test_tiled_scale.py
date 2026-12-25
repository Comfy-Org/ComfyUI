import weakref

import torch

from comfy.utils import tiled_scale_multidim


def test_short_last_tile_multiplies_overlapping_feathers():
    samples = torch.arange(9.0).view(1, 1, 9)
    out = tiled_scale_multidim(samples, lambda x: x[..., :1].expand_as(x), tile=(6,), overlap=4, upscale_amount=1, out_channels=1)

    # The three tiles return 0, 2 and 4. Both ramps touch the middle of the five-sample tail.
    weights = torch.tensor([
        [4, 8, 12, 12, 8, 4, 0, 0, 0],
        [0, 0, 4, 8, 12, 12, 8, 4, 0],
        [0, 0, 0, 0, 4, 8, 9, 8, 4],
    ])
    expected = (2 * weights[1] + 4 * weights[2]) / weights.sum(dim=0)
    torch.testing.assert_close(out[0, 0], expected)


def test_clip_after_feathering_oversized_image_tiles():
    axis = torch.arange(8.0)
    samples = (axis[:, None] + axis).view(1, 1, 8, 8)

    def decode(x):
        return x[:, :, :1, :1].expand(1, 1, 7, 7)

    out = tiled_scale_multidim(samples, decode, tile=(6, 6), overlap=4, upscale_amount=1, out_channels=1)
    # The last row and column clip a seven-pixel ramp to six pixels.
    expected = torch.tensor([0, 0, 0.5, 2 / 3, 1, 4 / 3, 1.5, 2])
    torch.testing.assert_close(out[0, 0], expected[:, None] + expected)


def test_tiled_video_decode_releases_previous_tile():
    samples = torch.randn(2, 3, 5, 5, 7)
    previous = None

    def decode(x):
        nonlocal previous
        assert previous is None or previous() is None
        frames = x.repeat_interleave(4, dim=2)[:, :, 3:]
        decoded = frames.repeat_interleave(2, dim=3).repeat_interleave(2, dim=4)
        previous = weakref.ref(decoded)
        return decoded

    out = tiled_scale_multidim(
        samples, decode, tile=(3, 4, 4), overlap=(1, 2, 2),
        upscale_amount=(lambda t: 4 * t - 3, 2, 2), index_formulas=(4, 2, 2),
    )
    torch.testing.assert_close(out, decode(samples))
