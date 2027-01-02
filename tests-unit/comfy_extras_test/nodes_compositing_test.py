import pytest
import torch

from comfy_extras.nodes_compositing import (
    JoinImageWithAlpha,
    PorterDuffMode,
    porter_duff_composite,
)


SOURCE = torch.tensor([0.8, 0.2, 0.6])
BACKDROP = torch.tensor([0.3, 0.7, 0.4])


def reference_source_over(mode, source_alpha, backdrop_alpha):
    if mode == PorterDuffMode.DARKEN:
        mixed = torch.minimum(BACKDROP, SOURCE)
    elif mode == PorterDuffMode.LIGHTEN:
        mixed = torch.maximum(BACKDROP, SOURCE)
    elif mode == PorterDuffMode.MULTIPLY:
        mixed = BACKDROP * SOURCE
    elif mode == PorterDuffMode.OVERLAY:
        mixed = torch.where(
            2 * BACKDROP <= 1,
            2 * BACKDROP * SOURCE,
            1 - 2 * (1 - BACKDROP) * (1 - SOURCE),
        )

    output_alpha = source_alpha + backdrop_alpha * (1 - source_alpha)
    premultiplied = (
        source_alpha * (1 - backdrop_alpha) * SOURCE
        + source_alpha * backdrop_alpha * mixed
        + (1 - source_alpha) * backdrop_alpha * BACKDROP
    )
    output = premultiplied / output_alpha if output_alpha else torch.zeros_like(SOURCE)
    return output, 1 - output_alpha


@pytest.mark.parametrize(
    "mode",
    [
        PorterDuffMode.DARKEN,
        PorterDuffMode.LIGHTEN,
        PorterDuffMode.MULTIPLY,
        PorterDuffMode.OVERLAY,
    ],
)
@pytest.mark.parametrize(
    ("source_alpha", "backdrop_alpha"),
    [(1.0, 0.0), (0.0, 1.0), (0.35, 0.65), (1.0, 1.0)],
)
def test_blend_modes_use_source_over_alpha(mode, source_alpha, backdrop_alpha):
    output, output_mask = porter_duff_composite(
        SOURCE.reshape(1, 1, 3),
        torch.tensor(1 - source_alpha).reshape(1, 1, 1),
        BACKDROP.reshape(1, 1, 3),
        torch.tensor(1 - backdrop_alpha).reshape(1, 1, 1),
        mode,
    )
    expected, expected_mask = reference_source_over(mode, source_alpha, backdrop_alpha)

    torch.testing.assert_close(output.flatten(), expected)
    torch.testing.assert_close(output_mask.flatten(), torch.tensor([expected_mask]))


@pytest.mark.parametrize(
    ("image_batch", "alpha_shape", "expected_batch"),
    [
        (1, (48, 64), 1),
        (2, (48, 64), 2),
        (1, (24, 32), 1),
        (1, (1, 48, 64), 1),
        (2, (3, 48, 64), 3),
    ],
)
def test_join_image_with_alpha_batch_counts_a_2d_mask_once(
    image_batch, alpha_shape, expected_batch
):
    image = torch.rand(image_batch, 48, 64, 3)
    alpha = torch.rand(*alpha_shape)

    output = JoinImageWithAlpha.execute(image, alpha)[0]

    assert output.shape == (expected_batch, 48, 64, 4)


def test_join_image_with_alpha_2d_mask_matches_batched_mask():
    image = torch.rand(2, 48, 64, 3)
    alpha = torch.rand(48, 64)

    output_2d = JoinImageWithAlpha.execute(image, alpha)[0]
    output_batched = JoinImageWithAlpha.execute(image, alpha.unsqueeze(0))[0]

    torch.testing.assert_close(output_2d, output_batched)
    torch.testing.assert_close(output_2d[..., :3], image)
    torch.testing.assert_close(
        output_2d[..., 3], (1.0 - alpha).expand(2, 48, 64)
    )
