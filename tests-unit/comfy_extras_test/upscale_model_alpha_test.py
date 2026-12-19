import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_management  # noqa: E402
from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel  # noqa: E402


class StubUpscaleModel:
    """Stands in for a spandrel ImageModelDescriptor that only accepts RGB."""

    scale = 2

    class patcher:
        load_device = torch.device("cpu")

    def __init__(self):
        self.seen_channels = None

    def __call__(self, image):
        self.seen_channels = image.shape[1]
        assert image.shape[1] == 3, "model was handed a non-RGB tensor"
        return torch.nn.functional.interpolate(image, scale_factor=self.scale, mode="nearest")


class StubAlphaUpscaleModel(StubUpscaleModel):
    input_channels = 1
    output_channels = 1

    def __call__(self, opacity):
        assert opacity.shape[1] == 1
        return torch.nn.functional.interpolate(opacity.square(), scale_factor=self.scale, mode="nearest")


def rgba_image():
    """16x16 RGBA where the top half is transparent and the bottom half opaque."""
    image = torch.zeros(1, 16, 16, 4)
    image[..., :3] = 0.5
    image[0, 8:, :, 3] = 1.0
    return image


def upscale(image, monkeypatch):
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    model = StubUpscaleModel()
    return model, ImageUpscaleWithModel.execute(model, image)


def test_rgba_input_does_not_crash_and_alpha_is_preserved(monkeypatch):
    model, out = upscale(rgba_image(), monkeypatch)
    image = out.result[0]

    assert model.seen_channels == 3
    assert image.shape == (1, 32, 32, 4)
    assert image[0, :14, :, 3].max() < 0.1
    assert image[0, 18:, :, 3].min() > 0.9


def test_rgb_input_is_untouched(monkeypatch):
    model, out = upscale(torch.zeros(1, 16, 16, 3), monkeypatch)
    image = out.result[0]

    assert model.seen_channels == 3
    assert image.shape == (1, 32, 32, 3)


@pytest.mark.parametrize("shape, dtype", [
    ((8, 12), torch.float16), ((8, 12), torch.bfloat16), ((2, 8, 513), torch.float32),
])
def test_upscale_mask_preserves_batch_and_alpha_polarity(monkeypatch, shape, dtype):
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "intermediate_dtype", lambda: dtype)
    mask = torch.linspace(0, 1, torch.Size(shape).numel()).to(dtype).reshape(shape)
    mask.flatten()[1] = 2 ** -13
    model = StubAlphaUpscaleModel()

    result = ImageUpscaleWithModel.execute(model, mask).result[0]

    opacity = 1.0 - mask.float().reshape(-1, *shape[-2:])
    expected = 1.0 - opacity.square().repeat_interleave(model.scale, -2).repeat_interleave(model.scale, -1)
    torch.testing.assert_close(result.cpu(), expected.to(dtype))


@pytest.mark.parametrize("input_channels, output_channels", [(3, 1), (1, 3)])
def test_upscale_mask_requires_single_channel_model(input_channels, output_channels):
    model = StubUpscaleModel()
    model.input_channels = input_channels
    model.output_channels = output_channels

    with pytest.raises(ValueError, match="single-channel"):
        ImageUpscaleWithModel.execute(model, torch.zeros(1, 8, 12))
