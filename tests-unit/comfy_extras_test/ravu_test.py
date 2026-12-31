import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import nodes
from comfy import ravu
from comfy_extras.nodes_images import ImageScaleToMaxDimension, ResizeAndPadImage
from comfy_extras.nodes_post_processing import ImageScaleToTotalPixels, ResizeImageMaskNode, ResizeType
from comfy_extras.nodes_ravu import ImageUpscaleRAVU


# Diagonal, horizontal, vertical and bottom-right samples from mpv-prescalers
# ravu-r{2,3,4}-rgb.hook (b3f0a59), with float16 LUTs and float32 images.
@pytest.mark.parametrize("radius, expected", [
    (2, [[0.502358, 0.566265, 0.426482], [0.536935, 0.509052, 0.349382],
         [0.397790, 0.507558, 0.359562], [0.539333, 0.274966, 0.209109]]),
    (3, [[0.429419, 0.551867, 0.503707], [0.449125, 0.522038, 0.459994],
         [0.260606, 0.421574, 0.385191], [0.552163, 0.281742, 0.120167]]),
    (4, [[0.420903, 0.547276, 0.506807], [0.442900, 0.499890, 0.449179],
         [0.221489, 0.411970, 0.393187], [0.627183, 0.262749, 0.000000]]),
])
def test_ravu_matches_rgb_shader(radius, expected):
    image = torch.tensor([[
        [[0.1, 0.2, 0.3], [0.8, 0.5, 0.4], [0.5, 0.2, 0.7]],
        [[0.2, 0.6, 0.5], [0.4, 0.7, 0.9], [0.6, 0.3, 0.1]],
    ]])
    out = ImageUpscaleRAVU.execute(image, radius).result[0]

    assert out.shape == (1, 4, 6, 3)
    assert torch.equal(out[:, ::2, ::2], image)
    samples = out[0, [1, 0, 1, -1], [1, 1, 0, -1]]
    torch.testing.assert_close(samples, torch.tensor(expected), atol=1e-6, rtol=0)


def test_ravu_constant_batch():
    colors = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]], dtype=torch.float16)
    image = colors[:, None, None, :]
    out = ImageUpscaleRAVU.execute(image, 3).result[0]
    torch.testing.assert_close(out, image.expand(2, 2, 2, 3))


# Same positions as above, from the single-channel ravu-r{2,3,4}.hook shaders.
@pytest.mark.parametrize("radius, expected", [
    (2, [0.341518, 0.354869, 0.162664, 0.631850]),
    (3, [0.275135, 0.280704, 0.155986, 0.563356]),
    (4, [0.343564, 0.353249, 0.162299, 0.566242]),
])
def test_ravu_mask_and_alpha_match_luma_shader(radius, expected):
    image = torch.rand(1, 2, 3, 4)
    image[..., 3] = torch.tensor([[0.1, 0.8, 0.5], [0.2, 0.4, 0.6]])
    before = image.clone()
    out = ImageUpscaleRAVU.execute(image, radius).result[0]
    rgb = ImageUpscaleRAVU.execute(image[..., :3], radius).result[0]
    mask = ImageUpscaleRAVU.execute(image[..., 3], radius).result[0]
    assert torch.equal(image, before)
    assert torch.equal(out[..., :3], rgb)
    assert torch.equal(out[..., 3], mask)
    assert torch.equal(out[:, ::2, ::2, 3], image[..., 3])
    alpha = out[0, [1, 0, 1, -1], [1, 1, 0, -1], 3]
    torch.testing.assert_close(alpha, torch.tensor(expected), atol=1e-6, rtol=0)


def test_ravu_standard_resize_methods():
    for node in (nodes.ImageScale, nodes.ImageScaleBy):
        assert "ravu" in node.INPUT_TYPES()["required"]["upscale_method"][0]
    for node in (nodes.LatentUpscale, nodes.LatentUpscaleBy):
        assert "ravu" not in node.INPUT_TYPES()["required"]["upscale_method"][0]
    for node, name in ((ImageScaleToTotalPixels, "upscale_method"), (ImageScaleToMaxDimension, "upscale_method"),
                       (ResizeImageMaskNode, "scale_method"), (ResizeAndPadImage, "interpolation")):
        method = next(i for i in node.define_schema().inputs if i.id == name)
        assert "ravu" in method.options


def test_ravu_standard_image_resize_matches_rgb_and_alpha():
    image = torch.rand(2, 8, 12, 4)
    expected = ImageUpscaleRAVU.execute(image, 3).result[0]
    assert torch.equal(nodes.ImageScaleBy().upscale(image, "ravu", 2)[0], expected)
    resize = {"resize_type": ResizeType.SCALE_BY, "multiplier": 2.0}
    assert torch.equal(ResizeImageMaskNode.execute(image, "ravu", resize).result[0], expected)
    cropped = nodes.ImageScale().upscale(image, "ravu", 16, 16, "center")[0]
    assert torch.equal(cropped, ImageUpscaleRAVU.execute(image[:, :, 2:-2], 3).result[0])


@pytest.mark.parametrize("multiplier", [0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
def test_ravu_image_resize(multiplier):
    image = torch.rand(2, 8, 10, 3)
    out = nodes.ImageScaleBy().upscale(image, "ravu", multiplier)[0]
    assert out.shape == (2, round(8 * multiplier), round(10 * multiplier), 3)
    assert out.amin() >= 0 and out.amax() <= 1
    if multiplier == 1.0:
        assert torch.equal(out, image)
    if multiplier == 4.0:
        assert torch.equal(out[:, ::4, ::4], image)


@pytest.mark.parametrize("multiplier", [0.5, 1.5, 2.0, 4.0])
def test_ravu_mask_matches_alpha(multiplier):
    image = torch.rand(2, 8, 10, 4)
    image[0, ..., 3].round_()
    mask = image[..., 3]
    resize = {"resize_type": ResizeType.SCALE_BY, "multiplier": multiplier}
    out = ResizeImageMaskNode.execute(mask, "ravu", resize).result[0]
    rgba = ResizeImageMaskNode.execute(image, "ravu", resize).result[0]
    assert out.shape == (2, round(8 * multiplier), round(10 * multiplier))
    assert out.amin() >= 0 and out.amax() <= 1
    torch.testing.assert_close(out, rgba[..., 3])
    if multiplier == 2.0:
        assert torch.equal(out[:, ::2, ::2], mask)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_ravu_preserves_input_device_and_dtype(device):
    image = torch.rand(2, 9, 13, 4, device=device, dtype=torch.float16)
    samples = image.movedim(-1, 1)
    assert ravu.resize(samples, 13, 9) is samples
    out = ImageUpscaleRAVU.execute(image, 3).result[0]
    assert out.device == image.device and out.dtype == image.dtype
    assert torch.equal(out[:, ::2, ::2], image)
    assert torch.equal(out, nodes.ImageScaleBy().upscale(image, "ravu", 2)[0])
    mask = ImageUpscaleRAVU.execute(image[..., 3], 3).result[0]
    assert torch.equal(mask, out[..., 3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_ravu_cuda_strip_boundary():
    generator = torch.Generator(device="cuda").manual_seed(123)
    image = torch.rand(1, 513, 1024, 4, device="cuda", generator=generator)
    out = ImageUpscaleRAVU.execute(image, 3).result[0]
    tail = ImageUpscaleRAVU.execute(image[:, -16:], 3).result[0]
    assert out.device == image.device
    assert torch.equal(out[:, -8:], tail[:, -8:])
