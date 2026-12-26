# SPDX-License-Identifier: LGPL-3.0-or-later
# PyTorch port of Bin Jin's RAVU RGB and luma shaders (https://github.com/bjin/mpv-prescalers).

import math
from functools import lru_cache
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F


@lru_cache(maxsize=3)
def _lut_bytes(radius):
    # Keep only the raw coefficients (75 KB across all radii), never device tensors.
    return bytearray(Path(__file__).with_name(f"r{radius}.f16").read_bytes())


def _gradient(patch):
    # R3 and R4 use a five-point stencil wherever it fits, and three points at the edges.
    p = patch[:, 1:-1]
    grad = (p[2:] - p[:-2]).mul_(0.5)
    inner = p[3:-1].mul(8).sub_(p[4:])
    grad[1:-1] = inner.sub_(p[1:-3], alpha=8).add_(p[:-4]).div_(12)
    return grad


def _filter_index(luma, window):
    if luma.shape[0] == 4:
        gx, gy = torch.gradient(luma, dim=(0, 1))
    else:
        gx = _gradient(luma)
        gy = _gradient(luma.transpose(0, 1)).transpose(0, 1)

    # Eigenvalues of the Gaussian-weighted structure tensor.
    b = (gx * gy).mul_(window).sum((0, 1))
    a = gx.square_().mul_(window).sum((0, 1))
    d = gy.square_().mul_(window).sum((0, 1))
    mean = (a + d) * 0.5
    delta = (mean.square() - (a * d - b.square())).clamp_min_(0).sqrt_()
    l1 = mean + delta
    major = l1.sqrt()
    minor = (mean - delta).clamp_min_(0).sqrt_()

    eps = torch.finfo(torch.float32).eps
    theta = (torch.atan2(l1 - a, b) + math.pi) % math.pi
    theta.masked_fill_(b.abs() < eps, 0)
    total = major + minor
    mu = torch.where(total < eps, 0.0, (major - minor) / total)
    angle = (theta * 24 / math.pi).long().clamp_(0, 23)
    strength = (major * 2000 + eps).log2().clamp_(0, 8).long()
    return (angle * 9 + strength) * 3 + (mu >= 0.25) + (mu >= 0.5)


def _pad_with_luma(image, radius):
    # The last plane guides filter selection. Masks and alpha are already luma.
    if image.shape[0] == 3:
        luma = 0.2126 * image[0] + 0.7152 * image[1] + 0.0722 * image[2]
        image = torch.cat((image, luma[None]))
    return F.pad(image, (radius,) * 4, mode="replicate")


def _interpolate(out, planes, offsets, radius, window, lut):
    channels, height, width = out.shape
    # Coordinates are in the 2x grid. Even pairs address the source, odd pairs the diagonals.
    taps = [(planes[x % 2], radius + y // 2, radius + x // 2) for x, y in offsets]
    # Larger CUDA strips reduce kernel launches. R4 needs 36 gradients per pixel vs 16.
    pixels = 64 * 1024
    if out.is_cuda:
        pixels = (256 if radius == 4 else 512) * 1024
    rows = max(1, pixels // width)
    for start in range(0, height, rows):
        stop = min(start + rows, height)
        samples = [plane[:, start + y:stop + y, x:x + width] for plane, y, x in taps]
        luma = torch.stack([s[-1] for s in samples]).unflatten(0, (2 * radius, 2 * radius))
        weights = lut[:, _filter_index(luma, window)]
        result = torch.zeros_like(samples[0][:channels])
        for i, weight in enumerate(weights):
            result.addcmul_(samples[i][:channels] + samples[-1 - i][:channels], weight)
        out[:, start:stop] = result.clamp_(0, 1)


def _upscale(image, out, radius, window, lut):
    out[:, ::2, ::2] = image
    grid = list(product(range(1 - radius, radius + 1), repeat=2))
    planes = [_pad_with_luma(image, radius)]
    _interpolate(out[:, 1::2, 1::2], planes, [(2 * x, 2 * y) for x, y in grid], radius, window, lut)

    # Rotate the sampling grid 45 degrees to fill the horizontal and vertical gaps.
    planes.append(_pad_with_luma(out[:, 1::2, 1::2], radius))
    _interpolate(out[:, ::2, 1::2], planes, [(x + y, y - x) for x, y in grid], radius, window, lut)
    _interpolate(out[:, 1::2, ::2], planes, [(x + y - 1, y - x + 1) for x, y in grid], radius, window, lut)


def resize(samples, width, height, *, radius=3):
    """Resize BCHW masks or RGB(A) images on the input device, preserving dtype."""
    batch, channels, src_h, src_w = samples.shape
    if channels not in (1, 3, 4):
        raise ValueError("RAVU requires a single-channel mask or an RGB or RGBA image.")
    if (height, width) == (src_h, src_w):
        return samples

    passes = 0
    if width > src_w or height > src_h:
        # Stop once one axis reaches its target to bound work for stretched images.
        passes = max(1, math.ceil(math.log2(min(width / src_w, height / src_h))))
        # One row per symmetric tap pair, with 24 angles × 9 strengths × 3 coherences.
        weights = torch.frombuffer(_lut_bytes(radius), dtype=torch.float16)
        lut = weights.view(2 * radius ** 2, 648).to(samples.device, torch.float32)
        size = max(4, 2 * radius - 2)
        coords = torch.arange(size, device=samples.device, dtype=torch.float32) - (size - 1) / 2
        window = torch.exp(-(coords[:, None].square() + coords.square()) / 8)
        window = (window / window.sum())[:, :, None, None]

    output = samples.new_empty((batch, height, width, channels)).movedim(-1, 1)
    for src, dst in zip(samples, output):
        image = src.float()
        for _ in range(passes):
            h, w = image.shape[-2:]
            if dst.dtype == torch.float32 and (2 * h, 2 * w) == (height, width):
                result = dst
            else:
                result = image.new_empty((2 * h, 2 * w, channels)).movedim(-1, 0)
            _upscale(image[:3], result[:3], radius, window, lut)
            if channels == 4:
                _upscale(image[3:], result[3:], radius, window, lut)
            image = result

        if image.shape[-2:] != (height, width):
            image = F.interpolate(image[None], size=(height, width), mode="bicubic", antialias=True)[0].clamp_(0, 1)
        dst.copy_(image)
    return output
