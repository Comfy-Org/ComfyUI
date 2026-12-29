"""Bounded video carrier. Two 160x320 strips, independent of frame size."""

import numpy as np

from . import portable

PERIOD = 5
_STEP = 12
# BT.709 Cr projection and its inverse at constant luma and Cb.
_CR = np.array([0.5, -0.454153, -0.045847])
_RG = np.array([1.5748, -0.4681])
# A transcode may strip color tags and cause a BT.601 conversion to RGB.
_CR_601 = np.array([0.5, -0.418688, -0.081312])


def _strips(frame):
    height, width, channels = frame.shape
    y = (height // 16 - 20) * 8
    right = width // 8 * 8
    for x in (0, right - 160):
        strip = frame[y:y + 320, x:x + 160]
        yield strip.reshape(40, 8, 20, 8, channels).swapaxes(1, 2)[..., :3]


def _project(blocks):
    return blocks.mean(axis=(2, 3)) @ _CR


def high_variation(frame):
    # Sample the center of each block. Count edges larger than one
    # quantization step, without joining the opposite sides of the frame.
    edges = 0
    total = 0
    for blocks in _strips(frame):
        samples = blocks[:, :, 4, 4] @ _CR
        for axis in (0, 1):
            diffs = np.diff(samples, axis=axis)
            edges += np.count_nonzero(np.abs(diffs) > _STEP)
            total += diffs.size
    return edges * 4 > total


def mark(frame, bits):
    for blocks, target in zip(_strips(frame), np.hsplit(bits.reshape(40, 40), 2)):
        delta = portable._residual(target * _STEP - _project(blocks), _STEP)
        cap = np.where(portable._textured(blocks, 72), 10, 9)
        shifts = np.rint(np.clip(delta, -cap, cap)[..., None] * _RG).astype(np.int16)
        blocks[..., :2] = np.clip(blocks[..., :2] + shifts[:, :, None, None, :], 0, 255)


def votes(frame, *, extended=False):
    # The inner 6x6 pixels are less affected by cross-block filtering.
    for margin in ((0, 1) if extended else (0,)):
        samples = np.hstack([
            b[:, :, margin:8 - margin, margin:8 - margin].mean(axis=(2, 3))
            for b in _strips(frame)
        ])
        for coefficients in ((_CR, _CR_601) if extended else (_CR,)):
            values = samples @ coefficients
            yield np.abs(portable._residual(values, _STEP)) - _STEP / 2
