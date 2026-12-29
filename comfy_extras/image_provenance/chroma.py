"""Bounded video carrier. Two 160x320 strips, independent of frame size."""

import numpy as np

from . import portable

PERIOD = 5
_STEP = 12
# BT.709 Cr projection and its inverse at constant luma and Cb.
_CR = np.array([0.5, -0.454153, -0.045847])
_RG = np.array([1.5748, -0.4681])


def _strips(frame):
    height, width, channels = frame.shape
    y = (height // 16 - 20) * 8
    right = width // 8 * 8
    for x in (0, right - 160):
        strip = frame[y:y + 320, x:x + 160]
        yield strip.reshape(40, 8, 20, 8, channels).swapaxes(1, 2)[..., :3]


def _project(blocks):
    return blocks.mean(axis=(2, 3)) @ _CR


def mark(frame, bits):
    for blocks, target in zip(_strips(frame), np.hsplit(bits.reshape(40, 40), 2)):
        delta = portable._residual(target * _STEP - _project(blocks), _STEP)
        cap = np.where(portable._textured(blocks, 72), 10, 9)
        shifts = np.rint(np.clip(delta, -cap, cap)[..., None] * _RG).astype(np.int16)
        blocks[..., :2] = np.clip(blocks[..., :2] + shifts[:, :, None, None, :], 0, 255)


def votes(frame, *, interior=False):
    # Chroma subsampling and filtering mix colors at block boundaries.
    # Retry the clip with only the inner 6x6 pixels of each block.
    blocks = _strips(frame)
    if interior:
        blocks = (b[:, :, 1:-1, 1:-1] for b in blocks)
    values = np.hstack([_project(b) for b in blocks])
    return np.abs(portable._residual(values, _STEP)) - _STEP / 2
