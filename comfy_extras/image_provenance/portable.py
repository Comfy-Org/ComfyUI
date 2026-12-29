"""NumPy implementation of native/lib.blood for platforms without a bundled library."""

import numpy as np

_BASIS = np.array([12, 5, -5, -12, -12, -5, 5, 12], dtype=np.int32)
_STEP = 1471
_SIDE = 40


def _strips(pixels):
    rows, cols = pixels.shape[0] // 8, pixels.shape[1] // 8
    if not rows or not cols:
        return
    # Limit scratch space to about 256K pixels, or one block row for wide images.
    chunk = max(1, 4096 // cols)
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        rgb = pixels[start * 8:end * 8, :cols * 8, :3]
        blocks = rgb.reshape(end - start, 8, cols, 8, 3).swapaxes(1, 2)
        yield blocks, np.ix_(np.arange(start, end) % _SIDE, np.arange(cols) % _SIDE)


def _project(rgb):
    luma = np.multiply(rgb[..., 0], 77, dtype=np.uint16)
    luma += np.multiply(rgb[..., 1], 150, dtype=np.uint16)
    luma += np.multiply(rgb[..., 2], 29, dtype=np.uint16)
    luma += 128
    luma >>= 8
    return luma.sum(axis=-2, dtype=np.int32) @ _BASIS


def _residual(value):
    return (value + _STEP) % (2 * _STEP) - _STEP


def _shift(rgb, delta):
    scaled = delta[..., None] * _BASIS
    # Blood's signed division truncates towards zero, unlike NumPy's //.
    shifts = np.sign(scaled) * ((np.abs(scaled) + 2704) // 5408)
    rgb[...] = np.clip(rgb + shifts.astype(np.int16)[..., None, :, None], 0, 255)


def mark(pixels: np.ndarray, bits: np.ndarray) -> None:
    """Mark complete 8x8 RGB blocks in place, preserving alpha and the partial edges."""
    if min(pixels.shape[:2]) < _SIDE * 8 or bits.size != _SIDE * _SIDE or np.any(bits > 1):
        raise ValueError("Expected a 320x320 or larger image and 1600 binary values")
    targets = bits.reshape(_SIDE, _SIDE).astype(np.int32) * _STEP
    for blocks, grid in _strips(pixels):
        target = targets[grid]
        _shift(blocks, _residual(target - _project(blocks)))
        # Retry only the blocks that missed their target, usually due to clipping.
        delta = _residual(target - _project(blocks))
        row, col = np.nonzero(np.abs(delta) > 300)
        d = delta[row, col]
        for attempt in range(1, 6):
            if not row.size:
                break
            active = blocks[row, col]
            if attempt == 3:
                switch = np.abs(d) >= _STEP // 2
                d[switch] -= np.sign(d[switch]) * (2 * _STEP)
            _shift(active, d)
            blocks[row, col] = active
            if attempt < 5:
                remaining = _residual(target[row, col] - _project(active))
                retry = np.abs(remaining) > 300
                row, col, d = row[retry], col[retry], remaining[retry]


def votes(pixels: np.ndarray, x=0, y=0) -> np.ndarray:
    """Accumulate signed evidence on the repeating 40x40 grid."""
    if not (0 <= x < 8 and 0 <= y < 8):
        raise ValueError("Offsets must be in the range 0 to 7")
    result = np.zeros((_SIDE, _SIDE), dtype=np.int32)
    for blocks, grid in _strips(pixels[y:, x:]):
        score = np.abs(_residual(_project(blocks))) - _STEP // 2
        np.add.at(result, grid, score)
    return result
