"""NumPy implementation of native/lib.blood for platforms without a bundled library."""

import numpy as np

_BASIS = np.array([12, 5, -5, -12, -12, -5, 5, 12], dtype=np.int32)
# The (1,1) product has zero row and column sums. Its squared norm is 204².
_VECTOR = np.array([7, 6, 4, 1, -1, -4, -6, -7], dtype=np.int32)
_DIAGONAL = np.outer(_VECTOR, _VECTOR)
# A negative selector names the diagonal carrier. Earlier files use an
# activity threshold on the horizontal carrier, or zero for every block.
SOFT = (2856, -1)
DETAIL = (3060, -1)
STILL = (1471, 72)
GRAIN = (1471, 288)
VIDEO = (3400, 72)  # Earlier video files
# No block can reach this threshold. Only the blue low bit is used.
SPARSE = (1471, 56 * 255 + 1)
LEGACY = (1471, 0)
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


def _project(rgb, step, diagonal):
    luma = np.multiply(rgb[..., 0], 77, dtype=np.uint16)
    luma += np.multiply(rgb[..., 1], 150, dtype=np.uint16)
    luma += np.multiply(rgb[..., 2], 29, dtype=np.uint16)
    luma += 128
    luma >>= 8
    if diagonal:
        # Put zero halfway between the two targets, so both bits contribute
        # equally on a flat patch.
        return (luma * _DIAGONAL).sum(axis=(-2, -1), dtype=np.int32) + step // 2
    return luma.sum(axis=-2, dtype=np.int32) @ _BASIS


def _residual(value, step):
    return (value + step) % (2 * step) - step


def _textured(blocks, threshold):
    green = blocks[..., 1].astype(np.int16)
    return np.abs(np.diff(green, axis=-2)).sum(axis=(-2, -1)) >= threshold


def still_profile(pixels):
    """Use the lower-amplitude carrier for images with many smooth blocks."""
    rows, cols = pixels.shape[0] // 8, pixels.shape[1] // 8
    blocks = pixels[: rows * 8, : cols * 8].reshape(rows, 8, cols, 8, -1).swapaxes(1, 2)
    # Sample at most 64 x 64 complete blocks, independent of the image dimensions.
    sample = blocks[:: (rows + 63) // 64, :: (cols + 63) // 64]
    active = _textured(sample, STILL[1])
    return DETAIL if np.count_nonzero(active) * 10 >= 9 * active.size else SOFT


def _shift(rgb, delta, diagonal):
    if diagonal:
        scaled = delta[..., None, None] * _DIAGONAL
        norm = 41616
    else:
        scaled = delta[..., None, None] * _BASIS
        norm = 5408
    # Blood's signed division truncates towards zero, unlike NumPy's //.
    shifts = np.sign(scaled) * ((np.abs(scaled) + norm // 2) // norm)
    rgb[...] = np.clip(rgb + shifts.astype(np.int16)[..., None], 0, 255)


def mark(pixels: np.ndarray, bits: np.ndarray, profile=STILL) -> None:
    """Mark complete 8x8 RGB blocks in place, preserving alpha and the partial edges."""
    if min(pixels.shape[:2]) < _SIDE * 8 or bits.size != _SIDE * _SIDE or np.any(bits > 1):
        raise ValueError("Expected a 320x320 or larger image and 1600 binary values")
    step, threshold = profile
    diagonal = threshold == -1
    targets = bits.reshape(_SIDE, _SIDE).astype(np.int32)
    for blocks, grid in _strips(pixels):
        coded = targets[grid]
        target = coded * step
        textured = _textured(blocks, threshold) if threshold > 0 else True
        _shift(blocks, _residual(target - _project(blocks, step, diagonal), step) * textured, diagonal)
        # Retry only the blocks that missed their target, usually due to clipping.
        delta = _residual(target - _project(blocks, step, diagonal), step)
        row, col = np.nonzero(textured & (np.abs(delta) > 300))
        d = delta[row, col]
        for attempt in range(1, 6):
            if not row.size:
                break
            active = blocks[row, col]
            if attempt == 3:
                switch = np.abs(d) >= step // 2
                d[switch] -= np.sign(d[switch]) * (2 * step)
            _shift(active, d, diagonal)
            blocks[row, col] = active
            if attempt < 5:
                remaining = _residual(target[row, col] - _project(active, step, diagonal), step)
                retry = np.abs(remaining) > 300
                row, col, d = row[retry], col[retry], remaining[retry]

        if threshold > 0:
            blue = blocks[..., 3, 3, 2]
            blue[...] = (blue & 254) | coded


def votes(pixels: np.ndarray, x=0, y=0, profile=STILL) -> np.ndarray:
    """Accumulate signed evidence on the repeating 40x40 grid."""
    if not (0 <= x < 8 and 0 <= y < 8):
        raise ValueError("Offsets must be in the range 0 to 7")
    step, threshold = profile
    diagonal = threshold == -1
    result = np.zeros((_SIDE, _SIDE), dtype=np.int32)
    for blocks, grid in _strips(pixels[y:, x:]):
        score = np.abs(_residual(_project(blocks, step, diagonal), step)) - step // 2
        if threshold > 0:
            sparse = np.where(blocks[..., 3, 3, 2] & 1, 16, -16)
            score = np.where(_textured(blocks, threshold), score, sparse)
        np.add.at(result, grid, score)
    return result


def diagonal_probe(luma):
    """Compute the diagonal projection at all 64 offsets in one tile."""
    windows = np.lib.stride_tricks.sliding_window_view
    horizontal = windows(luma, 8, axis=1) @ _VECTOR
    values = windows(horizontal, 8, axis=0) @ _VECTOR
    return values.reshape(_SIDE, 8, _SIDE, 8).transpose(1, 3, 0, 2)


def reconstruction_votes(pixels):
    """Pool smooth blocks on the original grid after a lossy reconstruction."""
    total = np.zeros((_SIDE, _SIDE))
    weight = np.zeros_like(total)
    for blocks, grid in _strips(pixels):
        luma = blocks @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        # High-contrast coefficients wrap to other quantization intervals.
        # Their signs become unreliable after a VAE round trip.
        confidence = 1 / (1 + (luma.var(axis=(-2, -1)) / 4) ** 3)
        projection = np.einsum("ijkl,kl->ij", luma, _DIAGONAL) / 204
        np.add.at(total, grid, projection * confidence)
        np.add.at(weight, grid, confidence)

    measured = total / np.maximum(weight, 0.25)
    measured /= max(np.abs(measured).mean(), 0.25)
    estimate = measured
    # Neighboring blocks share edges with opposite signs. Subtract their
    # estimated leakage using bounded soft decisions on the repeating grid.
    for _ in range(5):
        signs = np.clip(2 * estimate, -1, 1)
        estimate = measured.copy()
        for axis in (0, 1):
            estimate += 0.24 * np.roll(signs, 1, axis) + 0.16 * np.roll(signs, -1, axis)
    return estimate, weight
