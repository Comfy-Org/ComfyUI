"""Optional still-image provenance at the IMAGE boundary."""

import numpy as np
import torch


def _pixels(image):
    # Match the byte truncation in SaveImage.
    array = image.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(array).all():
        raise ValueError("Cannot mark or inspect non-finite image pixels")
    return np.clip(255.0 * array, 0, 255).astype(np.uint8)


def embed_batch(images, provenance):
    from .payload import new_record
    from .watermark import embed

    result = torch.empty_like(images, dtype=torch.float32)
    for index, frame in enumerate(images):
        pixels = embed(_pixels(frame), new_record(**provenance))
        result[index].copy_(torch.from_numpy(pixels).float().div_(255.0))
    return result


def read_batch(images, try_recovery=False):
    from .watermark import extract, recover

    records = []
    for frame in images:
        pixels = _pixels(frame)
        records.append(recover(pixels)[0] if try_recovery else extract(pixels))
    return records
