"""Optional still-image provenance at the IMAGE boundary."""

import logging

import numpy as np
import torch

import comfyui_version


def inputs():
    return {
        "embed_provenance": ("BOOLEAN", {"default": True, "tooltip": "Embed public provenance in 8-bit pixels for RGB/RGBA images at least 320x320. Turn off to keep original precision."}),
        "provenance": ("IMAGE_PROVENANCE", {"tooltip": "Supply provider, model and action. Defaults to ComfyUI, unspecified model, created."}),
    }


def mark_decoded(images, provenance):
    if images.ndim != 4 or images.shape[-1] not in (3, 4) or min(images.shape[1:3]) < 320:
        logging.warning("Skipping image provenance: expected RGB or RGBA frames of at least 320x320.")
        return images
    if provenance is None:
        provenance = dict(provider="ComfyUI", system="ComfyUI", version=comfyui_version.__version__,
                          model_id="unspecified", action="created", assistive=False)
    return embed_batch(images, provenance)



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
