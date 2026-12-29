"""Optional image and video provenance at the IMAGE boundary."""

import logging

import numpy as np
import torch

import comfyui_version


def inputs():
    return {
        "embed_provenance": ("BOOLEAN", {"default": True, "tooltip": "Embed public provenance in 8-bit pixels for RGB/RGBA images at least 320x320. Turn off to keep original precision."}),
        "provenance": ("IMAGE_PROVENANCE", {"tooltip": "Supply provider, model and action. Defaults to ComfyUI, unspecified model, created."}),
    }


def mark_decoded(images, provenance, frames_per_clip):
    if images.ndim != 4 or images.shape[-1] not in (3, 4) or min(images.shape[1:3]) < 320:
        logging.warning("Skipping image provenance: expected RGB or RGBA frames of at least 320x320.")
        return images
    if provenance is None:
        provenance = dict(provider="ComfyUI", system="ComfyUI", version=comfyui_version.__version__,
                          model_id="unspecified", action="created", assistive=False)
    return embed_batch(images, provenance, frames_per_clip)


def _pixels(image):
    # Match the byte truncation in SaveImage.
    array = image.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(array).all():
        raise ValueError("Cannot mark or inspect non-finite image pixels")
    return np.clip(255.0 * array, 0, 255).astype(np.uint8)


def embed_batch(images, provenance, frames_per_clip=1):
    from .payload import new_record
    from .watermark import embed

    if frames_per_clip < 1 or len(images) % frames_per_clip:
        raise ValueError("Expected whole clips with a positive frame count")
    result = torch.empty_like(images, dtype=torch.float32)
    records = []
    for index, frame in enumerate(images):
        position = index % frames_per_clip
        if position == 0:
            record = new_record(**provenance)
        phase = position if frames_per_clip > 1 else None
        pixels = embed(_pixels(frame), record, frame_index=phase, frame_count=frames_per_clip)
        records.append((record, phase, frames_per_clip))
        result[index].copy_(torch.from_numpy(pixels).float().div_(255.0))
    # Keep claims on this specific node output, never in a process-wide last-image slot.
    result._comfy_provenance = tuple(records)
    return result


def read_video(images, try_recovery=False):
    from .watermark import extract_video

    return extract_video((_pixels(frame) for frame in images), try_recovery=try_recovery)


def read_batch(images, try_recovery=False):
    from .watermark import extract, recover

    records = []
    for frame in images:
        pixels = _pixels(frame)
        records.append(recover(pixels)[0] if try_recovery else extract(pixels))
    return records


# Only follow the primary pixel input of transforms that preserve frame order.
# Never infer lineage through batch selectors, composites or unknown nodes.
_PRIMARY_INPUT = {
    **dict.fromkeys((
        "ImageScale", "ImageScaleBy", "ImageScaleToTotalPixels", "ImageScaleToMaxDimension",
        "ImageUpscaleWithModel", "ImageCrop", "ImageCropV2", "ImageFlip", "ImageRotate",
        "ImageBlur", "ImageSharpen", "ImageQuantize", "ImageInvert",
    ), "image"),
    "ResizeImageMaskNode": "input",
    "SeedVR2PostProcessing": "images",
    "SaveImage": "images",
    "PreviewImage": "images",
}


def _source_records(execution_list):
    from comfy_execution.graph_utils import is_link
    from comfy_execution.utils import get_executing_context

    context = get_executing_context()
    if context is None:
        return None
    graph = execution_list.dynprompt
    link = graph.get_node(context.node_id)["inputs"]["images"]
    seen = set()
    while is_link(link) and link[1] == 0 and link[0] not in seen:
        node_id = link[0]
        seen.add(node_id)
        node = graph.get_node(node_id)
        kind = node["class_type"]
        if kind in ("VAEDecode", "VAEDecodeTiled", "EmbedImageProvenance", "EmbedVideoProvenance"):
            entry = execution_list.output_cache.get_local(node_id)
            if entry is None or not entry.outputs:
                return None
            outputs = entry.outputs[0]
            index = context.list_index or 0
            if index >= len(outputs):
                return None
            return getattr(outputs[index], "_comfy_provenance", None)
        key = _PRIMARY_INPUT.get(kind)
        if key is None:
            return None
        link = node["inputs"].get(key)
    return None


def restore_for_export(images, execution_list):
    """Repair missing claims on a private copy before PNG quantization."""
    records = _source_records(execution_list)
    if not records or len(records) != len(images):
        return images
    if images.ndim != 4 or images.shape[-1] not in (3, 4) or min(images.shape[1:3]) < 320:
        logging.warning("Skipping image provenance check on unsupported PNG dimensions.")
        return images

    from .watermark import embed, extract

    # The PNG writer must quantize in the same precision as the reader.
    result = images.float()
    for index, (frame, (record, phase, frames_per_clip)) in enumerate(zip(result, records)):
        pixels = _pixels(frame)
        present = extract(pixels)
        if present is not None:
            if present != record:
                logging.warning("Conflicting image provenance at export. Keeping the existing pixels.")
            continue
        if result is images:
            result = images.clone()
        repaired = embed(pixels, record, frame_index=phase, frame_count=frames_per_clip)
        result[index].copy_(torch.from_numpy(repaired).float().div_(255.0))
    return result
