"""Audio stream metadata for asset ingest, without waveform decoding."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def extract_audio_metadata(
    file_path: str, mime_type: str | None = None
) -> dict[str, Any] | None:
    if mime_type is not None and not mime_type.startswith("audio/"):
        return None

    try:
        import av
    except ImportError:
        logger.debug("PyAV not available; skipping audio metadata extraction for %s", file_path)
        return None

    try:
        with av.open(file_path, options={"protocol_whitelist": "file"}) as container:
            stream = next(iter(container.streams.audio), None)
            if stream is None:
                return None

            duration = None
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif len(container.streams) == 1 and container.duration is not None:
                duration = float(container.duration / av.time_base)
            sample_rate = stream.codec_context.sample_rate
            channels = stream.codec_context.channels
    except (OSError, ValueError, av.error.FFmpegError) as exc:
        logger.debug("Failed to read audio metadata from %s: %s", file_path, exc)
        return None

    metadata: dict[str, Any] = {"kind": "audio"}
    if duration is not None and duration >= 0:
        metadata["duration"] = duration
    if sample_rate is not None and sample_rate > 0:
        metadata["sample_rate"] = sample_rate
    if channels is not None and channels > 0:
        metadata["channels"] = channels
    return metadata
