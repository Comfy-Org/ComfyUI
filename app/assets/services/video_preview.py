"""Browser-playable H.264 previews of videos browsers can't play, written to previews/ under their blake3."""

import os
import uuid
from typing import Callable, Iterator

import av
from av.video.reformatter import ColorPrimaries, Colorspace, ColorTrc

import folder_paths
from app.assets.services.hashing import compute_blake3_hash
from app.assets.services.preview_limits import PREVIEW_MAX_SOURCE_PIXELS, PreviewSkipped

PREVIEW_LONG_SIDE = 1920
PREVIEW_SHORT_SIDE = 1080
# The index ahead of the media, so playback starts before the download ends.
MP4_OPTIONS = {"movflags": "+faststart"}
# The only chroma layout every browser decodes.
PIXEL_FORMAT = "yuv420p"
# A throwaway preview: fast to encode, and still visually lossless.
X264_OPTIONS = {"preset": "veryfast", "crf": "18"}
# Limited-range BT.709 with the sRGB curve browsers assume; HDR is tonemapped, not clipped.
SDR_OUTPUT = "out_color_matrix=bt709:out_range=tv:out_primaries=bt709:out_transfer=iec61966-2-1:intent=perceptual"
# Counterclockwise display rotation to the filters that apply it.
_ROTATION_FILTERS = {90: [("transpose", "cclock")], 180: [("hflip", ""), ("vflip", "")], 270: [("transpose", "clock")]}


def needs_video_preview(system_metadata: dict | None) -> bool:
    return (system_metadata or {}).get("codec") == "prores"


def _preview_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, PREVIEW_LONG_SIDE / max(width, height), PREVIEW_SHORT_SIDE / min(width, height))
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def _display_rotation(source: str) -> int:
    with av.open(source) as src:
        for _, frames in _decodable(src.demux(video=0)):
            if frames:
                return round(frames[0].rotation / 90) * 90 % 360
    return 0


def _decodable(packets: Iterator[av.Packet]) -> Iterator[tuple[av.Packet, list[av.VideoFrame | av.AudioFrame]]]:
    for packet in packets:
        try:
            yield packet, packet.decode()
        except av.InvalidDataError:
            continue


def _transcode(source: str, dest: str, interrupt_check: Callable[[], bool] | None = None) -> tuple[int, int]:
    with av.open(source) as src:
        video = src.streams.video[0]
        if video.codec_context.width * video.codec_context.height > PREVIEW_MAX_SOURCE_PIXELS:
            raise PreviewSkipped("too_large")
        rotation = _display_rotation(source)
        with av.open(dest, "w", format="mp4", options=MP4_OPTIONS) as out:
            return _encode(src, video, out, rotation, interrupt_check)


def _encode(
    src: av.container.InputContainer, video: av.VideoStream, out: av.container.OutputContainer, rotation: int, interrupt_check: Callable[[], bool] | None
) -> tuple[int, int]:
    video.thread_type = "AUTO"
    audio = src.streams.audio[0] if src.streams.audio else None
    width, height = _preview_size(video.codec_context.width, video.codec_context.height)
    rotate = _ROTATION_FILTERS.get(rotation, [])
    out_width, out_height = (height, width) if rotation in (90, 270) else (width, height)

    out_video = out.add_stream("libx264", rate=video.average_rate or video.guessed_rate)
    out_video.time_base = out_video.codec_context.time_base = video.time_base
    out_video.width, out_video.height, out_video.pix_fmt = out_width, out_height, PIXEL_FORMAT
    out_video.options = X264_OPTIONS
    out_video.codec_context.color_primaries = ColorPrimaries.BT709
    out_video.codec_context.color_trc = ColorTrc.IEC61966_2_1
    out_video.codec_context.colorspace = Colorspace.ITU709
    out_audio = out.add_stream("aac", rate=audio.rate, layout=audio.layout) if audio is not None else None

    graph = av.filter.Graph()
    graph.link_nodes(
        graph.add_buffer(template=video),
        graph.add("scale", f"w={width}:h={height}:{SDR_OUTPUT}"),
        *(graph.add(name, args) for name, args in rotate),
        graph.add("format", PIXEL_FORMAT),
        graph.add("buffersink"),
    ).configure()

    def encode_filtered():
        while True:
            try:
                frame = graph.pull()
            except (av.BlockingIOError, av.EOFError):
                return
            out.mux(out_video.encode(frame))

    for packet, frames in _decodable(src.demux(*(s for s in (video, audio) if s is not None))):
        if interrupt_check is not None and interrupt_check():
            raise PreviewSkipped("interrupted")
        for frame in frames:
            if packet.stream is video:
                graph.push(frame)
                encode_filtered()
            else:
                out.mux(out_audio.encode(frame))
    graph.push(None)
    encode_filtered()
    out.mux(out_video.encode(None))
    if out_audio is not None:
        out.mux(out_audio.encode(None))
    return out_width, out_height


def write_video_preview(source: str, interrupt_check: Callable[[], bool] | None = None) -> dict:
    """Transcode ``source`` to previews/<blake3>.mp4 and return its preview ref."""
    directory = folder_paths.get_previews_directory()
    os.makedirs(directory, exist_ok=True)
    temp_path = os.path.join(directory, f"{uuid.uuid4().hex}.mp4.tmp")
    try:
        width, height = _transcode(source, temp_path, interrupt_check)
        digest, _ = compute_blake3_hash(temp_path)
        filename = f"{digest}.mp4"
        os.replace(temp_path, os.path.join(directory, filename))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return {"filename": filename, "width": width, "height": height}
