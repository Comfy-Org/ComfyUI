from av.bitstream import BitStreamFilterContext
from av.container import InputContainer
from av.subtitles.stream import SubtitleStream
from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc, VideoReformatter
from fractions import Fraction
from typing import Iterator, Optional
from .._input import AudioInput, VideoInput
from .._input.video_types import check_chunk_args, frames_as
import av
import io
import itertools
import json
import numpy as np
import math
import os
import struct
import torch
from .._util import VideoContainer, VideoCodec, VideoComponents, VideoChunk, normalize_crop_rect
import comfy.memory_management
import comfy.utils
import comfy_aimdo.host_buffer
import comfy_aimdo.torch
import ctypes
import logging
import psutil


VIDEO_ENCODERS = {
    VideoCodec.H264: "h264",
    VideoCodec.AV1: "libsvtav1",
    VideoCodec.PRORES: "prores_ks",
}
VIDEO_CONTAINER_FORMATS = {
    VideoContainer.MP4: "mp4",
    VideoContainer.MKV: "matroska",
    VideoContainer.WEBM: "webm",
    VideoContainer.MOV: "mov",
}
WEBM_STREAM_CODECS = {
    "video": {"av1", "vp8", "vp9"},
    "audio": {"opus", "vorbis"},
    "subtitle": {"webvtt"},
}
BT2020_NCL = 9
BT709_NCL = 1
HDR_COLOR_TRANSFERS = {
    "HDR": ColorTrc.ARIB_STD_B67,
    "HDR PQ": ColorTrc.SMPTE2084,
}
VIDEO_COLOR_TRANSFERS = {
    "sRGB": ColorTrc.IEC61966_2_1,
    **HDR_COLOR_TRANSFERS,
}
VIDEO_TRANSFER_COLOR_SPACES = {
    ColorTrc.BT709: "sRGB",
    ColorTrc.IEC61966_2_1: "sRGB",
    ColorTrc.ARIB_STD_B67: "HDR",
    ColorTrc.SMPTE2084: "HDR PQ",
}


def container_to_output_format(container_format: str | None) -> str | None:
    """
    A container's `format` may be a comma-separated list of formats.
    E.g., iso container's `format` may be `mov,mp4,m4a,3gp,3g2,mj2`.
    However, writing to a file/stream with `av.open` requires a single format,
    or `None` to auto-detect.
    """
    if not container_format:
        return None  # Auto-detect

    if "," not in container_format:
        return container_format

    formats = container_format.split(",")
    return formats[0]

def get_open_write_kwargs(
    dest: str | io.BytesIO, container_format: str, to_format: str | None
) -> dict:
    """Get kwargs for writing a `VideoFromFile` to a file/stream with `av.open`"""
    is_write_to_buffer = isinstance(dest, io.BytesIO)
    open_kwargs = {"mode": "w"}

    if is_write_to_buffer:
        # Set output format explicitly, since it cannot be inferred from file extension
        if to_format == VideoContainer.AUTO:
            to_format = container_format.lower()
        elif isinstance(to_format, VideoContainer):
            to_format = VIDEO_CONTAINER_FORMATS[to_format]
        elif isinstance(to_format, str):
            to_format = to_format.lower()
        open_kwargs["format"] = container_to_output_format(to_format)

    output_format = open_kwargs["format"] if is_write_to_buffer else os.path.splitext(dest)[1].lower().lstrip(".")
    if output_format in ("mov", "mp4"):
        # Preserve custom metadata tags (workflow, prompt, extra_pnginfo) in isobmff.
        movflags = "use_metadata_tags" if is_write_to_buffer else "use_metadata_tags+faststart"
        open_kwargs["options"] = {"movflags": movflags}

    return open_kwargs


def video_stream_bit_depth(stream) -> int:
    if stream is None or stream.format is None or not stream.format.components:
        return 8
    return max(component.bits for component in stream.format.components)


def video_stream_chroma_subsampling(stream) -> str | None:
    if stream is None or stream.format is None or stream.format.is_rgb or len(stream.format.components) < 3:
        return None
    return {(2, 2): "444", (1, 2): "422", (1, 1): "420"}.get((stream.format.chroma_width(2), stream.format.chroma_height(2)))


def isobmff_hevc_filter(output_container, stream, out_stream):
    """Apple players need the 'hvc1' sample entry, not FFmpeg's default 'hev1'. Annex B input without
    extradata makes the muxer build hvcC from the first packet and strip in-band parameter sets;
    'hvc1' sources already have a complete hvcC and only need the tag PyAV reset."""
    if output_container.format.name not in ("mp4", "mov") or stream.codec.canonical_name != "hevc":
        return None
    try:
        codec_tag = stream.codec_context.codec_tag
    except UnicodeDecodeError:
        codec_tag = ""
    if codec_tag == "hvc1":
        out_stream.codec_context.codec_tag = "hvc1"
        return None
    hevc_filter = BitStreamFilterContext("hevc_mp4toannexb", stream, out_stream)
    out_stream.codec_context.codec_tag = "hvc1"
    out_stream.codec_context.extradata = None
    return hevc_filter


def filter_hevc_packet(hevc_filter, packet):
    if packet.has_sidedata("new_extradata"):
        raise ValueError("HEVC with multiple sample descriptions cannot be remuxed as hvc1; re-encode it instead")
    return hevc_filter.filter(packet)


class FrameHostBuffer(comfy_aimdo.host_buffer.HostBuffer):
    def __del__(self):
        if self.size:
            self.truncate(0, do_unregister=False)
        super().__del__()


def reserve_host_buffer() -> FrameHostBuffer:
    reservation = psutil.virtual_memory().total + psutil.swap_memory().total
    hostbuf = FrameHostBuffer(0, 0, reservation, mark_cold=False)
    hostbuf.extend(1, register=False)
    return hostbuf


class HostFrames:
    """Frames written into reserved address space, committed as they arrive so the buffer never moves or overallocates."""

    def __init__(self):
        self.hostbuf = reserve_host_buffer()
        self.shape = None
        self.count = 0

    def append(self, frame: np.ndarray) -> None:
        self.shape = self.shape or frame.shape
        address = self.hostbuf.extend(frame.nbytes, reallocate=self.count == 0, register=False)
        row = (ctypes.c_uint8 * frame.nbytes).from_address(address)
        np.copyto(np.frombuffer(row, dtype=np.float32).reshape(self.shape), frame)
        self.count += 1

    def tensor(self) -> torch.Tensor:
        frames = comfy_aimdo.torch.hostbuf_to_tensor(self.hostbuf).view(torch.float32).view(self.count, *self.shape)
        frames.untyped_storage()._comfy_hostbuf = self.hostbuf
        return frames


def host_frames() -> HostFrames | None:
    if not comfy.memory_management.aimdo_enabled:
        return None
    try:
        return HostFrames()
    except RuntimeError:
        logging.warning("Could not reserve a host buffer for video frames")
        return None


def _host_empty(shape: tuple[int, ...], like: np.ndarray) -> np.ndarray:
    """An uninitialised array from torch's allocator. numpy asks for huge pages on large arrays, and where the kernel
    then compacts memory on each first touch (transparent huge pages with defrag=madvise, fragmented RAM) filling the
    frames ran over ten times slower."""
    return torch.empty(shape, dtype=torch.from_numpy(like[:0]).dtype).numpy()


class FrameChunks:
    """Without aimdo: frames in blocks of up to CHUNK frames and BLOCK_BYTES, copied into one tensor at the end, each
    block freed once copied, so the frames are held about once (plus a block) without knowing how many there will be.
    A video too big for memory fails with an out-of-memory error, as stacking a list did."""

    CHUNK = 32
    BLOCK_BYTES = 256 << 20

    def __init__(self):
        self.blocks: list[np.ndarray | None] = []
        self.count = 0
        self.rows = self.CHUNK

    def append(self, frame: np.ndarray) -> None:
        if self.count == 0:
            self.rows = max(1, min(self.CHUNK, self.BLOCK_BYTES // max(1, frame.nbytes)))
        if self.count % self.rows == 0:
            self.blocks.append(_host_empty((self.rows, *frame.shape), frame))
        self.blocks[-1][self.count % self.rows] = frame
        self.count += 1

    def __len__(self) -> int:
        return self.count

    def tensor(self) -> torch.Tensor:
        first = self.blocks[0]
        eight_bit = first.dtype == np.uint8  # 8-bit video: made float here, many frames at a time, as stacking did
        out = torch.from_numpy(_host_empty((self.count, *first.shape[1:]), first[:0].astype(np.float32) if eight_bit else first))
        rows = out.numpy()
        for i, block in enumerate(self.blocks):
            start = i * self.rows
            n = min(self.rows, self.count - start)
            if eight_bit:
                torch.div(torch.from_numpy(block[:n]), 255.0, out=out[start:start + n])
            else:
                rows[start:start + n] = block[:n]
            self.blocks[i] = None
        self.blocks = []
        return out


def frame_store() -> "HostFrames | FrameChunks":
    """Where decoded frames go: aimdo's host buffer when aimdo is on, else blocks copied together at the end."""
    return host_frames() or FrameChunks()


def frames_to_tensor(frames, store: "HostFrames | FrameChunks") -> torch.Tensor:
    for frame in frames:
        store.append(frame)
    if isinstance(store, HostFrames):
        return store.tensor() if store.count > 0 else torch.zeros(0, 0, 0, 3)
    return store.tensor() if len(store) else torch.zeros(0, 0, 0, 3)


def _accurate_8bit_flags():
    """Without these, swscale's 4:2:0 shortcut copies chroma over 2x2 pixels: up to 150 levels off float32 at edges."""
    try:
        from av.video.reformatter import Interpolation
        return Interpolation.BILINEAR | Interpolation.ACCURATE_RND | Interpolation.FULL_CHR_H_INT
    except (ImportError, AttributeError, TypeError):
        return None


ACCURATE_8BIT_FLAGS = _accurate_8bit_flags()


def last_decodable_audio_stream(container: InputContainer):
    """Streams FFmpeg has no decoder for have no codec context, and decoding their
    packets crashes the process (e.g. APAC spatial-audio track in iPhone)."""
    stream = next(
        (s for s in reversed(container.streams.audio) if s.codec_context is not None),
        None,
    )
    if stream is None and len(container.streams.audio):
        logging.warning("No decodable audio stream found in video; ignoring audio.")
    return stream


def probe_audio_params(container: InputContainer, audio_stream, max_packets: int = 200):
    """Containers probed only up to a window (mpegts) leave audio codec parameters unset when
    audio starts beyond it; learn them by decoding ahead. The caller must seek back afterwards.
    Returns (sample_rate, channels), zeros when the stream never yields a decodable frame."""
    for i, packet in enumerate(container.demux(audio_stream)):
        try:
            frames = packet.decode()
        except av.error.FFmpegError:
            frames = ()
        if frames:
            return frames[0].sample_rate, frames[0].layout.nb_channels
        if i >= max_packets:
            break
    return 0, 0


def write_output_metadata(container: InputContainer, output, metadata: dict | None):
    """Copy the source container's metadata, then overlay the caller's tags."""
    for key, value in container.metadata.items():
        if metadata is None or key not in metadata:
            output.metadata[key] = value
    if metadata is not None:
        for key, value in metadata.items():
            output.metadata[key] = value if isinstance(value, str) else json.dumps(value)


def video_output_config(path: str | io.BytesIO, format: VideoContainer, codec: VideoCodec) -> tuple[dict, VideoContainer, VideoCodec]:
    if isinstance(format, str):
        format = VideoContainer(format)
    if isinstance(codec, str):
        codec = VideoCodec(codec)

    if format == VideoContainer.AUTO:
        extension = os.path.splitext(os.fspath(path))[1].lower() if isinstance(path, (str, os.PathLike)) else ""
        format = {
            ".mp4": VideoContainer.MP4,
            ".mkv": VideoContainer.MKV,
            ".webm": VideoContainer.WEBM,
            ".mov": VideoContainer.MOV,
        }.get(extension, VideoContainer.MOV if codec == VideoCodec.PRORES else VideoContainer.MP4)
    if codec == VideoCodec.AUTO:
        codec = VideoCodec.AV1 if format == VideoContainer.WEBM else VideoCodec.H264
    if format == VideoContainer.WEBM and codec != VideoCodec.AV1:
        raise ValueError("WebM output requires the AV1 codec")
    if codec == VideoCodec.PRORES and format not in (VideoContainer.MOV, VideoContainer.MKV):
        raise ValueError("ProRes output requires a MOV or MKV container")

    # FFmpeg's faststart pass reopens the output by filename, so it cannot be used with file-like objects.
    open_kwargs = {"mode": "w", "format": VIDEO_CONTAINER_FORMATS[format]}
    if format in (VideoContainer.MP4, VideoContainer.MOV):
        movflags = "use_metadata_tags+faststart" if isinstance(path, (str, os.PathLike)) else "use_metadata_tags"
        open_kwargs["options"] = {"movflags": movflags}
    return open_kwargs, format, codec


def set_video_color_properties(target, color_space):
    is_hdr = color_space in HDR_COLOR_TRANSFERS
    target.color_primaries = ColorPrimaries.BT2020 if is_hdr else ColorPrimaries.BT709
    target.color_trc = VIDEO_COLOR_TRANSFERS[color_space]
    target.colorspace = BT2020_NCL if is_hdr else BT709_NCL
    target.color_range = ColorRange.MPEG


def copy_color_properties(source, target):
    target.color_primaries = source.color_primaries
    target.color_trc = source.color_trc
    target.colorspace = source.colorspace
    target.color_range = source.color_range


def video_stream_color_space(stream) -> str | None:
    if stream is None:
        return None
    return VIDEO_TRANSFER_COLOR_SPACES.get(stream.color_trc)


def video_encoder_options(
    codec: VideoCodec, crf: float | None, preset: str | None = None, pix_fmt: str | None = None
) -> dict[str, str]:
    if codec == VideoCodec.PRORES:
        return {"profile": "hq" if pix_fmt is not None and pix_fmt.startswith("yuv422p") else "4444", "alpha_bits": "16"}
    if crf is None:
        crf = 24 if codec == VideoCodec.AV1 else 18
    options = {}
    if preset is not None and codec == VideoCodec.H264:
        options["preset"] = preset
    if codec == VideoCodec.AV1 and crf == 0:
        options["svtav1-params"] = "lossless=1"
    else:
        options["crf"] = str(crf)
    return options


def video_pixel_format(codec: VideoCodec, bit_depth: int, chroma_subsampling: str | None = None, has_alpha: bool = False) -> str:
    subsampling_order = ("444", "422", "420")
    default_subsampling = "444" if codec == VideoCodec.PRORES else "420"
    if chroma_subsampling is None:
        chroma_subsampling = default_subsampling
    if chroma_subsampling not in subsampling_order:
        raise ValueError(f"Unsupported chroma subsampling: {chroma_subsampling}")
    encoder_formats = av.codec.Codec(VIDEO_ENCODERS[codec], "w").video_formats
    supported_formats = {}
    for subsampling in subsampling_order:
        candidates = [
            pixel_format for pixel_format in encoder_formats
            if pixel_format.name.startswith((f"yuv{subsampling}p", f"yuva{subsampling}p"))
            and pixel_format.name.endswith(("p", "le"))
        ]
        if candidates:
            supported_formats[subsampling] = candidates
    if chroma_subsampling not in supported_formats:
        requested_index = subsampling_order.index(chroma_subsampling)
        fallback = min(supported_formats, key=lambda subsampling: abs(subsampling_order.index(subsampling) - requested_index))
        logging.warning("%s does not support %s chroma subsampling; saving as %s instead.", VIDEO_ENCODERS[codec], chroma_subsampling, fallback)
        chroma_subsampling = fallback
    candidates = supported_formats[chroma_subsampling]
    save_alpha = has_alpha and any(pixel_format.name.startswith("yuva") for pixel_format in candidates)
    formats = {
        pixel_format.components[0].bits: pixel_format.name
        for pixel_format in candidates
        if pixel_format.name.startswith("yuva") == save_alpha
    }
    depth = max((depth for depth in formats if depth <= bit_depth), default=min(formats))
    if depth < bit_depth:
        logging.warning("%s does not support %d-bit color; saving at %d-bit instead.", VIDEO_ENCODERS[codec], bit_depth, depth)
    if has_alpha and not save_alpha:
        logging.warning("%s output does not support alpha; the alpha channel will be discarded.", codec.value.upper())
    return formats[depth]


def webm_streams_compatible(streams) -> bool:
    for stream in streams:
        allowed_codecs = WEBM_STREAM_CODECS.get(stream.type)
        if allowed_codecs is not None and stream.codec_context is not None and stream.codec.canonical_name not in allowed_codecs:
            return False
    return True


def _rotation_quadrant(frame: av.VideoFrame) -> int:
    return int(round(frame.rotation // 90)) % 4 if frame.rotation else 0


class _FrameOrientationReader:
    def __init__(self):
        self.graph = av.filter.Graph()
        self.encoder = None
        self.reformatter = None

    def read(self, frame: av.VideoFrame) -> tuple[int, bool]:
        if not self.graph.configured:
            self.graph.threads = 1
            self.graph.link_nodes(self.graph.add_buffer(template=frame),
                                  self.graph.add("sidedata", "mode=select:type=DISPLAYMATRIX"),
                                  self.graph.add("buffersink"))
            self.graph.configure()
        self.graph.push(frame)
        try:
            sample = self.graph.pull()
        except av.error.BlockingIOError:  # No display matrix on this frame.
            return 0, False

        # FFmpeg's TIFF encoder converts the matrix to EXIF orientation. Reading the
        # one-pixel TIFF avoids PyAV 17-19 wrapping metadata owned by other side data.
        if self.encoder is None:
            self.encoder = av.CodecContext.create("tiff", "w")
            self.encoder.width = self.encoder.height = 1
            self.encoder.pix_fmt = "gray"
            self.encoder.time_base = frame.time_base
            self.encoder.thread_count = 1
            # frame.reformat() would reconfigure PyAV's shared converter between full-size frames.
            self.reformatter = VideoReformatter()
        sample = self.reformatter.reformat(sample, 1, 1, "gray", interpolation="POINT", threads=1)
        packet, = self.encoder.encode(sample)
        # The TIFF encoder writes a little-endian directory with an inline SHORT for Orientation.
        data = memoryview(packet)
        directory, = struct.unpack_from("<I", data, 4)
        count, = struct.unpack_from("<H", data, directory)
        start = directory + 2
        for tag, value in struct.iter_unpack("<H6xH2x", data[start:start + 12 * count]):
            if tag == 274:
                return _rotation_quadrant(frame), value in (2, 4, 5, 7)
        return 0, False


def conformed_output_slot(start, end, last_slot):
    slot = math.floor(start + Fraction(1, 2))
    return None if slot == last_slot or slot >= end else slot


def conformed_frame_indices(frame_count, source_rate, target_rate):
    slots_per_frame = Fraction(target_rate) / Fraction(source_rate)
    indices = []
    for index in range(frame_count):
        slot = conformed_output_slot(index * slots_per_frame, (index + 1) * slots_per_frame, len(indices) - 1)
        if slot is not None:
            indices.extend(indices[-1:] * (slot - len(indices)))
            indices.append(index)
    indices.extend(indices[-1:] * (math.floor(frame_count * slots_per_frame + Fraction(1, 2)) - len(indices)))
    return indices


def conformed_frame_count(frame_count, source_rate, target_rate):
    if source_rate == target_rate:
        return frame_count
    return len(conformed_frame_indices(frame_count, source_rate, target_rate))


def conformed_frame_chunks(chunks, source_rate, target_rate, chunk_frames):
    """The frames conformed_frame_indices picks from (images, alpha) chunks, as (images, alpha) chunks of at most
    chunk_frames, holding one source chunk at a time."""
    slots_per_frame = Fraction(target_rate) / Fraction(source_rate)
    held = (None, None)  # the last frame picked so far (images, alpha), each one frame long
    out_count = index = 0

    def pick(tensor, last, rows):
        """rows index tensor; -1 repeats last, the frame held from an earlier chunk."""
        if tensor is None:
            return None
        repeats = rows.count(-1)
        picked = tensor[rows[repeats:]]
        return torch.cat([last.expand(repeats, *last.shape[1:]), picked]) if repeats else picked

    for images, alpha in chunks:
        rows = []
        for row in range(images.shape[0]):
            slot = conformed_output_slot((index + row) * slots_per_frame, (index + row + 1) * slots_per_frame,
                                         out_count - 1)
            if slot is not None:
                rows.extend([rows[-1] if rows else -1] * (slot - out_count))
                rows.append(row)
                out_count = slot + 1
        index += images.shape[0]
        for start in range(0, len(rows), chunk_frames):
            part = rows[start:start + chunk_frames]
            yield pick(images, held[0], part), pick(alpha, held[1], part)
        if rows:
            held = (pick(images, held[0], rows[-1:]), pick(alpha, held[1], rows[-1:]))
    tail = math.floor(index * slots_per_frame + Fraction(1, 2)) - out_count
    if held[0] is not None:
        for start in range(0, max(tail, 0), chunk_frames):
            part = [-1] * min(chunk_frames, tail - start)
            yield pick(held[0], held[0], part), pick(held[1], held[1], part)


def conformed_waveform(audio, sample_rate, channels):
    waveform = audio["waveform"]
    source_rate = int(audio["sample_rate"])
    if source_rate == sample_rate and waveform.shape[1] == channels:
        return waveform
    layouts = {1: "mono", 2: "stereo", 6: "5.1"}
    if waveform.shape[1] not in layouts or channels not in layouts:
        raise ValueError("Cannot materialize accumulated videos with incompatible audio")
    frame = av.AudioFrame.from_ndarray(
        waveform[0].float().cpu().contiguous().numpy(), format="fltp", layout=layouts[waveform.shape[1]]
    )
    frame.sample_rate = source_rate
    resampler = av.AudioResampler(format="fltp", layout=layouts[channels], rate=sample_rate)
    resampled = resampler.resample(frame) + resampler.resample(None)
    return torch.from_numpy(np.concatenate([part.to_ndarray() for part in resampled], axis=1)).unsqueeze(0)


class VideoFromFile(VideoInput):
    """
    Class representing video input from a file.
    """

    def __init__(self, file: str | io.BytesIO, *, start_time: float=0, duration: float=0,
                 crop: tuple[int, int, int, int] | None = None):
        """
        Initialize the VideoFromFile object based off of either a path on disk or a BytesIO object
        containing the file contents.
        """
        self.__file = file
        self.__start_time = start_time
        self.__duration = duration
        self.__crop = crop

    def get_stream_source(self) -> str | io.BytesIO:
        """
        Return the underlying file source for efficient streaming.
        This avoids unnecessary memory copies when the source is already a file path.
        """
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)
        return self.__file

    def get_active_trim_window(self) -> tuple[float, float]:
        start_time = self.__start_time
        if start_time < 0:
            start_time = max(self._get_raw_duration() + start_time, 0.0)
        return float(start_time), float(self.__duration)

    def get_active_crop_rect(self) -> tuple[int, int, int, int] | None:
        if self.__crop is None:
            return None
        return normalize_crop_rect(*self.__crop, *self._get_display_dimensions())

    def get_dimensions(self) -> tuple[int, int]:
        """
        Returns the dimensions of the video input.

        Returns:
            Tuple of (width, height)
        """
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)  # Reset the BytesIO object to the beginning
        with av.open(self.__file, mode='r') as container:
            for stream in container.streams:
                if stream.type == 'video':
                    assert isinstance(stream, av.VideoStream)
                    if self.__crop is None:
                        return stream.width, stream.height

                    display_width, display_height = self._get_display_dimensions()
                    rect = normalize_crop_rect(*self.__crop, display_width, display_height)
                    if rect is not None:
                        return rect[2], rect[3]
                    return display_width, display_height
        raise ValueError(f"No video stream found in file '{self.__file}'")

    def _get_display_dimensions(self) -> tuple[int, int]:
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)
        with av.open(self.__file, mode='r') as container:
            for stream in container.streams:
                if stream.type == 'video':
                    assert isinstance(stream, av.VideoStream)
                    width, height = stream.width, stream.height
                    try:
                        frame = next(container.decode(stream), None)
                    except av.error.FFmpegError:
                        frame = None
                    if frame is not None and _rotation_quadrant(frame) % 2:
                        width, height = height, width
                    return width, height
        raise ValueError(f"No video stream found in file '{self.__file}'")

    def get_bit_depth(self) -> int:
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)  # Reset the BytesIO object to the beginning
        with av.open(self.__file, mode="r") as container:
            video_stream = container.streams.video[0] if len(container.streams.video) > 0 else None
            return video_stream_bit_depth(video_stream)

    def get_color_space(self) -> str:
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)
        with av.open(self.__file, mode="r") as container:
            video_stream = container.streams.video[0] if len(container.streams.video) > 0 else None
            return video_stream_color_space(video_stream) or "sRGB"

    def get_chroma_subsampling(self) -> str | None:
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)
        with av.open(self.__file, mode="r") as container:
            video_stream = container.streams.video[0] if len(container.streams.video) > 0 else None
            return video_stream_chroma_subsampling(video_stream)

    def get_duration(self) -> float:
        """
        Returns the duration of the video in seconds.

        Returns:
            Duration in seconds
        """
        raw_duration = self._get_raw_duration()
        if self.__start_time < 0:
            duration_from_start = min(raw_duration, -self.__start_time)
        else:
            duration_from_start = raw_duration - self.__start_time
        if self.__duration:
            return min(self.__duration, duration_from_start)
        return duration_from_start

    def _get_raw_duration(self) -> float:
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)
        with av.open(self.__file, mode="r") as container:
            if container.duration is not None:
                return float(container.duration / av.time_base)

            # Fallback: calculate from frame count and frame rate
            video_stream = next(
                (s for s in container.streams if s.type == "video"), None
            )
            if video_stream and video_stream.frames and video_stream.average_rate:
                return float(video_stream.frames / video_stream.average_rate)

            # Last resort: decode frames to count them
            if video_stream and video_stream.average_rate:
                frame_count = 0
                container.seek(0)
                frame_iterator = (
                    container.decode(video_stream)
                    if video_stream.codec.capabilities & 0x100
                    else container.demux(video_stream)
                )
                for packet in frame_iterator:
                    frame_count += 1
                if frame_count > 0:
                    return float(frame_count / video_stream.average_rate)

        raise ValueError(f"Could not determine duration for file '{self.__file}'")

    def get_frame_count(self) -> int:
        """
        Returns the number of frames in the video without materializing them as
        torch tensors.
        """
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)

        with av.open(self.__file, mode="r") as container:
            video_stream = self._get_first_video_stream(container)
            # 1. Prefer the frames field if available and usable
            if (
                video_stream.frames
                and video_stream.frames > 0
                and not self.__start_time
                and not self.__duration
            ):
                return int(video_stream.frames)

            # 2. Try to estimate from duration and average_rate using only metadata
            if (
                getattr(video_stream, "duration", None) is not None
                and getattr(video_stream, "time_base", None) is not None
                and video_stream.average_rate
            ):
                raw_duration = float(video_stream.duration * video_stream.time_base)
                if self.__start_time < 0:
                    duration_from_start = min(raw_duration, -self.__start_time)
                else:
                    duration_from_start = raw_duration - self.__start_time
                duration_seconds = (
                    min(self.__duration, duration_from_start) if self.__duration else duration_from_start
                )
                estimated_frames = int(round(duration_seconds * float(video_stream.average_rate)))
                if estimated_frames > 0:
                    return estimated_frames

            # 3. Last resort: decode frames and count them (streaming)
            start_time, duration = self.get_active_trim_window()
            frame_count = 1
            start_pts = int(start_time / video_stream.time_base)
            end_pts = int((start_time + duration) / video_stream.time_base) if duration else None
            container.seek(start_pts, stream=video_stream)
            frame_iterator = (
                container.decode(video_stream)
                if video_stream.codec.capabilities & 0x100
                else container.demux(video_stream)
            )
            for frame in frame_iterator:
                if frame.pts >= start_pts:
                    break
            else:
                raise ValueError(f"Could not determine frame count for file '{self.__file}'\nNo frames exist for start_time {self.__start_time}")
            for frame in frame_iterator:
                if end_pts is not None and frame.pts >= end_pts:
                    break
                frame_count += 1
            return frame_count

    def get_frame_rate(self) -> Fraction:
        """
        Returns the average frame rate of the video using container metadata
        without decoding all frames.
        """
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)

        with av.open(self.__file, mode="r") as container:
            video_stream = self._get_first_video_stream(container)
            # Preferred: use PyAV's average_rate (usually already a Fraction-like)
            if video_stream.average_rate:
                return Fraction(video_stream.average_rate)

            # Fallback: estimate from frames + duration if available
            if video_stream.frames and container.duration:
                duration_seconds = float(container.duration / av.time_base)
                if duration_seconds > 0:
                    return Fraction(video_stream.frames / duration_seconds).limit_denominator()

            # Last resort: match get_components_internal default
            return Fraction(1)

    def get_container_format(self) -> str:
        """
        Returns the container format of the video (e.g., 'mp4', 'mov', 'avi').

        Returns:
            Container format as string
        """
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)
        with av.open(self.__file, mode='r') as container:
            return container.format.name

    def _seek_trim_window(self, container: InputContainer, video_stream) -> tuple[int, int]:
        start_time, duration = self.get_active_trim_window()
        start_pts = int(start_time / video_stream.time_base)
        end_pts = int((start_time + duration) / video_stream.time_base)
        if start_pts != 0:
            container.seek(start_pts, stream=video_stream)
        return start_pts, end_pts

    def _decode_trim_window(self, container: InputContainer, video: bool = True, audio: dict | None = None,
                            eight_bit: bool = False):
        """Yields [H, W, C] frames (alpha as channel 4); get_components, decode_chunked and get_audio share it."""
        video_stream = self._get_first_video_stream(container)
        video_stream.thread_type = "AUTO"
        start_time, duration = self.get_active_trim_window()

        audio_frames = []
        start_pts, end_pts = self._seek_trim_window(container, video_stream)
        accurate_8bit = None

        image_format = 'gbrpf32le'
        alpha_channel = False
        align_graph = None

        streams = [video_stream] if video else []
        has_first_audio_frame = False
        checked_alpha = False
        orientation_reader = _FrameOrientationReader()
        orientation = None
        apng = container.format.name == "apng"
        crop_rect = None
        crop_resolved = False

        # Default to False so we decode until EOF if duration is 0
        video_done = not video
        audio_done = True

        audio_stream = last_decodable_audio_stream(container) if audio is not None else None
        if audio_stream is not None:
            streams += [audio_stream]
            resampler = av.audio.resampler.AudioResampler(format='fltp')
            audio_done = False
        if audio is not None:
            audio["frames"] = audio_frames
            audio["stream"] = audio_stream
        if not streams:
            return

        for packet in container.demux(*streams):
            if video_done and audio_done:
                break

            if packet.stream.type == "video":
                if video_done:
                    continue
                try:
                    for frame in packet.decode():
                        # APNG carries the file's display matrix on the first frame only.
                        if orientation is None or not apng:
                            orientation = orientation_reader.read(frame)
                        if frame.pts < start_pts:
                            continue
                        if duration and frame.pts >= end_pts:
                            video_done = True
                            break

                        if not checked_alpha:
                            for comp in frame.format.components:
                                if comp.is_alpha or frame.format.name == "pal8":
                                    alpha_channel = True
                                    break
                            if frame.format.name in ("yuvj420p", "yuvj422p", "yuvj444p", "rgb24", "rgba", "pal8"):
                                if alpha_channel:
                                    image_format = 'rgba'
                                else:
                                    image_format = 'rgb24'
                            elif eight_bit and ACCURATE_8BIT_FLAGS is not None and all(
                                c.bits <= 8 for c in frame.format.components
                            ):
                                accurate_8bit = ACCURATE_8BIT_FLAGS
                                image_format = 'rgba' if alpha_channel else 'rgb24'
                            else:
                                if alpha_channel:
                                    image_format = 'gbrapf32le'
                                else:
                                    image_format = 'gbrpf32le'

                            checked_alpha = True

                        if frame.format.name in (
                            'gbrpf16le', 'gbrpf16be', 'gbrapf16le', 'gbrapf16be', 'grayf16le', 'grayf16be',
                            'gbrpf32le', 'gbrpf32be', 'gbrapf32le', 'gbrapf32be', 'grayf32le', 'grayf32be',
                        ):
                            # Read float planes directly: swscale can clip HDR values when converting float formats.
                            byte_order = '>' if frame.format.is_big_endian else '<'
                            dtype = np.dtype(f'{byte_order}f{frame.format.components[0].bits // 8}')
                            planes = []
                            for component in frame.format.components:
                                plane = frame.planes[component.plane]
                                planes.append(np.ndarray(
                                    (frame.height, frame.width), dtype=dtype, buffer=plane,
                                    strides=(plane.line_size, dtype.itemsize),
                                ))
                            img = np.stack(planes * 3 if len(planes) == 1 else planes, axis=-1, dtype=np.float32)
                        elif image_format in ('gbrpf32le', 'gbrapf32le') and frame.width % 32 != 0:
                            # Fix non-deterministic video decode when the video width is not a multiple of 32
                            # For non-yuvj pixel formats: most H.264/H.265 video and static images (e.g. lossy WebP via LoadImage)
                            # Pad both axes to a multiple of 32 and smear the border so the alignment padding never bleeds into the cropped edges
                            if align_graph is None:
                                pad_w = ((frame.width + 31) // 32) * 32
                                pad_h = ((frame.height + 31) // 32) * 32
                                g = av.filter.Graph()
                                g_src = g.add_buffer(width=frame.width, height=frame.height,
                                                     format=frame.format.name, time_base=video_stream.time_base)
                                g_pad = g.add('pad', f'{pad_w}:{pad_h}:0:0')
                                g_fill = g.add('fillborders', f'left=0:right={pad_w - frame.width}:top=0:bottom={pad_h - frame.height}:mode=smear')
                                g_sink = g.add('buffersink')
                                g_src.link_to(g_pad)
                                g_pad.link_to(g_fill)
                                g_fill.link_to(g_sink)
                                g.configure()
                                align_graph = (g, g_src, g_sink)
                            align_graph[1].push(frame)
                            img = np.ascontiguousarray(align_graph[2].pull().to_ndarray(format=image_format)[:frame.height, :frame.width])
                        elif accurate_8bit is not None:
                            img = frame.reformat(format=image_format, interpolation=accurate_8bit).to_ndarray()
                        else:
                            img = frame.to_ndarray(format=image_format)
                        rotation_quadrant, mirrored = orientation
                        if mirrored:
                            img = img[::-1]
                        if rotation_quadrant or mirrored:
                            img = np.rot90(img, k=rotation_quadrant).copy()
                        if self.__crop is not None:
                            if not crop_resolved:
                                crop_rect = normalize_crop_rect(*self.__crop, img.shape[1], img.shape[0])
                                crop_resolved = True
                            if crop_rect is not None:
                                cx, cy, cw, ch = crop_rect
                                img = np.ascontiguousarray(img[cy:cy + ch, cx:cx + cw])
                        yield img
                except av.error.InvalidDataError:
                    logging.info("pyav decode error")

            elif packet.stream.type == "audio":
                if audio_done:
                    continue

                aframes = itertools.chain.from_iterable(
                    map(resampler.resample, packet.decode())
                )
                for frame in aframes:
                    if duration and frame.time > start_time + duration:
                        audio_done = True
                        break

                    if not has_first_audio_frame:
                        offset_seconds = start_time - frame.pts * audio_stream.time_base
                        to_skip = max(0, int(offset_seconds * audio_stream.sample_rate))
                        if to_skip < frame.samples:
                            has_first_audio_frame = True
                            audio_frames.append(frame.to_ndarray()[..., to_skip:])
                    else:
                        audio_frames.append(frame.to_ndarray())

    def _audio_input(self, audio: dict) -> AudioInput | None:
        audio_frames, audio_stream = audio["frames"], audio["stream"]
        if len(audio_frames) == 0:
            return None
        _, duration = self.get_active_trim_window()
        audio_data = np.concatenate(audio_frames, axis=1)
        if duration:
            audio_data = audio_data[..., :int(duration * audio_stream.sample_rate)]

        audio_tensor = torch.from_numpy(audio_data).unsqueeze(0)
        return AudioInput({
            "waveform": audio_tensor,
            "sample_rate": int(audio_stream.sample_rate) if audio_stream.sample_rate else 1,
        })

    def get_components_internal(self, container: InputContainer) -> VideoComponents:
        video_stream = self._get_first_video_stream(container)
        frames = frame_store()
        alphas = frame_store()
        audio = {}

        def stored(img: np.ndarray, store) -> np.ndarray:
            if img.dtype == np.uint8 and isinstance(store, HostFrames):
                return np.divide(img, 255.0, dtype=np.float32)
            return img

        def decoded_frames():
            for img in self._decode_trim_window(container, audio=audio):
                if img.shape[-1] == 4:
                    alphas.append(stored(img[..., -1:], alphas))
                    img = img[..., :-1]
                yield stored(img, frames)

        images = frames_to_tensor(decoded_frames(), frames)
        alphas = alphas.tensor() if alphas.count > 0 else None

        # Get frame rate
        frame_rate = Fraction(video_stream.average_rate) if video_stream.average_rate else Fraction(1)

        metadata = container.metadata
        return VideoComponents(images=images, alpha=alphas, audio=self._audio_input(audio), frame_rate=frame_rate, metadata=metadata)

    def get_components(self) -> VideoComponents:
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)  # Reset the BytesIO object to the beginning
        with av.open(self.__file, mode='r') as container:
            return self.get_components_internal(container)
        raise ValueError(f"No video stream found in file '{self.__file}'")

    def _decodes_as_base(self) -> bool:
        """A subclass overriding get_components gets the base defaults, so its changes reach the new methods too."""
        cls = type(self)
        return (cls.get_components is VideoFromFile.get_components
                and cls.get_components_internal is VideoFromFile.get_components_internal)

    def get_backing_file(self) -> str | None:
        if (isinstance(self.__file, str) and self.__crop is None and self._decodes_as_base()
                and self.get_active_trim_window() == (0.0, 0.0)):
            return self.__file
        return None

    def _decoded_dimensions(self) -> tuple[int, int]:
        if self.__crop is not None:
            return self.get_dimensions()
        return self._get_display_dimensions()

    def _has_alpha(self) -> bool:
        with self._open_private() as container:
            video_format = self._get_first_video_stream(container).codec_context.format
            return video_format is not None and (
                video_format.name == "pal8" or any(c.is_alpha for c in video_format.components)
            )

    def _count_frames(self) -> int:
        """Counted from packet timestamps without decoding: a damaged packet the decoder drops still counts."""
        with self._open_private() as container:
            video_stream = self._get_first_video_stream(container)
            _, duration = self.get_active_trim_window()
            start_pts, end_pts = self._seek_trim_window(container, video_stream)
            count = 0
            for packet in container.demux(video_stream):
                if duration and packet.dts is not None and packet.dts >= end_pts:
                    break
                if packet.pts is not None and packet.pts >= start_pts and not (duration and packet.pts >= end_pts):
                    count += 1
            return count

    def _open_private(self):
        """Open the video for a pass of its own: a BytesIO source is copied (encoded size), so passes can interleave."""
        if isinstance(self.__file, io.BytesIO):
            return av.open(io.BytesIO(self.__file.getvalue()), mode='r')
        return av.open(self.__file, mode='r')

    def decode_chunked(self, chunk_frames: int = 16, dtype: torch.dtype = torch.float32) -> Iterator[VideoChunk]:
        check_chunk_args(chunk_frames, dtype)
        if not self._decodes_as_base():
            yield from super().decode_chunked(chunk_frames, dtype)
            return
        with self._open_private() as container:
            buffer = None
            count = 0
            start_frame = 0

            def take_chunk() -> VideoChunk:
                """The frames gathered so far as a chunk, handed over whole: the generator keeps no reference."""
                nonlocal buffer, count, start_frame
                pixels = frames_as(torch.from_numpy(buffer[:count]), dtype)
                first, start_frame = start_frame, start_frame + count
                buffer, count = None, 0
                if pixels.shape[-1] == 4:
                    return VideoChunk(images=pixels[..., :3].contiguous(), start_frame=first,
                                      alpha=pixels[..., 3:].contiguous())
                return VideoChunk(images=pixels, start_frame=first)

            for img in self._decode_trim_window(container, eight_bit=dtype == torch.uint8):
                if buffer is None:  # numpy fills it without waking torch's thread pool for every frame
                    buffer = np.empty((chunk_frames, *img.shape), dtype=img.dtype)
                buffer[count] = img
                count += 1
                if count == chunk_frames:
                    yield take_chunk()
            if count:
                yield take_chunk()

    def get_audio(self) -> AudioInput | None:
        if not self._decodes_as_base():
            return super().get_audio()
        with self._open_private() as container:
            audio = {}
            for _ in self._decode_trim_window(container, video=False, audio=audio):
                pass
            return self._audio_input(audio)

    def save_to(
        self,
        path: str | io.BytesIO,
        format: VideoContainer = VideoContainer.AUTO,
        codec: VideoCodec = VideoCodec.AUTO,
        metadata: Optional[dict] = None,
        bit_depth: int | None = None,
        crf: float | None = None,
        color_space: str | None = None,
        preset: str | None = None,
        chroma_subsampling: str | None = None,
    ):
        if color_space is not None and color_space not in VIDEO_COLOR_TRANSFERS:
            raise ValueError(f"Unsupported video color space: {color_space}")
        _, output_format, _ = video_output_config(path, format, codec)
        if isinstance(self.__file, io.BytesIO):
            self.__file.seek(0)  # Reset the BytesIO object to the beginning
        with av.open(self.__file, mode='r') as container:
            container_format = container.format.name
            video_stream = container.streams.video[0] if len(container.streams.video) > 0 else None
            video_encoding = video_stream.codec.canonical_name if video_stream is not None else None
            source_bit_depth = video_stream_bit_depth(video_stream)
            source_color_space = video_stream_color_space(video_stream)
            if source_color_space is not None and color_space is not None and source_color_space != color_space:
                raise ValueError(
                    f"Cannot save {source_color_space} video as {color_space} without color conversion; "
                    f"use auto or {source_color_space}"
                )
            reuse_streams = True
            if format != VideoContainer.AUTO and VIDEO_CONTAINER_FORMATS[VideoContainer(format)] not in container_format.split(","):
                reuse_streams = False
            if output_format == VideoContainer.WEBM and not webm_streams_compatible(container.streams):
                reuse_streams = False
            if output_format == VideoContainer.MP4 and video_encoding == "prores":
                reuse_streams = False
            if codec != VideoCodec.AUTO and codec != video_encoding and video_encoding is not None:
                reuse_streams = False
            if bit_depth is not None and video_encoding is not None and bit_depth != source_bit_depth:
                reuse_streams = False
            if crf is not None:
                reuse_streams = False
            if chroma_subsampling is not None:
                reuse_streams = False
            if color_space is not None:
                reuse_streams = False
            if self.__start_time or self.__duration:
                reuse_streams = False
            if self.__crop is not None:
                reuse_streams = False

            if not reuse_streams:
                if bit_depth is None:
                    bit_depth = source_bit_depth
                return self._save_transcoded(container, path, format=format, codec=codec, metadata=metadata, bit_depth=bit_depth, crf=crf, color_space=color_space, preset=preset, chroma_subsampling=chroma_subsampling)

            streams = container.streams

            open_kwargs = get_open_write_kwargs(path, container_format, format)
            with av.open(path, **open_kwargs) as output_container:
                # Add metadata before writing any streams
                write_output_metadata(container, output_container, metadata)

                # Add streams to the new container. Streams with no codec context cannot be used as an output template.
                stream_map = {}
                hevc_filters = {}
                for stream in streams:
                    if isinstance(stream, (av.VideoStream, av.AudioStream, SubtitleStream)):
                        if stream.codec_context is None:
                            logging.warning("Skipping %s stream %d with unsupported codec", stream.type, stream.index)
                            continue
                        out_stream = output_container.add_stream_from_template(template=stream, opaque=True)
                        if stream.codec.canonical_name == "prores":
                            out_stream.codec_context.codec_tag = stream.codec_context.codec_tag
                        hevc_filter = isobmff_hevc_filter(output_container, stream, out_stream)
                        if hevc_filter is not None:
                            hevc_filters[stream] = hevc_filter
                        stream_map[stream] = out_stream

                # Write packets to the new container
                for packet in container.demux():
                    if packet.stream in stream_map and packet.dts is not None:
                        out_stream = stream_map[packet.stream]
                        hevc_filter = hevc_filters.get(packet.stream)
                        for out_packet in filter_hevc_packet(hevc_filter, packet) if hevc_filter else (packet,):
                            out_packet.stream = out_stream
                            output_container.mux(out_packet)

    def _save_transcoded(
        self,
        container: InputContainer,
        path: str | io.BytesIO,
        format: VideoContainer,
        codec: VideoCodec,
        metadata: dict | None,
        bit_depth: int,
        crf: float | None = None,
        color_space: str | None = None,
        preset: str | None = None,
        preserve_source_timestamps: bool = True,
        frame_rate: Fraction | None = None,
        audio_sample_rate: int | None = None,
        audio_layout: str | None = None,
        chroma_subsampling: str | None = None,
    ):
        """Re-encode one frame at a time; peak memory does not scale with video length."""
        open_kwargs, output_format, output_codec = video_output_config(path, format, codec)
        video_stream = self._get_first_video_stream(container)
        video_stream.thread_type = "AUTO"
        if chroma_subsampling is None:
            chroma_subsampling = video_stream_chroma_subsampling(video_stream)
        start_time, duration = self.get_active_trim_window()
        start_pts = int(start_time / video_stream.time_base)
        end_pts = int((start_time + duration) / video_stream.time_base) if duration else None
        stream_end_pts = None
        if video_stream.duration is not None:
            stream_end_pts = (video_stream.start_time or 0) + video_stream.duration
        output_end_pts = end_pts
        if stream_end_pts is not None and (output_end_pts is None or stream_end_pts < output_end_pts):
            output_end_pts = stream_end_pts
        if start_pts != 0:
            container.seek(start_pts, stream=video_stream)

        audio_stream = last_decodable_audio_stream(container)
        source_color_space = video_stream_color_space(video_stream)
        preserve_source_color = source_color_space is not None
        rate = frame_rate or (Fraction(video_stream.average_rate) if video_stream.average_rate else Fraction(1))

        resampler = None
        sample_rate = 0
        audio_time_base = None
        duration_cap = None
        if audio_stream is not None:
            sample_rate = audio_stream.codec_context.sample_rate
            channels = audio_stream.codec_context.channels
            if not sample_rate:
                sample_rate, channels = probe_audio_params(container, audio_stream)
                container.seek(start_pts, stream=video_stream)
                if sample_rate:
                    audio_stream.codec_context.flush_buffers()
                else:
                    logging.warning("Audio stream parameters could not be determined; ignoring audio.")
                    audio_stream = None
        if audio_stream is not None:
            sample_rate = 48000 if output_format == VideoContainer.WEBM else audio_sample_rate or sample_rate
            audio_time_base = Fraction(1, sample_rate)
            layout = audio_layout or {1: "mono", 2: "stereo", 6: "5.1"}.get(channels, "stereo")
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout=layout, rate=sample_rate)
            if duration:
                duration_cap = math.ceil(duration * sample_rate)

        if duration:
            window_seconds = duration
        else:
            try:
                window_seconds = max(self._get_raw_duration() - start_time, 0.0)
            except ValueError:
                window_seconds = 0.0
        progress_total = max(1, int(round(window_seconds * float(rate))))
        pbar = comfy.utils.ProgressBar(progress_total)

        streams = [video_stream] if audio_stream is None else [video_stream, audio_stream]
        pts_step = max(1, int(round((1 / rate) / video_stream.time_base)))
        video_done = False
        audio_done = audio_stream is None
        video_pts_offset = None
        last_video_pts = None
        last_video_end = None
        last_output_slot = None
        last_encoded_frame = None
        # rebased pts -> true display duration: the mp4 muxer pads the last sample with 1/rate otherwise
        video_frame_durations = {}
        source_size = None
        rotation_k = 0
        rotation_filter = None
        crop_rect = None
        crop_filter = None
        audio_started = False
        samples_written = 0
        pending_audio = []
        # The output opens lazily on the first kept frame: it decides the geometry (90/270 rotation swaps dims),
        # and never seeking back keeps webm/mkv leading audio intact.
        output = None
        out_video = None
        out_audio = None

        def audio_frame_from_ndarray(nd_planar):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(nd_planar), format="fltp", layout=layout)
            frame.sample_rate = sample_rate
            return frame

        def encode_video_frame(frame):
            for out_packet in out_video.encode(frame):
                out_packet.duration = video_frame_durations.pop(out_packet.pts, 0)
                output.mux(out_packet)

        def repeat_last_frame_until(slot):
            nonlocal last_output_slot
            while last_output_slot + 1 < slot:
                last_output_slot += 1
                last_encoded_frame.pts = last_output_slot
                last_encoded_frame.time_base = 1 / rate
                encode_video_frame(last_encoded_frame)
                pbar.update(1)

        def drain_audio(final=False):
            # Audio may cover the pts span of the video written so far, capped by the requested duration
            nonlocal samples_written, audio_done
            if last_video_end is None:
                cap = 0
            else:
                cap = math.ceil(last_video_end * video_stream.time_base * sample_rate)
            if duration_cap is not None:
                cap = min(cap, duration_cap)
            while pending_audio and not audio_done:
                frame = pending_audio[0]
                if samples_written + frame.samples <= cap:
                    frame.pts = samples_written
                    frame.time_base = audio_time_base
                    output.mux(out_audio.encode(frame))
                    samples_written += frame.samples
                    pending_audio.pop(0)
                    continue
                if final:
                    keep = frame.to_ndarray()[..., :cap - samples_written]
                    if keep.shape[-1] > 0:
                        tail = audio_frame_from_ndarray(keep)
                        tail.pts = samples_written
                        tail.time_base = audio_time_base
                        output.mux(out_audio.encode(tail))
                        samples_written += keep.shape[-1]
                    pending_audio.clear()
                break
            if duration_cap is not None and samples_written >= duration_cap:
                audio_done = True
            return cap

        try:
            for packet in container.demux(*streams):
                if video_done and audio_done:
                    break

                if packet.stream == video_stream and not video_done:
                    try:
                        frames = packet.decode()
                    except av.error.InvalidDataError:
                        logging.info("pyav decode error")
                        continue
                    for frame in frames:
                        if frame.pts is not None and frame.pts < start_pts:
                            continue
                        if end_pts is not None and frame.pts is not None and frame.pts >= end_pts:
                            video_done = True
                            if last_video_pts is not None:
                                # the source continues past the window: hold the last kept frame to the window end
                                end_offset = video_pts_offset if video_pts_offset is not None else start_pts
                                last_video_end = max(last_video_end, end_pts - end_offset)
                            break
                        # the source's true display duration of this frame; average_rate is not a
                        # frame duration (sparse/VFR sources), so it is only the fallback
                        frame_duration = frame.duration if frame.duration else pts_step
                        if end_pts is not None and frame.pts is not None:
                            frame_duration = min(frame_duration, end_pts - frame.pts)
                        if output is None:
                            has_alpha = any(component.is_alpha for component in frame.format.components)
                            pix_fmt = video_pixel_format(output_codec, bit_depth, chroma_subsampling, has_alpha)
                            rotation_k = _rotation_quadrant(frame)
                            if rotation_k % 2:
                                out_width, out_height = frame.height, frame.width
                            else:
                                out_width, out_height = frame.width, frame.height
                            if self.__crop is not None:
                                crop_rect = normalize_crop_rect(*self.__crop, out_width, out_height)
                                if crop_rect is not None:
                                    out_width, out_height = crop_rect[2], crop_rect[3]
                            width_alignment = 2 if output_codec != VideoCodec.PRORES and pix_fmt.startswith(("yuv420p", "yuv422p")) else 1
                            height_alignment = 2 if output_codec != VideoCodec.PRORES and pix_fmt.startswith("yuv420p") else 1
                            if (out_width % width_alignment or out_height % height_alignment) and crop_rect is None:
                                aligned_width = out_width - out_width % width_alignment
                                aligned_height = out_height - out_height % height_alignment
                                if aligned_width > 0 and aligned_height > 0:
                                    crop_rect = (0, 0, aligned_width, aligned_height)
                                    out_width, out_height = aligned_width, aligned_height
                            if out_width % width_alignment or out_height % height_alignment:
                                raise ValueError(f"{output_codec.value.upper()} {pix_fmt} output requires dimensions divisible by {width_alignment}x{height_alignment}, got {out_width}x{out_height}")
                            source_size = (frame.width, frame.height)
                            output = av.open(path, **open_kwargs)
                            # Add metadata before writing any streams
                            write_output_metadata(container, output, metadata)
                            out_video = output.add_stream(VIDEO_ENCODERS[output_codec], rate=rate)
                            out_video.width = out_width
                            out_video.height = out_height
                            out_video.pix_fmt = pix_fmt
                            out_video.options = video_encoder_options(output_codec, crf, preset, pix_fmt)
                            if preserve_source_color:
                                copy_color_properties(video_stream, out_video.codec_context)
                            elif color_space is not None:
                                set_video_color_properties(out_video.codec_context, color_space)
                            # Preserve source timing; B-frame reordering shortens irregular-VFR spans.
                            if preserve_source_timestamps:
                                out_video.codec_context.max_b_frames = 0
                                out_video.codec_context.time_base = video_stream.time_base
                            if audio_stream is not None:
                                audio_codec = "libopus" if output_format == VideoContainer.WEBM else "aac"
                                out_audio = output.add_stream(audio_codec, rate=sample_rate, layout=layout)
                        if (frame.width, frame.height) != source_size:
                            # encoding would silently rescale the new geometry into the old one
                            raise ValueError(
                                f"Video resolution changes mid-stream "
                                f"({source_size[0]}x{source_size[1]} -> {frame.width}x{frame.height}); cannot transcode"
                            )
                        if rotation_k:
                            if rotation_filter is None:
                                g = av.filter.Graph()
                                g_src = g.add_buffer(width=frame.width, height=frame.height,
                                                     format=frame.format.name, time_base=video_stream.time_base)
                                tail = g_src
                                for filter_name, filter_args in {1: [("transpose", "cclock")],
                                                                 2: [("hflip", None), ("vflip", None)],
                                                                 3: [("transpose", "clock")]}[rotation_k]:
                                    step = g.add(filter_name, filter_args)
                                    tail.link_to(step)
                                    tail = step
                                g_sink = g.add("buffersink")
                                tail.link_to(g_sink)
                                g.configure()
                                rotation_filter = (g_src, g_sink)
                            rotation_filter[0].push(frame)
                            frame = rotation_filter[1].pull()
                        if crop_rect is not None:
                            if crop_filter is None:
                                g = av.filter.Graph()
                                g_src = g.add_buffer(width=frame.width, height=frame.height,
                                                     format=frame.format.name, time_base=video_stream.time_base)
                                g_crop = g.add("crop", f"{crop_rect[2]}:{crop_rect[3]}:{crop_rect[0]}:{crop_rect[1]}")
                                g_sink = g.add("buffersink")
                                g_src.link_to(g_crop)
                                g_crop.link_to(g_sink)
                                g.configure()
                                crop_filter = (g_src, g_sink)
                            crop_filter[0].push(frame)
                            frame = crop_filter[1].pull()
                        if frame.color_range == ColorRange.JPEG and not preserve_source_color:
                            # compress full-range sources (yuvj/MJPEG) to limited range
                            frame = frame.reformat(format=pix_fmt, src_color_range="JPEG", dst_color_range="MPEG")
                        else:
                            frame = frame.reformat(format=pix_fmt)
                        if preserve_source_color:
                            copy_color_properties(video_stream, frame)
                        elif color_space is not None:
                            set_video_color_properties(frame, color_space)
                        frame_output_end = None
                        if frame.pts is not None:
                            if video_pts_offset is None:
                                video_pts_offset = frame.pts
                            frame.pts -= video_pts_offset
                            if output_end_pts is not None:
                                frame_output_end = output_end_pts - video_pts_offset
                                if frame.pts + frame_duration > frame_output_end:
                                    clamped_pts = frame_output_end - frame_duration
                                    if clamped_pts >= 0 and (last_video_pts is None or clamped_pts > last_video_pts):
                                        frame.pts = min(frame.pts, clamped_pts)
                                    elif frame.pts < frame_output_end:
                                        frame_duration = frame_output_end - frame.pts
                                    else:
                                        continue
                        if frame.pts is None or (last_video_pts is not None and frame.pts <= last_video_pts):
                            # broken sources emit missing/backward timestamps mid-stream, which the
                            # muxer rejects; nudge them forward by one nominal frame interval
                            frame.pts = 0 if last_video_pts is None else last_video_pts + pts_step
                            if frame_output_end is not None and frame.pts + frame_duration > frame_output_end:
                                if frame.pts >= frame_output_end:
                                    continue
                                frame_duration = frame_output_end - frame.pts
                        if not preserve_source_timestamps:
                            slots_per_pts = video_stream.time_base * rate
                            output_slot = conformed_output_slot(
                                frame.pts * slots_per_pts, (frame.pts + frame_duration) * slots_per_pts, last_output_slot
                            )
                            if output_slot is None:
                                last_video_end = frame.pts + frame_duration
                                continue
                            if last_output_slot is not None:
                                repeat_last_frame_until(output_slot)
                            last_output_slot = output_slot
                        last_video_pts = frame.pts
                        last_video_end = frame.pts + frame_duration
                        video_frame_durations[frame.pts] = frame_duration
                        # the decoded pict_type would force x264's frame types (intra-only
                        # sources like MJPEG/ProRes would come out all-keyframe)
                        frame.pict_type = 0
                        encode_video_frame(frame)
                        last_encoded_frame = frame
                        drain_audio()
                        pbar.update(1)

                elif packet.stream == audio_stream and not audio_done:
                    for resampled in itertools.chain.from_iterable(map(resampler.resample, packet.decode())):
                        frame_start = None
                        if resampled.pts is not None:
                            # passthrough frames keep the source stream's time base
                            tb = resampled.time_base if resampled.time_base else audio_time_base
                            frame_start = float(resampled.pts * tb)
                            if duration and not audio_started and frame_start >= start_time + duration:
                                audio_done = True
                                break
                        if not audio_started:
                            if frame_start is None:
                                frame_start = 0.0
                            to_skip = max(0, int((start_time - frame_start) * sample_rate))
                            if to_skip >= resampled.samples:
                                continue
                            audio_started = True
                            if duration and frame_start > start_time:
                                duration_cap = min(duration_cap, math.ceil((start_time + duration - frame_start) * sample_rate))
                            if to_skip:
                                pending_audio.append(audio_frame_from_ndarray(resampled.to_ndarray()[..., to_skip:]))
                                continue
                        pending_audio.append(resampled)
                        if video_done:
                            # the video window is complete so the cap is final, but containers
                            # that interleave audio behind video (fragmented mp4) still owe most
                            # of it: stop only once the demuxed audio covers the cap
                            cap = drain_audio()
                            if pending_audio or samples_written >= cap:
                                drain_audio(final=True)
                                audio_done = True
                                break

            if output is None:
                raise ValueError(f"No decodable video frames found in file '{self.__file}'")
            if out_audio is not None and not audio_done:
                drain_audio(final=True)
            if not preserve_source_timestamps:
                repeat_last_frame_until(math.floor(last_video_end * video_stream.time_base * rate + Fraction(1, 2)))
            window_fill = last_video_end - last_video_pts if video_done and last_video_pts is not None else 0
            for out_packet in out_video.encode(None):
                duration = video_frame_durations.pop(out_packet.pts, 0)
                if out_packet.pts == last_video_pts:
                    duration = max(duration, window_fill)
                out_packet.duration = duration
                output.mux(out_packet)
            if out_audio is not None:
                output.mux(out_audio.encode(None))
        except BaseException:
            if output is not None:
                output.close()
                if isinstance(path, (str, os.PathLike)) and os.path.exists(path):
                    os.remove(path)
            raise
        else:
            if output is not None:
                output.close()

    def _get_first_video_stream(self, container: InputContainer):
        if len(container.streams.video):
            return container.streams.video[0]
        raise ValueError(f"No video stream found in file '{self.__file}'")

    def as_trimmed(
        self, start_time: float = 0, duration: float = 0, strict_duration: bool = True
    ) -> VideoInput | None:
        trimmed = VideoFromFile(
            self.get_stream_source(),
            start_time=start_time + self.__start_time,
            duration=duration,
            crop=self.__crop,
        )
        if strict_duration and duration and trimmed.get_duration() < duration:
            return None
        return trimmed

    def as_cropped(
        self, x: int = 0, y: int = 0, width: int = 0, height: int = 0
    ) -> VideoInput:
        if int(width) <= 0 or int(height) <= 0:
            return self

        display_width, display_height = self._get_display_dimensions()
        outer = (
            normalize_crop_rect(*self.__crop, display_width, display_height)
            if self.__crop is not None
            else None
        )
        if outer is None:
            rect = normalize_crop_rect(x, y, width, height, display_width, display_height)
        else:
            inner = normalize_crop_rect(x, y, width, height, outer[2], outer[3])
            rect = (
                (outer[0] + inner[0], outer[1] + inner[1], inner[2], inner[3])
                if inner is not None
                else None
            )
        if rect is None:
            return self
        return VideoFromFile(
            self.get_stream_source(),
            start_time=self.__start_time,
            duration=self.__duration,
            crop=rect,
        )


class VideoFromComponents(VideoInput):
    """
    Class representing video input from tensors.
    """

    def __init__(self, components: VideoComponents, bit_depth: int = 8, color_space: str = "sRGB", chroma_subsampling: str | None = None):
        if color_space not in VIDEO_COLOR_TRANSFERS:
            raise ValueError(f"Unsupported video color space: {color_space}")
        self.__components = components
        # Tensor components have no inherent bit depth; this is the depth used when encoding.
        self.__bit_depth = bit_depth
        self.__color_space = color_space
        self.__chroma_subsampling = chroma_subsampling

    def get_components(self) -> VideoComponents:
        return VideoComponents(
            images=self.__components.images,
            audio=self.__components.audio,
            frame_rate=self.__components.frame_rate,
            metadata=self.__components.metadata,
            alpha=self.__components.alpha,
        )

    def get_bit_depth(self) -> int:
        return self.__bit_depth

    def get_color_space(self) -> str:
        return self.__color_space

    def get_chroma_subsampling(self) -> str | None:
        return self.__chroma_subsampling

    def save_to(
        self,
        path: str,
        format: VideoContainer = VideoContainer.AUTO,
        codec: VideoCodec = VideoCodec.AUTO,
        metadata: Optional[dict] = None,
        bit_depth: int | None = None,
        crf: float | None = None,
        color_space: str | None = None,
        preset: str | None = None,
        chroma_subsampling: str | None = None,
    ):
        """Save the video to a file path or BytesIO buffer."""
        if color_space is None:
            color_space = self.__color_space
        if color_space is not None and color_space not in VIDEO_COLOR_TRANSFERS:
            raise ValueError(f"Unsupported video color space: {color_space}")
        # None means "use the depth this video was created with" (CreateVideo's choice).
        if bit_depth is None:
            bit_depth = self.__bit_depth
        if chroma_subsampling is None:
            chroma_subsampling = self.__chroma_subsampling
        open_kwargs, output_format, output_codec = video_output_config(path, format, codec)
        has_alpha = self.__components.alpha is not None or self.__components.images.shape[-1] == 4
        pix_fmt = video_pixel_format(output_codec, bit_depth, chroma_subsampling, has_alpha)
        save_alpha = pix_fmt.startswith("yuva")
        high_bit_depth = av.VideoFormat(pix_fmt).components[0].bits > 8
        with av.open(path, **open_kwargs) as output:
            # Add metadata before writing any streams
            if metadata is not None:
                for key, value in metadata.items():
                    output.metadata[key] = json.dumps(value)

            frame_rate = Fraction(round(self.__components.frame_rate * 1000), 1000)
            # Create a video stream
            video_stream = output.add_stream(VIDEO_ENCODERS[output_codec], rate=frame_rate)
            video_stream.width = self.__components.images.shape[2]
            video_stream.height = self.__components.images.shape[1]
            video_stream.pix_fmt = pix_fmt
            video_stream.options = video_encoder_options(output_codec, crf, preset, pix_fmt)
            if color_space is not None:
                set_video_color_properties(video_stream.codec_context, color_space)

            # Create an audio stream
            audio_sample_rate = 1
            audio_resampler = None
            audio_stream: Optional[av.AudioStream] = None
            if self.__components.audio:
                source_audio_sample_rate = int(self.__components.audio['sample_rate'])
                audio_sample_rate = 48000 if output_format == VideoContainer.WEBM else source_audio_sample_rate
                waveform = self.__components.audio['waveform']
                waveform = waveform[0, :, :math.ceil((source_audio_sample_rate / frame_rate) * self.__components.images.shape[0])]
                layout = {1: 'mono', 2: 'stereo', 6: '5.1'}.get(waveform.shape[0], 'stereo')
                audio_codec = "libopus" if output_format == VideoContainer.WEBM else "aac"
                audio_stream = output.add_stream(audio_codec, rate=audio_sample_rate, layout=layout)
                if audio_sample_rate != source_audio_sample_rate:
                    audio_resampler = av.audio.resampler.AudioResampler(format="fltp", layout=layout, rate=audio_sample_rate)

            # Encode video
            for i, frame in enumerate(self.__components.images):
                if save_alpha and self.__components.alpha is not None:
                    frame = torch.cat((frame[..., :3], self.__components.alpha[i].reshape(*frame.shape[:2], 1).to(frame)), dim=-1)
                elif not save_alpha:
                    frame = frame[..., :3]
                if high_bit_depth:
                    # Keep 16-bit precision until conversion to the encoder's pixel format.
                    img = (frame.float() * 65535).clamp(0, 65535).cpu().numpy().astype(np.uint16)
                    frame = av.VideoFrame.from_ndarray(img, format="rgba64le" if save_alpha else "rgb48le")
                else:
                    img = (frame * 255).clamp(0, 255).byte().cpu().numpy()
                    frame = av.VideoFrame.from_ndarray(img, format='rgba' if save_alpha else 'rgb24')
                dst_colorspace = None
                if color_space == "sRGB":
                    dst_colorspace = BT709_NCL
                elif color_space in HDR_COLOR_TRANSFERS:
                    dst_colorspace = BT2020_NCL
                frame = frame.reformat(format=pix_fmt, dst_colorspace=dst_colorspace)
                if color_space is not None:
                    set_video_color_properties(frame, color_space)
                packet = video_stream.encode(frame)
                output.mux(packet)

            # Flush video
            packet = video_stream.encode(None)
            output.mux(packet)

            if audio_stream and self.__components.audio:
                frame = av.AudioFrame.from_ndarray(waveform.float().cpu().contiguous().numpy(), format='fltp', layout=layout)
                frame.sample_rate = source_audio_sample_rate
                frame.pts = 0
                frames = [frame] if audio_resampler is None else audio_resampler.resample(frame)
                for frame in frames:
                    output.mux(audio_stream.encode(frame))
                if audio_resampler is not None:
                    for frame in audio_resampler.resample(None):
                        output.mux(audio_stream.encode(frame))

                # Flush encoder
                output.mux(audio_stream.encode(None))

    def as_trimmed(
        self,
        start_time: float | None = None,
        duration: float | None = None,
        strict_duration: bool = True,
    ) -> VideoInput | None:
        if self.get_duration() < start_time + duration:
            return None
        #TODO Consider tracking duration and trimming at time of save?
        return VideoFromFile(self.get_stream_source(), start_time=start_time, duration=duration)


class VideoFromList(VideoInput):
    def __init__(
        self,
        videos: list[VideoInput],
        complete_audio: AudioInput | None = None,
        codec: VideoCodec = VideoCodec.AUTO,
    ):
        self.videos = []
        inherited_audio = None
        for video in videos:
            if isinstance(video, VideoFromList):
                if video.complete_audio is not None:
                    inherited_audio = video.complete_audio
                self.videos.extend(video.videos)
            elif not isinstance(video, VideoFromFile):
                buffer = io.BytesIO()
                video.save_to(buffer, format=VideoContainer.MKV, codec=codec)
                self.videos.append(VideoFromFile(buffer))
            else:
                self.videos.append(video)
        if not self.videos:
            raise ValueError("Concatenate Video requires at least one input")
        self.complete_audio = complete_audio if complete_audio is not None else inherited_audio
        self.__buffer = None

    def get_components(self) -> VideoComponents:
        components = [video.get_components() for video in self.videos]
        frame_rate = components[0].frame_rate

        def conformed_frames(frames, source_rate):
            if source_rate == frame_rate:
                return frames
            return frames[conformed_frame_indices(len(frames), source_rate, frame_rate)]

        try:
            images = torch.cat([conformed_frames(component.images, component.frame_rate) for component in components])
        except RuntimeError as error:
            raise ValueError("Accumulated videos have incompatible frame dimensions") from error

        audio = self._join_audio([component.audio for component in components], len(images), frame_rate)

        alphas = [component.alpha for component in components]
        alpha = (
            torch.cat([conformed_frames(component.alpha, component.frame_rate) for component in components])
            if all(value is not None for value in alphas)
            else None
        )
        return VideoComponents(
            images=images,
            audio=audio,
            frame_rate=frame_rate,
            metadata=components[0].metadata,
            alpha=alpha,
        )

    def _join_audio(self, audios: list[AudioInput | None], frame_count: int, frame_rate: Fraction) -> AudioInput | None:
        if self.complete_audio is not None:
            sample_rate = int(self.complete_audio["sample_rate"])
            return AudioInput({
                "waveform": self.complete_audio["waveform"][..., :round(frame_count / frame_rate * sample_rate)],
                "sample_rate": sample_rate,
            })
        if all(audio is None for audio in audios):
            return None
        if any(audio is None for audio in audios):
            raise ValueError("Cannot materialize accumulated videos with missing audio segments")
        sample_rate = int(audios[0]["sample_rate"])
        channels = audios[0]["waveform"].shape[1]
        return AudioInput({
            "waveform": torch.cat(
                [conformed_waveform(audio, sample_rate, channels) for audio in audios], dim=-1
            )[..., :round(frame_count / frame_rate * sample_rate)],
            "sample_rate": sample_rate,
        })

    def decode_chunked(self, chunk_frames: int = 16, dtype: torch.dtype = torch.float32) -> Iterator[VideoChunk]:
        """Each part's chunks in turn, so a chunk never spans two parts and may be shorter than chunk_frames. As in
        get_components, a part at another frame rate has frames repeated or dropped to the first part's rate, the
        parts must agree on decoded size, and alpha is kept only if every part has it."""
        check_chunk_args(chunk_frames, dtype)
        if not self._decodes_as_base():
            yield from super().decode_chunked(chunk_frames, dtype)
            return
        frame_rate = self.get_frame_rate()
        sizes = [video._decoded_dimensions() for video in self.videos]
        if any(size != sizes[0] for size in sizes[1:]):
            raise ValueError("Accumulated videos have incompatible frame dimensions")
        keep_alpha = all(video._has_alpha() for video in self.videos)
        offset = 0
        for video in self.videos:
            chunks = ((chunk.images, chunk.alpha if keep_alpha else None)
                      for chunk in video.decode_chunked(chunk_frames, dtype))
            source_rate = video.get_frame_rate()
            if source_rate != frame_rate:
                chunks = conformed_frame_chunks(chunks, source_rate, frame_rate, chunk_frames)
            for images, alpha in chunks:
                yield VideoChunk(images=images, start_frame=offset, alpha=alpha)
                offset += images.shape[0]

    def _decodes_as_base(self) -> bool:
        return (type(self).get_components is VideoFromList.get_components
                and all(video._decodes_as_base() for video in self.videos))

    def get_audio(self) -> AudioInput | None:
        """The audio get_components() would give, cut where the parts' frames end. The frames are counted from
        packet timestamps, so a damaged packet the decoder drops still counts."""
        if not self._decodes_as_base():
            return super().get_audio()
        frame_rate = self.get_frame_rate()
        audios = [] if self.complete_audio is not None else [video.get_audio() for video in self.videos]
        frame_count = sum(
            conformed_frame_count(video._count_frames(), video.get_frame_rate(), frame_rate) for video in self.videos
        )
        return self._join_audio(audios, frame_count, frame_rate)

    def get_dimensions(self):
        dimensions = [video.get_dimensions() for video in self.videos]
        mismatches = [
            f"chunk {index} is {width}x{height}"
            for index, (width, height) in enumerate(dimensions[1:], 1)
            if (width, height) != dimensions[0]
        ]
        if mismatches:
            width, height = dimensions[0]
            raise ValueError(
                f"Accumulated videos have incompatible frame dimensions: chunk 0 is {width}x{height}; "
                + "; ".join(mismatches)
            )
        return dimensions[0]

    def get_bit_depth(self):
        return self.videos[0].get_bit_depth()

    def get_color_space(self):
        return self.videos[0].get_color_space()

    def get_chroma_subsampling(self):
        return self.videos[0].get_chroma_subsampling()

    def get_duration(self):
        return sum(video.get_duration() for video in self.videos)

    def get_frame_count(self):
        frame_rate = self.get_frame_rate()
        return sum(
            conformed_frame_count(video.get_frame_count(), video.get_frame_rate(), frame_rate)
            for video in self.videos
        )

    def get_frame_rate(self):
        return self.videos[0].get_frame_rate()

    def save_to(self, path, format=VideoContainer.AUTO, codec=VideoCodec.AUTO, metadata=None,
                bit_depth=None, crf=None, color_space=None, preset=None, chroma_subsampling=None):
        open_kwargs, output_format, output_codec = video_output_config(path, format, codec)
        requested_codec = VideoCodec(codec)
        output = None
        output_video = None
        output_audio = None
        audio_resampler = None
        audio_pts = 0
        signature = None
        video_offset = Fraction()

        def mux_audio_frames(frames, end_pts):
            nonlocal audio_pts
            for frame in frames:
                remaining = end_pts - audio_pts
                if remaining <= 0:
                    return
                if frame.samples > remaining:
                    frame = av.AudioFrame.from_ndarray(
                        frame.to_ndarray()[..., :remaining], format="fltp", layout=audio_layout
                    )
                    frame.sample_rate = output_audio.rate
                frame.pts = audio_pts
                frame.time_base = Fraction(1, frame.sample_rate)
                audio_pts += frame.samples
                output.mux(output_audio.encode(frame))

        def write_audio_frames(frames, end_pts):
            for frame in frames:
                mux_audio_frames(audio_resampler.resample(frame), end_pts)

        def video_packets(container, stream):
            pending = []
            for packet in container.demux(stream):
                if packet.dts is None:
                    if packet.pts is not None:
                        pending.append(packet)
                    continue
                if pending:
                    dts = packet.dts
                    for leading in reversed(pending):
                        dts -= leading.duration or packet.duration or 1
                        leading.dts = dts
                    yield from pending
                    pending.clear()
                yield packet
            if pending:
                if all(first.pts <= second.pts for first, second in zip(pending, pending[1:])):
                    for packet in pending:
                        packet.dts = packet.pts
                else:
                    dts = 0
                    for packet in reversed(pending):
                        dts -= packet.duration or 1
                        packet.dts = dts
                yield from pending

        def encoded_signature(container):
            video_stream = container.streams.video[0]
            audio_stream = None if self.complete_audio is not None else last_decodable_audio_stream(container)
            return (
                video_stream.codec.canonical_name,
                video_stream.codec_context.extradata,
                video_stream.width,
                video_stream.height,
                video_stream_bit_depth(video_stream),
                video_stream_color_space(video_stream),
                audio_stream.sample_rate if audio_stream else None,
                audio_stream.layout.name if audio_stream else None,
                video_stream_chroma_subsampling(video_stream),
            )

        source_signatures = []
        shared_encode = crf is not None or color_space is not None or chroma_subsampling is not None
        for video in self.videos:
            with av.open(video.get_stream_source()) as container:
                current_signature = encoded_signature(container)
                source_signatures.append(current_signature)
                video_stream = container.streams.video[0]
                shared_encode |= (
                    (requested_codec != VideoCodec.AUTO and current_signature[0] != requested_codec.value)
                    or (bit_depth is not None and current_signature[4] != bit_depth)
                    or (output_format == VideoContainer.WEBM and video_stream.codec.canonical_name not in WEBM_STREAM_CODECS["video"])
                    or (output_format == VideoContainer.MP4 and video_stream.codec.canonical_name == "prores")
                    or video.get_active_trim_window() != (0.0, 0.0)
                    or video.get_dimensions() != (video_stream.width, video_stream.height)
                )
        shared_encode |= any(
            current_signature != source_signatures[0]
            for current_signature in source_signatures[1:]
        )
        target_codec = requested_codec if requested_codec != VideoCodec.AUTO else output_codec
        target_bit_depth = bit_depth if bit_depth is not None else source_signatures[0][4]
        target_color_space = color_space if color_space is not None else source_signatures[0][5]
        target_frame_rate = Fraction(self.videos[0].get_frame_rate())
        target_audio_rate = source_signatures[0][6]
        target_audio_layout = source_signatures[0][7]
        target_chroma_subsampling = chroma_subsampling if chroma_subsampling is not None else source_signatures[0][8]

        try:
            for index, video in enumerate(self.videos):
                container = av.open(video.get_stream_source())
                current_signature = encoded_signature(container)
                if shared_encode:
                    scratch = io.BytesIO()
                    try:
                        video._save_transcoded(
                            container,
                            scratch,
                            format=output_format,
                            codec=target_codec,
                            metadata=None,
                            bit_depth=target_bit_depth,
                            crf=crf,
                            color_space=target_color_space,
                            preset=preset,
                            chroma_subsampling=target_chroma_subsampling,
                            preserve_source_timestamps=False,
                            frame_rate=target_frame_rate,
                            audio_sample_rate=target_audio_rate,
                            audio_layout=target_audio_layout,
                        )
                    finally:
                        container.close()
                    scratch.seek(0)
                    container = av.open(scratch)
                    current_signature = encoded_signature(container)
                    if signature is not None and current_signature != signature:
                        container.close()
                        fields = ("codec", "extradata", "width", "height", "bit depth", "color space", "audio rate", "audio layout", "chroma subsampling")
                        differences = "; ".join(
                            f"{field}: expected {expected!r}, got {actual!r}"
                            for field, expected, actual in zip(fields, signature, current_signature)
                            if expected != actual
                        )
                        raise ValueError(f"Video chunk {index} could not be encoded compatibly: {differences}")
                with container:
                    video_stream = container.streams.video[0]
                    audio_stream = None if self.complete_audio is not None else last_decodable_audio_stream(container)
                    if index == 0:
                        signature = current_signature
                        output = av.open(path, **open_kwargs)
                        write_output_metadata(container, output, metadata)
                        output_video = output.add_stream_from_template(video_stream, opaque=True)
                        if video_stream.codec.canonical_name == "prores":
                            output_video.codec_context.codec_tag = video_stream.codec_context.codec_tag
                        if self.complete_audio is not None:
                            source_rate = int(self.complete_audio["sample_rate"])
                            channels = self.complete_audio["waveform"].shape[1]
                            layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(channels, "stereo")
                        elif audio_stream is not None:
                            source_rate = audio_stream.sample_rate
                            layout = audio_stream.layout.name
                        else:
                            source_rate = layout = None
                        if layout is not None:
                            target_rate = 48000 if output_format == VideoContainer.WEBM else source_rate
                            audio_layout = layout
                            output_audio = output.add_stream(
                                "libopus" if output_format == VideoContainer.WEBM else "aac",
                                rate=target_rate,
                                layout=layout,
                            )
                            audio_resampler = av.AudioResampler(format="fltp", layout=layout, rate=target_rate)
                    hevc_filter = isobmff_hevc_filter(output, video_stream, output_video)
                    video_end = video_offset
                    origin = None
                    for packet in video_packets(container, video_stream):
                        time_base = packet.time_base
                        if origin is None:
                            origin = Fraction(packet.pts if packet.pts is not None else packet.dts) * time_base
                        if packet.pts is not None:
                            packet.pts = int((Fraction(packet.pts) * time_base - origin + video_offset) / time_base)
                            video_end = max(video_end, Fraction(packet.pts + (packet.duration or 0)) * time_base)
                        packet.dts = int((Fraction(packet.dts) * time_base - origin + video_offset) / time_base)
                        packet.stream = output_video
                        for packet in filter_hevc_packet(hevc_filter, packet) if hevc_filter else (packet,):
                            packet.stream = output_video
                            output.mux(packet)
                    video_offset = video_end
                    if audio_stream is not None:
                        container.seek(0)
                        write_audio_frames(
                            itertools.chain.from_iterable(packet.decode() for packet in container.demux(audio_stream)),
                            round(float(video_offset) * output_audio.rate),
                        )

            if output_audio is not None:
                if self.complete_audio is not None:
                    source_rate = int(self.complete_audio["sample_rate"])
                    waveform = self.complete_audio["waveform"][0, :, : round(source_rate * float(video_offset))]
                    frame = av.AudioFrame.from_ndarray(
                        waveform.float().cpu().contiguous().numpy(), format="fltp", layout=audio_layout
                    )
                    frame.sample_rate = source_rate
                    write_audio_frames((frame,), round(float(video_offset) * output_audio.rate))
                mux_audio_frames(audio_resampler.resample(None), round(float(video_offset) * output_audio.rate))
                output.mux(output_audio.encode(None))
        except BaseException:
            if output is not None:
                output.close()
            if isinstance(path, (str, os.PathLike)) and os.path.exists(path):
                os.remove(path)
            raise
        else:
            if output is not None:
                output.close()

    def get_stream_source(self):
        if self.__buffer is None:
            with av.open(self.videos[0].get_stream_source()) as container:
                output_format = VideoContainer.MOV if container.streams.video[0].codec.canonical_name == "prores" else VideoContainer.MP4
            self.__buffer = io.BytesIO()
            self.save_to(self.__buffer, format=output_format)
        self.__buffer.seek(0)
        return self.__buffer

    def as_trimmed(self, start_time=None, duration=None, strict_duration=False):
        total_duration = self.get_duration()
        start_time = float(start_time or 0)
        if start_time < 0:
            start_time = max(total_duration + start_time, 0)
        available = total_duration - start_time
        if available < 0 or duration is not None and duration < 0:
            return None
        if strict_duration and duration and duration > available:
            return None
        duration = min(float(duration), available) if duration else available

        selected = []
        offset = start_time
        remaining = duration
        for video in self.videos:
            video_duration = video.get_duration()
            if offset >= video_duration:
                offset -= video_duration
                continue
            selected.append(video.as_trimmed(offset, min(video_duration - offset, remaining), False))
            remaining -= video_duration - offset
            if remaining <= 0:
                break
            offset = 0
        if not selected:
            return None

        audio = self.complete_audio
        if audio is not None:
            sample_rate = int(audio["sample_rate"])
            start_sample = round(start_time * sample_rate)
            end_sample = start_sample + round(duration * sample_rate)
            audio = AudioInput({
                "waveform": audio["waveform"][..., start_sample:end_sample],
                "sample_rate": sample_rate,
            })
        return VideoFromList(selected, audio)

    def as_cropped(self, x=0, y=0, width=0, height=0):
        return VideoFromList(
            [video.as_cropped(x, y, width, height) for video in self.videos],
            self.complete_audio,
        )
