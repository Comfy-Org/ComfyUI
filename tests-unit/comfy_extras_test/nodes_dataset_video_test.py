"""Tests for the video frame sampling helpers in comfy_extras/nodes_dataset.py."""

import av
import numpy as np
import pytest
import torch

from comfy_api.latest._input_impl.video_types import VideoFromFile
from comfy_extras.nodes_dataset import _decode_selected_frames

FPS = 24
FRAMES = 24
WIDTH = 64
HEIGHT = 48


def _mean(images: torch.Tensor, index: int) -> float:
    """Mean pixel value of one returned frame, in 0..255 terms."""
    return float(images[index].mean().item()) * 255.0


@pytest.fixture(scope="module")
def video_path(tmp_path_factory):
    """A flat-gray test clip where every frame's brightness encodes its index (idx * 10)."""
    path = tmp_path_factory.mktemp("video") / "counting.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width = WIDTH
        stream.height = HEIGHT
        stream.pix_fmt = "yuv420p"
        for idx in range(FRAMES):
            frame = av.VideoFrame(WIDTH, HEIGHT, "gray")
            frame.planes[0].update(np.full((HEIGHT, WIDTH), idx * 10, dtype=np.uint8))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


@pytest.fixture(scope="module")
def raw_frames(video_path):
    """Independent reference: plain PyAV decode of every frame in the clip."""
    frames = []
    with av.open(video_path, mode="r") as container:
        for frame in container.decode(container.streams.video[0]):
            img = frame.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(img.copy()).float() / 255.0)
    return frames


def _decode(path, indices, trim=None):
    """Decode selected indices via _decode_selected_frames, optionally inside a trim window."""
    video = VideoFromFile(path)
    if trim is not None:
        start, duration = trim
        video = video.as_trimmed(start, duration, strict_duration=False)
    return _decode_selected_frames(video, indices)


class TestDecodeSelectedFrames:
    def test_untrimmed_samples_requested_indices(self, video_path, raw_frames):
        """Without a window, index i is raw frame i."""
        images = _decode(video_path, [0, 5, 11]).get_components().images
        assert images.shape == (3, HEIGHT, WIDTH, 3)
        for i, raw_idx in enumerate((0, 5, 11)):
            torch.testing.assert_close(images[i], raw_frames[raw_idx], rtol=0, atol=1e-7)

    def test_trim_window_selects_from_window(self, video_path, raw_frames):
        """Window 6..17 (12 frames): window index i is raw frame 6 + i."""
        images = _decode(video_path, [0, 5], trim=(6 / FPS, 12 / FPS)).get_components().images
        for i, raw_idx in enumerate((6, 11)):
            torch.testing.assert_close(images[i], raw_frames[raw_idx], rtol=0, atol=1e-7)

    def test_missing_index_clamps_to_last_window_frame(self, video_path, raw_frames):
        """An index beyond the 12-frame window falls back to the window's last frame."""
        images = _decode(video_path, [0, 100], trim=(6 / FPS, 12 / FPS)).get_components().images
        torch.testing.assert_close(images[0], raw_frames[6], rtol=0, atol=1e-7)
        torch.testing.assert_close(images[1], raw_frames[17], rtol=0, atol=1e-7)

    def test_no_frames_decoded_raises(self, video_path):
        """A window that lies entirely beyond the clip decodes nothing."""
        with pytest.raises(ValueError):
            _decode(video_path, [0], trim=(100.0, 1.0))

    def test_trim_frame_count_matches_window(self, video_path, raw_frames):
        """The window-relative frame count and the window decode must agree."""
        video = VideoFromFile(video_path).as_trimmed(6 / FPS, 12 / FPS, strict_duration=False)
        count = video.get_frame_count()
        assert count == 12
        images = _decode(video_path, [count - 1, count], trim=(6 / FPS, 12 / FPS)).get_components().images
        torch.testing.assert_close(images[0], raw_frames[17], rtol=0, atol=1e-7)
        torch.testing.assert_close(images[1], raw_frames[17], rtol=0, atol=1e-7)

    def test_window_past_eof_clamps_to_last_real_frame(self, video_path, raw_frames):
        """strict_duration=False lets the window run past EOF; indices clamp to the last real frame."""
        video = VideoFromFile(video_path).as_trimmed(6 / FPS, 30 / FPS, strict_duration=False)
        images = _decode(video_path, [0, 5, 100], trim=(6 / FPS, 30 / FPS)).get_components().images
        for i, raw_idx in enumerate((6, 11, 23)):
            torch.testing.assert_close(images[i], raw_frames[raw_idx], rtol=0, atol=1e-7)
