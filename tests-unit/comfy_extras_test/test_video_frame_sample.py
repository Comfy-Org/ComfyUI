"""Tests for VideoFrameSample respecting trim window, crop, and rotation (#18242)."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from comfy_api.latest import InputImpl, Types
from comfy_extras import nodes_dataset


def _write_colored_mp4(
    path: Path,
    frame_colors: list[tuple[int, int, int]],
    *,
    fps: int = 10,
    width: int = 32,
    height: int = 16,
) -> Path:
    """Write a synthetic MP4 where frame k has distinct colors per quadrant and index."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for k, (r, g, b) in enumerate(frame_colors):
            arr = np.zeros((height, width, 3), dtype=np.uint8)
            arr[:, :, 0] = r
            arr[:, :, 1] = g
            arr[:, :, 2] = b
            # Distinct top-left vs bottom-right tint so crop & rotation are distinguishable.
            arr[: height // 2, : width // 2, 0] = min(255, r + 40)
            arr[height // 2 :, width // 2 :, 2] = min(255, b + 40)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = k
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    return path


def test_video_frame_sample_uniform_and_random_respect_trim_window(tmp_path):
    # 20 frames at 10 fps = 2.0s; first 1.0s (frames 0..9) has low red, second 1.0s has high red.
    colors = [(20, 20, 200) if i < 10 else (210, 20, 20) for i in range(20)]
    video_path = _write_colored_mp4(tmp_path / "trim.mp4", colors, fps=10)
    trimmed = InputImpl.VideoFromFile(str(video_path)).as_trimmed(
        start_time=1.0, duration=1.0
    )

    for strategy in ("uniform", "random"):
        out = nodes_dataset.VideoFrameSampleNode.execute(
            video=trimmed, num_frames=4, strategy=strategy, seed=42
        )
        sampled = out.args[0].get_components().images
        assert sampled.shape == (4, 16, 32, 3)
        # All sampled frames must come from frames 10..19 (high red, low blue), never frame 0..9.
        assert sampled[:, :, :, 0].mean().item() > 0.65
        assert sampled[:, :, :, 2].mean().item() < 0.35


def test_video_frame_sample_applies_crop_after_rotation(tmp_path, monkeypatch):
    # Single distinct frame: top-left quadrant has extra red, bottom-right has extra blue.
    colors = [(120, 40, 40)] * 6
    video_path = _write_colored_mp4(
        tmp_path / "rotate_crop.mp4", colors, fps=10, width=32, height=16
    )

    # Simulate a 90-degree CCW display matrix rotation: (32x16) -> (16x32).
    monkeypatch.setattr(
        nodes_dataset._FrameOrientationReader,
        "read",
        lambda self, _frame: (1, False),
    )

    # On the rotated (16w x 32h) image: crop width=8, height=16 at (x=0, y=0).
    cropped = InputImpl.VideoFromFile(str(video_path)).as_cropped(0, 0, 8, 16)
    sampled_out = nodes_dataset.VideoFrameSampleNode.execute(
        video=cropped, num_frames=2, strategy="uniform", seed=0
    )
    sampled_images = sampled_out.args[0].get_components().images

    # Compare directly against VideoFromFile.get_components() reference implementation.
    ref_images = cropped.get_components().images
    assert sampled_images.shape == (2, 16, 8, 3)
    assert ref_images.shape[1:] == (16, 8, 3)
    assert torch.allclose(sampled_images[0], ref_images[0], atol=0.05)
    assert torch.allclose(sampled_images[-1], ref_images[-1], atol=0.05)
    assert (sampled_images[0] - ref_images[0]).abs().mean().item() < 0.01


def test_video_frame_sample_components_input():
    frames = torch.zeros((6, 8, 8, 3), dtype=torch.float32)
    for idx in range(6):
        frames[idx] = idx / 5.0
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=frames, frame_rate=Fraction(10))
    )
    out = nodes_dataset.VideoFrameSampleNode.execute(
        video=video, num_frames=3, strategy="uniform", seed=0
    )
    sampled = out.args[0].get_components().images
    assert sampled.shape == (3, 8, 8, 3)
    assert torch.allclose(
        sampled[:, 0, 0, 0], torch.tensor([0.0, 0.4, 1.0]), atol=1e-4
    )
