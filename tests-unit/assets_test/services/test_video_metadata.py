"""Tests for the video_metadata service."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.assets.services.media_metadata import extract_media_metadata
from app.assets.services.video_metadata import extract_video_metadata


def _make_video(
    path: Path,
    width: int = 64,
    height: int = 48,
    frames: int = 12,
    fps: int = 8,
    codec: str = "libx264",
) -> Path:
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((height, width, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _make_mp4(
    path: Path, width: int = 64, height: int = 48, frames: int = 12, fps: int = 8
) -> Path:
    return _make_video(path, width=width, height=height, frames=frames, fps=fps)


def _open_streams(monkeypatch, streams):
    """Make ``av.open`` yield a container whose ``streams`` are ``streams``."""
    av = pytest.importorskip("av")

    class _Container:
        def __init__(self):
            self.streams = streams
            self.duration = None

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    monkeypatch.setattr(av, "open", lambda *args, **kwargs: _Container())
    return av


def _video_stream(
    *,
    width: int = 64,
    height: int = 48,
    disposition=0,
    frames: int | None = 12,
    rate: float = 8.0,
):
    return SimpleNamespace(
        type="video",
        disposition=disposition,
        codec_context=SimpleNamespace(width=width, height=height),
        average_rate=rate,
        duration=None,
        time_base=None,
        frames=frames,
    )


class TestExtractVideoMetadata:
    def test_extracts_stream_metadata(self, tmp_path: Path):
        f = _make_mp4(tmp_path / "clip.mp4", width=64, height=48, frames=12, fps=8)

        result = extract_video_metadata(str(f), mime_type="video/mp4")

        assert result is not None
        assert result["kind"] == "video"
        assert result["width"] == 64
        assert result["height"] == 48
        assert result["frame_count"] == 12
        assert result["fps"] == pytest.approx(8.0)
        assert result["duration"] == pytest.approx(12 / 8, abs=0.1)

    def test_works_when_mime_type_is_none(self, tmp_path: Path):
        f = _make_mp4(tmp_path / "no_mime.mp4")

        result = extract_video_metadata(str(f), mime_type=None)

        assert result is not None
        assert result["kind"] == "video"

    @pytest.mark.parametrize(
        "mime",
        ["application/json", "text/plain", "image/png", "audio/mpeg"],
    )
    def test_skips_non_video_mime_types(self, tmp_path: Path, mime: str):
        result = extract_video_metadata(
            str(tmp_path / "untouched.mp4"), mime_type=mime
        )

        assert result is None

    def test_returns_none_for_missing_file(self, tmp_path: Path):
        result = extract_video_metadata(
            str(tmp_path / "does_not_exist.mp4"), mime_type="video/mp4"
        )

        assert result is None

    def test_returns_none_for_corrupt_video(self, tmp_path: Path):
        f = tmp_path / "corrupt.mp4"
        f.write_bytes(b"not actually an mp4 file")

        result = extract_video_metadata(str(f), mime_type="video/mp4")

        assert result is None

    def test_webm_duration_from_container_without_frame_count(self, tmp_path: Path):
        f = _make_video(tmp_path / "clip.webm", frames=12, fps=8, codec="libvpx-vp9")

        result = extract_video_metadata(str(f), mime_type="video/webm")

        assert result is not None
        assert result["duration"] == pytest.approx(12 / 8, abs=0.2)
        assert "frame_count" not in result

    def test_returns_none_for_audio_only_with_cover_art(self, monkeypatch):
        av = pytest.importorskip("av")
        audio = SimpleNamespace(type="audio", disposition=av.stream.Disposition.default)
        cover = _video_stream(
            disposition=av.stream.Disposition.attached_pic,
            frames=None,
            rate=0.0,
        )
        _open_streams(monkeypatch, [audio, cover])

        result = extract_video_metadata("audio_with_cover.mp4", mime_type="video/mp4")

        assert result is None

    def test_skips_cover_art_before_real_video_stream(self, monkeypatch):
        av = pytest.importorskip("av")
        audio = SimpleNamespace(type="audio", disposition=av.stream.Disposition.default)
        cover = _video_stream(
            width=64,
            height=48,
            disposition=av.stream.Disposition.attached_pic,
            frames=None,
            rate=0.0,
        )
        video = _video_stream(width=160, height=96, frames=12, rate=8.0)
        _open_streams(monkeypatch, [audio, cover, video])

        result = extract_video_metadata("cover_then_video.mp4", mime_type="video/mp4")

        assert result is not None
        assert result["kind"] == "video"
        assert result["width"] == 160
        assert result["height"] == 96
        assert result["frame_count"] == 12
        assert result["fps"] == pytest.approx(8.0)


class TestExtractMediaMetadata:
    def test_dispatches_video_mime_to_video_extractor(self, tmp_path: Path):
        f = _make_mp4(tmp_path / "clip.mp4")

        result = extract_media_metadata(str(f), mime_type="video/mp4")

        assert result is not None
        assert result["kind"] == "video"

    def test_dispatches_image_mime_to_image_extractor(self, tmp_path: Path):
        Image = pytest.importorskip("PIL.Image")

        f = tmp_path / "img.png"
        Image.new("RGB", (32, 16)).save(f, format="PNG")

        result = extract_media_metadata(str(f), mime_type="image/png")

        assert result == {"kind": "image", "width": 32, "height": 16}

    def test_returns_none_without_mime_type(self, tmp_path: Path):
        f = _make_mp4(tmp_path / "clip.mp4")

        assert extract_media_metadata(str(f), mime_type=None) is None

    def test_returns_none_for_non_media_mime(self, tmp_path: Path):
        f = tmp_path / "file.bin"
        f.write_bytes(b"\x00")

        assert extract_media_metadata(str(f), mime_type="text/plain") is None


class TestIngestStoresVideoMetadata:
    @staticmethod
    def _assert_video_metadata(meta: dict) -> None:
        assert meta["kind"] == "video"
        assert meta["width"] == 64
        assert meta["height"] == 48
        assert meta["frame_count"] == 12
        assert meta["fps"] == pytest.approx(8.0)
        assert "duration" in meta

    def test_register_file_in_place_stores_video_metadata(
        self, mock_create_session, temp_dir: Path
    ):
        from app.assets.services.ingest import register_file_in_place

        f = _make_mp4(temp_dir / "clip.mp4", width=64, height=48)

        result = register_file_in_place(
            abs_path=str(f), name="clip.mp4", tags=["output"], mime_type="video/mp4"
        )

        self._assert_video_metadata(result.ref.system_metadata or {})

    def test_create_from_hash_stores_video_metadata(
        self, mock_create_session, monkeypatch, temp_dir: Path
    ):
        from app.assets.database.queries.records import create_content
        from app.assets.helpers import to_stored_hash
        from app.assets.services.ingest import create_from_hash

        monkeypatch.setattr("app.assets.mode.hashing_enabled", lambda: True)
        digest = "c" * 64
        f = _make_mp4(temp_dir / "clip.mp4", width=64, height=48)
        with mock_create_session() as session:
            create_content(session, str(f), to_stored_hash(digest), f.stat().st_size)
            session.commit()

        result = create_from_hash(digest, "copy.mp4", mime_type="video/mp4")

        assert result is not None
        self._assert_video_metadata(result.ref.system_metadata or {})
