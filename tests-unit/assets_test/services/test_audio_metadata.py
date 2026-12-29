"""Tests for audio asset metadata extraction."""
from __future__ import annotations

import wave
from pathlib import Path

import pytest

from app.assets.services.media_metadata import extract_media_metadata


def _make_wav(path: Path, channels: int = 2, rate: int = 48000) -> Path:
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(b"\0" * (rate // 2 * channels * 2))
    return path


def test_extracts_audio_metadata(tmp_path):
    pytest.importorskip("av")
    f = _make_wav(tmp_path / "clip.wav")
    assert extract_media_metadata(str(f), mime_type="audio/wav") == {
        "kind": "audio", "duration": 0.5, "sample_rate": 48000, "channels": 2,
    }


def test_extracts_compressed_audio_metadata(tmp_path):
    av = pytest.importorskip("av")
    source = _make_wav(tmp_path / "clip.wav", channels=1, rate=44100)
    encoded = tmp_path / "clip.flac"
    with av.open(str(source)) as inp, av.open(str(encoded), "w") as out:
        stream = out.add_stream("flac", rate=44100)
        stream.codec_context.layout = "mono"
        for frame in inp.decode(audio=0):
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    assert extract_media_metadata(str(encoded), mime_type="audio/flac") == {
        "kind": "audio", "duration": 0.5, "sample_rate": 44100, "channels": 1,
    }


def test_corrupt_audio_returns_none(tmp_path):
    pytest.importorskip("av")
    f = tmp_path / "broken.wav"
    f.write_bytes(b"not an audio file")
    assert extract_media_metadata(str(f), mime_type="audio/wav") is None


def test_register_audio_stores_metadata(mock_create_session, temp_dir):
    pytest.importorskip("av")
    from app.assets.services.ingest import register_file_in_place

    f = _make_wav(temp_dir / "clip.wav")
    result = register_file_in_place(
        abs_path=str(f), name=f.name, tags=["output"], mime_type="audio/wav"
    )
    meta = result.ref.system_metadata
    assert meta["kind"] == "audio"
    assert meta["duration"] == 0.5
    assert meta["sample_rate"] == 48000
    assert meta["channels"] == 2


def test_register_corrupt_audio_keeps_file_metadata(mock_create_session, temp_dir):
    pytest.importorskip("av")
    from app.assets.services.ingest import register_file_in_place

    f = temp_dir / "broken.wav"
    f.write_bytes(b"not an audio file")
    result = register_file_in_place(
        abs_path=str(f), name=f.name, tags=["output"], mime_type="audio/wav"
    )
    meta = result.ref.system_metadata
    assert meta["content_length"] == f.stat().st_size
    assert "duration" not in meta


@pytest.mark.parametrize(
    ("extra_stream", "stream_duration", "expected"),
    [
        (False, None, {"duration": 2.0}),
        (True, None, {}),
        (True, 1, {"duration": 0.5}),
    ],
)
def test_audio_uses_first_stream_without_decoding(monkeypatch, extra_stream, stream_duration, expected):
    from contextlib import nullcontext
    from fractions import Fraction
    from types import SimpleNamespace

    av = pytest.importorskip("av")
    first = SimpleNamespace(duration=stream_duration, time_base=Fraction(1, 2),
                            codec_context=SimpleNamespace(sample_rate=48000, channels=2))
    second = SimpleNamespace(duration=4, time_base=Fraction(1, 2),
                             codec_context=SimpleNamespace(sample_rate=44100, channels=1))

    class Streams(list):
        @property
        def audio(self):
            return self

    container = SimpleNamespace(streams=Streams([first, second] if extra_stream else [first]),
                                duration=2 * av.time_base)
    # Header-only container: there is deliberately no decode or demux method.
    def open_local(_path, *, options):
        assert options["protocol_whitelist"] == "file"
        return nullcontext(container)

    monkeypatch.setattr(av, "open", open_local)
    assert extract_media_metadata("clip.flac", mime_type="audio/flac") == {
        "kind": "audio", "sample_rate": 48000, "channels": 2, **expected,
    }


def test_omits_unavailable_audio_fields(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    av = pytest.importorskip("av")
    stream = SimpleNamespace(duration=None, time_base=None,
                             codec_context=SimpleNamespace(sample_rate=0, channels=0))

    class Streams(list):
        audio = [stream]

    container = SimpleNamespace(streams=Streams([stream]), duration=None)
    monkeypatch.setattr(av, "open", lambda *_args, **_kwargs: nullcontext(container))
    assert extract_media_metadata("clip.wav", mime_type="audio/wav") == {"kind": "audio"}


def test_scan_enrichment_stores_audio_metadata(session, temp_dir):
    pytest.importorskip("av")
    from app.assets.database.models import Asset, AssetContent
    from app.assets.scanner import enrich_asset

    path = _make_wav(temp_dir / "scan.wav")
    stat = path.stat()
    content = AssetContent(path=str(path), hash=None, size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    session.add(content)
    session.flush()
    record = Asset(content_id=content.id, name=path.name)
    session.add(record)
    session.commit()

    assert enrich_asset(session, str(path), content.id, record.id)
    assert record.system_metadata["kind"] == "audio"
    assert record.system_metadata["duration"] == 0.5
    assert record.system_metadata["sample_rate"] == 48000
    assert record.system_metadata["channels"] == 2
    assert record.system_metadata["content_length"] == stat.st_size
