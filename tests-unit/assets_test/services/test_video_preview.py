"""ProRes previews: H.264 in a faststart MP4 that every browser plays, tonemapped to SDR."""

from unittest.mock import patch

import av
import numpy as np
import pytest
from av.video.reformatter import ColorTrc

from app.assets.lifecycle import remove_partial_previews
from app.assets.services import video_preview
from app.assets.services.preview_limits import PreviewSkipped

from .preview_helpers import set_display_rotation, write_prores


def _first_pixel(path) -> list[int]:
    with av.open(str(path)) as container:
        return next(container.decode(video=0)).to_ndarray(format="rgb24")[0, 0].tolist()


@pytest.mark.parametrize(("size", "preview"), [((3840, 2160), (1920, 1080)), ((1080, 1920), (1080, 1920)), ((2160, 3840), (1080, 1920)), ((641, 361), (640, 360))])
def test_previews_fit_1080p_with_even_sides_and_never_upscale(size, preview):
    assert video_preview._preview_size(*size) == preview


def test_a_preview_is_browser_playable_h264(roots, tmp_path):
    source = write_prores(tmp_path / "clip.mov", 64, 48, frames=3, alpha=True, audio=True)
    ref = video_preview.write_video_preview(str(source))

    path = roots / "previews" / ref["filename"]
    assert ref == {"filename": ref["filename"], "width": 64, "height": 48}
    assert [p.name for p in (roots / "previews").iterdir()] == [ref["filename"]], "no temp file is left"
    data = path.read_bytes()
    assert data.find(b"moov") < data.find(b"mdat"), "faststart"
    with av.open(str(path)) as container:
        video, audio = container.streams.video[0], container.streams.audio[0]
        assert (video.codec_context.name, video.codec_context.pix_fmt, video.frames) == ("h264", "yuv420p", 3)
        assert (video.codec_context.color_primaries, video.codec_context.color_trc) == (1, ColorTrc.IEC61966_2_1)
        assert audio.codec_context.name == "aac"


def test_hdr_is_tonemapped_not_clipped(tmp_path):
    for name, transfer in (("pq", ColorTrc.SMPTE2084), ("hlg", ColorTrc.ARIB_STD_B67)):
        dest = tmp_path / f"{name}.mp4"
        video_preview._transcode(str(write_prores(tmp_path / f"{name}.mov", 16, 16, value=0.75, transfer=transfer)), str(dest))
        assert all(100 < c < 240 for c in _first_pixel(dest)), name


def test_sdr_keeps_its_values(tmp_path):
    dest = tmp_path / "sdr.mp4"
    video_preview._transcode(str(write_prores(tmp_path / "sdr.mov", 16, 16, value=0.5)), str(dest))
    assert all(abs(c - 128) <= 2 for c in _first_pixel(dest))


@pytest.mark.parametrize("degrees", [90, -90, 180])
def test_the_display_rotation_is_applied(tmp_path, degrees):
    image = np.zeros((32, 64, 3), np.float32)
    image[:16, :32, 0] = 1.0
    source = set_display_rotation(write_prores(tmp_path / "clip.mov", 64, 32, value=image), degrees)
    dest = tmp_path / "rotated.mp4"

    assert video_preview._transcode(str(source), str(dest)) == ((32, 64) if degrees % 180 else (64, 32))
    with av.open(str(dest)) as container:
        red = next(container.decode(video=0)).to_ndarray(format="rgb24")[..., 0] > 128
    assert (red == np.rot90(image[..., 0] > 0.5, k=degrees // 90)).mean() > 0.95


def test_a_variable_frame_rate_keeps_its_timestamps(tmp_path):
    source = write_prores(tmp_path / "vfr.mov", 16, 16, pts_ms=[0, 40, 50, 130, 140, 300])
    dest = tmp_path / "vfr.mp4"

    video_preview._transcode(str(source), str(dest))
    with av.open(str(dest)) as container:
        assert [round(float(frame.time), 3) for frame in container.decode(video=0)] == [0, 0.04, 0.05, 0.13, 0.14, 0.3]


def test_a_corrupt_packet_is_skipped(tmp_path):
    source = write_prores(tmp_path / "clip.mov", 64, 32, frames=3)
    data = bytearray(source.read_bytes())
    mdat = data.find(b"mdat")
    mdat_size = int.from_bytes(data[mdat - 4:mdat], "big")
    corrupt = slice(mdat + mdat_size // 3, mdat + mdat_size // 2)
    data[corrupt] = bytes(corrupt.stop - corrupt.start)
    source.write_bytes(data)

    assert video_preview._transcode(str(source), str(tmp_path / "clip.mp4")) == (64, 32)


@pytest.mark.parametrize(
    ("reason", "pixel_cap", "interrupt_check"),
    [("too_large", 64 * 48 - 1, None), ("interrupted", 64 * 48, lambda: True)],
)
def test_a_skipped_preview_leaves_no_file(roots, tmp_path, reason, pixel_cap, interrupt_check):
    source = write_prores(tmp_path / "clip.mov", 64, 48)

    with patch.object(video_preview, "PREVIEW_MAX_SOURCE_PIXELS", pixel_cap), pytest.raises(PreviewSkipped, match=f"^{reason}$"):
        video_preview.write_video_preview(str(source), interrupt_check)
    assert list((roots / "previews").iterdir()) == []


def test_startup_removes_partial_previews(roots):
    previews = roots / "previews"
    for name in ("a.mp4.tmp", f"{'0' * 64}.jpg.{'1' * 32}.tmp", f"{'2' * 64}.mp4"):
        (previews / name).write_bytes(b"x")

    remove_partial_previews()

    assert [p.name for p in previews.iterdir()] == [f"{'2' * 64}.mp4"]
