"""Regression tests: LoadImage must return the image as a browser displays it.

Fixtures are generated into a temp dir at session start (~80 files, all under 64x64, ~1 s),
so nothing binary is committed.

Ground truth is constructed, not taken from Pillow: each file stores pixels R = inverse(D) plus an
orientation tag, and the expected output is the known pattern D. That makes the tests independent
of both decoders (Pillow honours XMP orientation and drops 16-bit RGB to 8 bits; PyAV/FFmpeg
behaviour depends on the bundled FFmpeg version).
"""
import os

import av
import numpy as np
import pytest
import torch

import orientation_fixtures as F

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths  # noqa: E402
import nodes  # noqa: E402

ORIENTATIONS = range(1, 9)

# FFmpeg 8.1 (libavcodec 62.28, bundled with the PyAV >= 17.1 wheels that requirements.txt asks for)
# is the first to export PNG/WebP/TIFF EXIF orientation and to write the Orientation tag the loader
# reads mirroring from. Older builds keep only JPEG/AVIF rotation, so these expectations do not apply.
needs_ffmpeg_8_1 = pytest.mark.skipif(av.library_versions["libavcodec"] < (62, 28),
                                      reason="needs FFmpeg >= 8.1 (PyAV >= 17.1 wheels)")


@pytest.fixture(scope="session")
def fixtures(tmp_path_factory):
    cases = F.build_all(str(tmp_path_factory.mktemp("orientation")))
    return {c["name"]: c for c in cases}


def _load(monkeypatch, path):
    monkeypatch.setattr(folder_paths, "get_annotated_filepath", lambda name: path)
    image, mask = nodes.LoadImage().load_image(os.path.basename(path))
    return image.float().cpu().numpy(), mask.float().cpu().numpy()


def _check(monkeypatch, case):
    image, mask = _load(monkeypatch, case["path"])
    expected = case["expected"].astype(np.float64) / (65535.0 if case["bits"] == 16 else 255.0)
    got = image[0]
    assert got.shape == expected.shape, f"{case['name']}: got {got.shape[1]}x{got.shape[0]}, want {expected.shape[1]}x{expected.shape[0]}"
    err = float(np.abs(got - expected).mean())
    assert err < case["tol"], f"{case['name']}: mean abs error {err:.5f} (mirror/rotation wrong, or precision lost)"
    if case.get("expect_alpha") is not None:
        want_mask = 1.0 - case["expect_alpha"] / 255.0
        assert mask[0].shape == want_mask.shape
        assert np.abs(mask[0] - want_mask).mean() < 0.02, "mask not oriented like the image"
    return image


# --- the original bug: every EXIF orientation, every common still format -------------------------

@needs_ffmpeg_8_1
@pytest.mark.parametrize("fmt", ["jpeg", "png", "webp", "tiff"])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_exif_orientation(fixtures, monkeypatch, fmt, orientation):
    _check(monkeypatch, fixtures[f"{fmt}_o{orientation}"])


@needs_ffmpeg_8_1
@pytest.mark.skipif(not F.HAS_AVIF, reason="Pillow built without AVIF")
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_avif_irot_imir(fixtures, monkeypatch, orientation):
    # Pillow's AVIF encoder turns the EXIF orientation into irot/imir boxes (the HEIF/AVIF-native form).
    _check(monkeypatch, fixtures[f"avif_o{orientation}"])


# --- 16-bit must survive orientation (the reason LoadImage moved to PyAV) ------------------------

@needs_ffmpeg_8_1
@pytest.mark.parametrize("fmt", ["png16", "tiff16"])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_16bit_precision_kept_when_oriented(fixtures, monkeypatch, fmt, orientation):
    # tol 5e-4; an 8-bit round trip of this pattern gives ~1e-3
    _check(monkeypatch, fixtures[f"{fmt}_o{orientation}"])


# --- alpha / colour-model edge cases ------------------------------------------------------------

@needs_ffmpeg_8_1
@pytest.mark.parametrize("name", ["png_rgba_o6", "png_rgba_o7", "webp_rgba_o6", "png_palette_o6",
                                  "jpeg_cmyk_o6", "jpeg_gray_o6", "jpeg_bigendian_o6", "jpeg_bigendian_o5"])
def test_edge_formats(fixtures, monkeypatch, name):
    _check(monkeypatch, fixtures[name])


# --- multi-frame ---------------------------------------------------------------------------------

@needs_ffmpeg_8_1
@pytest.mark.parametrize("name", ["apng_3f_o6", "tiff_2page_o6", "webp_anim_3f_o6"])
def test_multiframe_first_frame_oriented(fixtures, monkeypatch, name):
    image = _check(monkeypatch, fixtures[name])
    assert np.isfinite(image).all()


def test_animated_webp_loads_every_frame(fixtures, monkeypatch):
    # FFmpeg 9 decodes animated WebP frames without their orientation; older FFmpeg decodes none.
    case = fixtures["webp_anim_3f_o6"]
    image, _ = _load(monkeypatch, case["path"])
    assert image.shape[0] == len(case["expected_frames"])
    for i, expected in enumerate(case["expected_frames"]):
        err = float(np.abs(image[i] - expected / 255.0).mean())
        assert err < case["tol"], f"frame {i}: mean abs error {err:.5f}"


def test_animated_webp_xmp_only_orientation_ignored(fixtures, monkeypatch):
    # Animated WebP takes the Pillow path, whose exif_transpose would apply XMP orientation; browsers do not.
    case = fixtures["webp_anim_3f_xmp_only_o6"]
    image, _ = _load(monkeypatch, case["path"])
    assert image.shape[0] == len(case["expected_frames"])
    for i, expected in enumerate(case["expected_frames"]):
        assert image[i].shape == expected.shape, f"frame {i}: got {image[i].shape[1]}x{image[i].shape[0]}"
        err = float(np.abs(image[i] - expected / 255.0).mean())
        assert err < case["tol"], f"frame {i}: mean abs error {err:.5f}"


# --- metadata that must NOT rotate ---------------------------------------------------------------

@needs_ffmpeg_8_1
@pytest.mark.parametrize("name", ["jpeg_no_exif", "jpeg_corrupt_exif", "jpeg_orientation_0", "jpeg_orientation_9",
                                  "jpeg_xmp_only_o6"])
def test_no_or_invalid_orientation_left_alone(fixtures, monkeypatch, name):
    # XMP-only orientation: browsers ignore it, so LoadImage must too (Pillow's exif_transpose would rotate it).
    _check(monkeypatch, fixtures[name])
