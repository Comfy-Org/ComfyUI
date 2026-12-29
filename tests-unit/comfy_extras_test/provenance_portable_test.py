import numpy as np
import pytest

from comfy_extras.image_provenance import payload, portable, watermark


def test_portable_saturation_and_offsets():
    # Fixed Blood v1 outputs also exercise the codec on hosts without a native binary.
    pixels = np.full((320, 320, 3), 128, dtype=np.uint8)
    pixels[:8, :8] = np.array([255, 255, 0, 0, 0, 0, 255, 255])[:, None]
    pixels[:8, 8:16] = 255 - pixels[:8, :8]
    pixels[:8, 16:24] = 0
    pixels[:8, 24:32] = 255
    portable.mark(pixels, np.zeros(1600, dtype=np.uint8), portable.LEGACY)
    np.testing.assert_array_equal(pixels[0, :8, 0], [251, 253, 2, 4, 4, 2, 253, 251])
    votes = portable.votes(pixels, profile=portable.LEGACY)
    assert votes.shape == (40, 40) and votes.dtype == np.int32
    np.testing.assert_array_equal(votes[0, :5], [-573, -573, -735, -735, -735])
    shifted = portable.votes(pixels, x=3, y=6, profile=portable.LEGACY)
    np.testing.assert_array_equal(shifted[0, :5], [-691, -711, -499, -629, -735])
    assert not shifted[:, -1].any() and not shifted[-1].any()


def test_portable_roundtrip_without_library(monkeypatch):
    monkeypatch.setattr(watermark, "_library", lambda: None)
    rng = np.random.default_rng(31)
    pixels = rng.integers(0, 256, (663, 853, 4), dtype=np.uint8)
    record = payload.new_record("Example", "Generator", "1", "org/model", "created")
    marked = watermark.embed(pixels, record)
    np.testing.assert_array_equal(marked[..., 3], pixels[..., 3])
    np.testing.assert_array_equal(marked[656:], pixels[656:])
    np.testing.assert_array_equal(marked[:, 848:], pixels[:, 848:])
    assert watermark.extract(marked) == record
    assert watermark.extract(marked[9:-13, 17:-6]) == record


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("profile", [portable.SOFT, portable.DETAIL, portable.STILL, portable.GRAIN, portable.VIDEO, portable.SPARSE, portable.LEGACY])
def test_portable_matches_blood(channels, profile):
    library = watermark._library()
    if library is None:
        pytest.skip("No bundled Blood library on this platform")
    rng = np.random.default_rng(44)
    pixels = rng.integers(0, 256, (703, 797, channels), dtype=np.uint8)
    pixels[:128, :, :3] = np.where(pixels[:128, :, :3] < 128, 0, 255)
    pixels[128:216, :, :3] = 170
    bits = rng.integers(0, 2, 1600, dtype=np.uint8)
    native = pixels.copy()
    watermark._call(library.mark_tile_v2, native, bits, *profile)
    portable.mark(pixels, bits, profile)
    np.testing.assert_array_equal(pixels, native)
    for x, y in [(0, 0), (3, 6), (7, 1), (7, 7)]:
        np.testing.assert_array_equal(portable.votes(pixels, x, y, profile), watermark._votes(native, x, y, profile))


def test_recovery_handles_contrast_change():
    pixels = np.random.default_rng(774).integers(60, 195, size=(320, 320, 3), dtype=np.uint8)
    record = payload.new_record("Example", "Generator", "1", "org/model", "created")
    marked = watermark.embed(pixels, record)
    contrast = np.rint((marked.astype(float) - 128) * 1.25 + 128).astype(np.uint8)
    assert watermark.extract(contrast, search_crop=False) is None
    assert watermark.recover(contrast)[0] == record

def test_fine_grain_sky_and_different_crop_statistics():
    rng = np.random.default_rng(750)
    pixels = rng.integers(126, 134, (513, 827, 3), dtype=np.uint8)
    pixels[:200, :120] = 129
    pixels[:, 560:] = rng.integers(40, 190, (513, 267, 3), dtype=np.uint8)
    assert portable.still_profile(pixels) == portable.DETAIL
    record = payload.new_record("Example", "Generator", "1", "org/model", "created")
    marked = watermark.embed(pixels, record)
    difference = marked[:, :560].astype(np.int16) - pixels[:, :560]
    blocks = difference[:512].reshape(64, 8, 70, 8, 3)
    assert not blocks.sum(axis=1).any()
    assert not blocks.sum(axis=3).any()
    assert np.max(np.abs(difference)) <= 4
    assert watermark.extract(marked) == record
    crop = marked[11:372, 4:408]
    assert portable.still_profile(crop) == portable.SOFT
    assert watermark.extract(crop) == record
    # The same reader must still recognize old marks created on noisy inputs.
    for profile in (portable.STILL, portable.GRAIN, portable.LEGACY):
        old = pixels.copy()
        portable.mark(old, watermark._bits(record), profile)
        assert watermark.extract(old) == record
        assert watermark.extract(old[11:372, 4:408]) == record


@pytest.mark.parametrize("quality", [85, 90, 95])
def test_jpeg_crop_preserves_record(quality):
    from io import BytesIO

    from PIL import Image

    # A gradient and a noisy region, both cropped off the original 8x8 grid.
    rng = np.random.default_rng(47)
    image = np.linspace(45, 205, 1104).astype(np.uint8)[:, None, None]
    image = np.broadcast_to(image, (1104, 720, 3)).copy()
    noise = rng.integers(-30, 31, size=image[528:].shape, dtype=np.int16)
    image[528:] = (image[528:] + noise).astype(np.uint8)
    claim = payload.new_record("Example", "Generator", "1", "org/model", "created")
    marked = watermark.embed(image, claim)
    for y in (17, 563):
        for source, expected in ((image, None), (marked, claim)):
            with BytesIO() as buf:
                Image.fromarray(source[y:y + 500, 39:539]).save(buf, "JPEG", quality=quality, subsampling=2)
                with Image.open(buf) as jpg:
                    assert watermark.extract(np.array(jpg)) == expected


@pytest.mark.parametrize("length", [2, 5, 11])
def test_video_both_parities_without_low_bits(length):
    rng = np.random.default_rng(45)
    pixels = rng.integers(70, 186, (351, 613, 4), dtype=np.uint8)
    pixels[..., :3] = pixels[..., :1]  # Luma texture with no chroma edges.
    claim = payload.new_record("Example", "Generator", "1", "org/model", "created")
    decoded = []
    for t in range(length):
        marked = watermark.embed(pixels, claim, frame_index=t, frame_count=length)
        assert watermark.extract(marked, search_crop=False) == claim
        np.testing.assert_array_equal(marked[..., 3], pixels[..., 3])
        diff = np.abs(marked.astype(np.int16) - pixels)
        assert diff.max() <= 16
        if t % 5 and not (length <= 5 and t == 1):
            assert not diff[..., :2].any()
        marked[..., 2] &= 254
        decoded.append(marked)
    for offset in (0, 1):
        assert watermark.extract_video(decoded[offset::2]) == claim
    assert watermark.extract_video([pixels] * length) is None


def test_legacy_video_and_conflicting_carriers():
    pixels = np.random.default_rng(40).integers(35, 212, (320, 320, 3), dtype=np.uint8)
    claim = payload.new_record("Example", "Generator", "1", "org/model", "created")
    other = payload.new_record("Example", "Generator", "1", "org/other", "created")
    legacy = pixels.copy()
    bits = np.roll(watermark._bits(claim).reshape(40, 40), (7, 13), axis=(0, 1))
    portable.mark(legacy, bits, portable.VIDEO)
    legacy[..., 2] &= 254
    assert watermark.extract_video([legacy, legacy]) == claim
    anchor = watermark.embed(pixels, other, frame_index=0)
    anchor[..., 2] &= 254
    assert watermark.extract_video([legacy, anchor]) is None


def test_video_chroma_bleed_on_block_boundaries():
    from comfy_extras.image_provenance import chroma

    pixels = np.full((320, 320, 3), 128, dtype=np.uint8)
    claim = payload.new_record("Example", "Generator", "1", "org/model", "created")
    frames = []
    for t in (0, 10):
        frame = watermark.embed(pixels, claim, frame_index=t)
        frame[..., 2] &= 254
        # Mix in the opposite color shift at the edge of each cell.
        for strip in chroma._strips(frame):
            edge = np.ones((8, 8), dtype=bool)
            edge[1:-1, 1:-1] = False
            strip[:, :, edge] = 256 - strip[:, :, edge].astype(np.int16)
        assert watermark.extract(frame, search_crop=False) is None
        frames.append(frame)
    assert watermark.extract_video(frames) == claim


def test_intermediate_chroma_copy_and_missing_color_tags():
    from comfy_extras.image_provenance import chroma

    pixels = np.full((336, 584, 3), 128, dtype=np.uint8)
    for strip in chroma._strips(pixels):
        strip[:, ::2] = (198, 94, 172)
        strip[:, 1::2] = (58, 162, 84)
    assert chroma.high_variation(pixels)
    claim = payload.new_record("Example", "Generator", "1", "org/model", "created")
    frame = watermark.embed(pixels, claim, frame_index=2, frame_count=12)
    frame[..., 2] &= 254
    assert watermark.extract_video([frame]) == claim
    # A BT.709 frame decoded using the BT.601 conversion after losing its tags.
    from PIL import Image

    yuv = frame @ np.array([[0.2126, -0.11457, 0.5], [0.7152, -0.38543, -0.454153], [0.0722, 0.5, -0.045847]])
    data = np.rint(yuv + [0, 128, 128]).clip(0, 255).astype(np.uint8)
    unknown = np.array(Image.frombytes("YCbCr", (584, 336), data.tobytes()).convert("RGB"))
    assert watermark.extract_video([unknown]) == claim
