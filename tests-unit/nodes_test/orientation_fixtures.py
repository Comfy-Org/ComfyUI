"""Fixture generator for LoadImage orientation regression tests.

Each fixture stores *raw* pixels R plus an orientation tag o such that the correctly displayed
image is D (what a browser shows). D is a fixed non-square pattern with four distinct quadrant
colours and a marker in the top-left, so every one of the 8 orientations gives a different D->R.
Only Pillow + numpy are required (16-bit PNG/TIFF and odd chunk orders are written by hand).
"""
import os
import struct
import zlib

import numpy as np
from PIL import Image, features

HAS_AVIF = features.check("avif")

W, H = 64, 40  # displayed size (landscape, non-square)
TAG_ORIENTATION = 0x0112

# PIL transpose that exif_transpose applies for each orientation (raw -> display).
_FWD = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90}
_INV = {**_FWD, 6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270}


def display_pattern(bits=8, channels=3):
    """The image as it should appear (H x W x C)."""
    hi = 255 if bits == 8 else 65535
    d = np.zeros((H, W, 3), np.float64)
    d[:H // 2, :W // 2] = (1.0, 0.1, 0.1)   # top-left red
    d[:H // 2, W // 2:] = (0.1, 1.0, 0.1)   # top-right green
    d[H // 2:, :W // 2] = (0.1, 0.1, 1.0)   # bottom-left blue
    d[H // 2:, W // 2:] = (1.0, 1.0, 0.1)   # bottom-right yellow
    d[2:8, 2:14] = (1.0, 1.0, 1.0)          # white marker, top-left, wider than tall
    if bits == 16:  # low-order detail that 8-bit clipping destroys
        d = d * (60000 / 65535) + (np.arange(W)[None, :, None] % 7) * (37 / 65535)
    out = np.round(d * hi).astype(np.uint8 if bits == 8 else np.uint16)
    if channels == 4:
        a = np.full((H, W, 1), hi, out.dtype)
        a[:, :W // 4] = 0  # left quarter transparent
        out = np.concatenate([out, a], axis=2)
    return out


def to_raw(arr, orientation):
    """Inverse of the display transform: what is stored in the file."""
    if orientation in (1, None):
        return arr
    k = {3: 2, 6: 1, 8: 3}  # np.rot90 counter-clockwise turns for the inverse transform
    if orientation in k:
        return np.ascontiguousarray(np.rot90(arr, k[orientation]))
    if orientation == 2:
        return np.ascontiguousarray(arr[:, ::-1])
    if orientation == 4:
        return np.ascontiguousarray(arr[::-1])
    if orientation == 5:
        return np.ascontiguousarray(arr.transpose(1, 0, 2))
    if orientation == 7:
        return np.ascontiguousarray(np.rot90(arr, 2).transpose(1, 0, 2))
    raise ValueError(orientation)


def exif_bytes(orientation, big_endian=False):
    """Raw TIFF-structured EXIF payload (no 'Exif\\0\\0' header)."""
    e = '>' if big_endian else '<'
    hdr = (b'MM' if big_endian else b'II') + struct.pack(e + 'HI', 42, 8)
    ifd = struct.pack(e + 'H', 1) + struct.pack(e + 'HHIHH', TAG_ORIENTATION, 3, 1, orientation, 0) + struct.pack(e + 'I', 0)
    return hdr + ifd


def _png_chunk(tag, data):
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png_manual(path, arr, orientation, exif_after_idat=False):
    """PNG of any bit depth (8/16) and 3/4 channels with an eXIf chunk before or after IDAT."""
    h, w, c = arr.shape
    bits = 16 if arr.dtype == np.uint16 else 8
    color = {3: 2, 4: 6}[c]
    dt = '>u2' if bits == 16 else 'u1'
    raw = b''.join(b'\x00' + row.astype(dt).tobytes() for row in arr)
    chunks = [_png_chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, bits, color, 0, 0, 0))]
    ex = [_png_chunk(b'eXIf', exif_bytes(orientation))] if orientation else []
    idat = [_png_chunk(b'IDAT', zlib.compress(raw))]
    chunks += (idat + ex) if exif_after_idat else (ex + idat)
    chunks.append(_png_chunk(b'IEND', b''))
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + b''.join(chunks))


def write_tiff_manual(path, arr, orientation, pages=1):
    """Uncompressed little-endian TIFF (8/16-bit, RGB/RGBA), Orientation tag in every IFD."""
    h, w, c = arr.shape
    bits = 16 if arr.dtype == np.uint16 else 8
    data = arr.astype('<u2' if bits == 16 else 'u1').tobytes()
    out = bytearray(b'II*\x00' + struct.pack('<I', 0))
    ifd_ptr_pos = 4
    for _ in range(pages):
        bps_off = len(out)
        out += struct.pack('<' + 'H' * c, *([bits] * c))
        strip_off = len(out)
        out += data
        if len(out) % 2:
            out += b'\x00'
        tags = [(256, 3, 1, w), (257, 3, 1, h), (258, 3, c, bps_off), (259, 3, 1, 1), (262, 3, 1, 2),
                (273, 4, 1, strip_off), (277, 3, 1, c), (278, 3, 1, h), (279, 4, 1, len(data)), (284, 3, 1, 1)]
        if orientation:
            tags.append((274, 3, 1, orientation))
        if c == 4:
            tags.append((338, 3, 1, 2))  # unassociated alpha
        tags.sort()
        ifd_off = len(out)
        struct.pack_into('<I', out, ifd_ptr_pos, ifd_off)
        out += struct.pack('<H', len(tags))
        for tag, typ, cnt, val in tags:
            if typ == 3 and cnt == 1:
                out += struct.pack('<HHIHH', tag, typ, cnt, val, 0)
            else:
                out += struct.pack('<HHII', tag, typ, cnt, val)
        ifd_ptr_pos = len(out)
        out += struct.pack('<I', 0)
    with open(path, 'wb') as f:
        f.write(bytes(out))


def _pil_exif(orientation):
    e = Image.Exif()
    if orientation:
        e[TAG_ORIENTATION] = orientation
    return e


def save_pillow(path, arr, orientation, fmt, **kw):
    img = Image.fromarray(arr)
    if orientation:
        kw['exif'] = _pil_exif(orientation)
    img.save(path, fmt, **kw)


def build_all(outdir):
    """Write every fixture. Returns list of dicts: name, path, expected (H,W,C array), bits, tol, note."""
    os.makedirs(outdir, exist_ok=True)
    cases = []
    d8 = display_pattern(8)
    d16 = display_pattern(16)

    def add(name, ext, writer, expected, tol=0.03, bits=8, group='core', expect_alpha=None):
        p = os.path.join(outdir, f'{name}.{ext}')
        writer(p)
        cases.append(dict(name=name, path=p, expected=expected, tol=tol, bits=bits, group=group, expect_alpha=expect_alpha))

    for o in range(1, 9):
        r = to_raw(d8, o)
        add(f'jpeg_o{o}', 'jpg', lambda p, r=r, o=o: save_pillow(p, r, o, 'JPEG', quality=95, subsampling=0), d8, 0.04)
        add(f'png_o{o}', 'png', lambda p, r=r, o=o: save_pillow(p, r, o, 'PNG'), d8)
        add(f'webp_o{o}', 'webp', lambda p, r=r, o=o: save_pillow(p, r, o, 'WEBP', lossless=True), d8)
        add(f'tiff_o{o}', 'tif', lambda p, r=r, o=o: write_tiff_manual(p, r, o), d8)
        add(f'png16_o{o}', 'png', lambda p, o=o: write_png_manual(p, to_raw(d16, o), o), d16, 5e-4, 16, 'deep')
        add(f'tiff16_o{o}', 'tif', lambda p, o=o: write_tiff_manual(p, to_raw(d16, o), o), d16, 5e-4, 16, 'deep')
        if HAS_AVIF:
            add(f'avif_o{o}', 'avif', lambda p, r=r, o=o: save_pillow(p, r, o, 'AVIF', quality=100), d8, 0.05, group='avif')

    # Edge cases (orientation 6 = the common "phone held upright" case; 5 = mirrored)
    for o in (6, 5):
        r = to_raw(d8, o)
        add(f'jpeg_bigendian_o{o}', 'jpg', lambda p, r=r, o=o: save_pillow(p, r, None, 'JPEG', quality=95, subsampling=0,
            exif=b'Exif\x00\x00' + exif_bytes(o, big_endian=True)), d8, 0.04, group='edge')
        add(f'png_exif_after_idat_o{o}', 'png', lambda p, r=r, o=o: write_png_manual(p, r, o, exif_after_idat=True), d8, group='edge')
    d8a = display_pattern(8, 4)
    add('png_rgba_o6', 'png', lambda p: save_pillow(p, to_raw(d8a, 6), 6, 'PNG'), d8, group='edge', expect_alpha=d8a[..., 3])
    add('png_rgba_o7', 'png', lambda p: save_pillow(p, to_raw(d8a, 7), 7, 'PNG'), d8, group='edge', expect_alpha=d8a[..., 3])
    add('webp_rgba_o6', 'webp', lambda p: save_pillow(p, to_raw(d8a, 6), 6, 'WEBP', lossless=True, exact=True), d8, group='edge', expect_alpha=d8a[..., 3])

    def w_palette(p, o=6):
        img = Image.fromarray(to_raw(d8a, o)).convert('RGB').quantize(8)
        img.save(p, 'PNG', exif=_pil_exif(o))
    add('png_palette_o6', 'png', w_palette, d8, 0.05, group='edge')

    def w_cmyk(p, o=6):
        Image.fromarray(to_raw(d8, o)).convert('CMYK').save(p, 'JPEG', quality=95, exif=_pil_exif(o))
    add('jpeg_cmyk_o6', 'jpg', w_cmyk, d8, 0.06, group='edge')

    def w_gray(p, o=6):
        Image.fromarray(to_raw(d8, o)).convert('L').save(p, 'JPEG', quality=95, exif=_pil_exif(o))
    add('jpeg_gray_o6', 'jpg', w_gray, np.repeat(np.asarray(Image.fromarray(d8).convert('L'))[..., None], 3, 2), 0.04, group='edge')

    # Frames must differ, or the encoders merge them into a single still image.
    anim_frames = []
    for k in range(3):
        f = d8.copy()
        if k:
            f[H // 2:] = k * 80  # bottom half differs per frame
        anim_frames.append(f)

    def w_apng(p, o=6):
        frames = [Image.fromarray(to_raw(f, o)) for f in anim_frames]
        frames[0].save(p, 'PNG', save_all=True, append_images=frames[1:], duration=100, exif=_pil_exif(o))
    add('apng_3f_o6', 'png', w_apng, d8, group='multi')

    def w_awebp(p, o=6):
        frames = [Image.fromarray(to_raw(f, o)) for f in anim_frames]
        frames[0].save(p, 'WEBP', save_all=True, append_images=frames[1:], duration=100, lossless=True, exif=_pil_exif(o))
    add('webp_anim_3f_o6', 'webp', w_awebp, d8, group='multi')
    cases[-1]['expected_frames'] = anim_frames
    add('tiff_2page_o6', 'tif', lambda p: write_tiff_manual(p, to_raw(d8, 6), 6, pages=2), d8, group='multi')

    xmp6 = (b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
            b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
            b'xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>')
    # Browsers ignore XMP orientation, so the stored pixels ARE the displayed image.
    add('jpeg_xmp_only_o6', 'jpg', lambda p: Image.fromarray(d8).save(p, 'JPEG', quality=95, subsampling=0, xmp=xmp6), d8, 0.04, group='edge')

    def w_awebp_xmp(p):
        frames = [Image.fromarray(f) for f in anim_frames]
        frames[0].save(p, 'WEBP', save_all=True, append_images=frames[1:], duration=100, lossless=True, xmp=xmp6)
    add('webp_anim_3f_xmp_only_o6', 'webp', w_awebp_xmp, d8, group='edge')
    cases[-1]['expected_frames'] = anim_frames

    add('jpeg_no_exif', 'jpg', lambda p: save_pillow(p, d8, None, 'JPEG', quality=95, subsampling=0), d8, 0.04, group='edge')
    add('jpeg_corrupt_exif', 'jpg', lambda p: save_pillow(p, d8, None, 'JPEG', quality=95, subsampling=0,
        exif=b'Exif\x00\x00II*\x00\xff\xff\xff\x7f' + b'\x00' * 6), d8, 0.04, group='edge')
    add('jpeg_orientation_0', 'jpg', lambda p: save_pillow(p, d8, None, 'JPEG', quality=95, subsampling=0,
        exif=b'Exif\x00\x00' + exif_bytes(0)), d8, 0.04, group='edge')
    add('jpeg_orientation_9', 'jpg', lambda p: save_pillow(p, d8, None, 'JPEG', quality=95, subsampling=0,
        exif=b'Exif\x00\x00' + exif_bytes(9)), d8, 0.04, group='edge')
    return cases
