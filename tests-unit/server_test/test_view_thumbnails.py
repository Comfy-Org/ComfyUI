import asyncio
import os
import threading
from io import BytesIO

import pytest
from aiohttp import web
from PIL import Image, PngImagePlugin

from app import view_thumbnails


def image_file(path, size=(561, 374), mode='RGB', color='red', **options):
    with Image.new(mode, size, color) as image:
        image.save(path, **options)
    return path


def key(path, *, size=128, webp=False):
    return view_thumbnails.ThumbnailKey(
        str(path), view_thumbnails.SourceVersion.from_stat(path.stat()), size, webp
    )


@pytest.mark.parametrize('ext, mode, color, kind, expected_mode', [
    ('jpg', 'RGB', 'red', 'image/jpeg', 'RGB'),
    ('png', 'RGBA', (255, 0, 0, 79), 'image/webp', 'RGBA'),
])
def test_render_fit_and_preserve_original(tmp_path, ext, mode, color, kind, expected_mode):
    path = image_file(tmp_path / f'image.{ext}', mode=mode, color=color)
    original = path.read_bytes()
    body, media_type = view_thumbnails._render_thumbnail(key(path))
    with Image.open(BytesIO(body)) as preview:
        assert preview.size == (128, 85)
        assert preview.mode == expected_mode
        if mode == 'RGBA':
            assert preview.getpixel((40, 40))[3] == 79
    assert media_type == kind
    assert path.read_bytes() == original


def test_jpeg_orientation(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    path = image_file(tmp_path / 'oriented.jpg', exif=exif)
    body, _ = view_thumbnails._render_thumbnail(key(path))
    with Image.open(BytesIO(body)) as preview:
        assert preview.size == (85, 128)
        assert 274 not in preview.getexif()


def test_preserve_high_bit_depth_hdr_and_small_images(tmp_path):
    pq = PngImagePlugin.PngInfo()
    pq.add(b'cICP', bytes((9, 16, 0, 1)))
    paths = [
        image_file(tmp_path / 'high.png', mode='I;16', color=32768),
        image_file(tmp_path / 'hdr.png', pnginfo=pq),
        image_file(tmp_path / 'small.jpg', size=(64, 32)),
    ]
    assert [view_thumbnails._render_thumbnail(key(path)) for path in paths] == [None] * 3


@pytest.mark.parametrize('metadata', [
    b'<rdf:Description hdrgm:Version="1.0"/>',
    b'<rdf:Description xmlns:gain="http://ns.adobe.com/hdr-gain-map/1.0/" gain:Version="1.0"/>',
])
def test_preserve_jpeg_with_hdr_gain_map_metadata(tmp_path, metadata):
    path = image_file(tmp_path / 'hdr.jpg')
    jpeg = path.read_bytes()
    # Insert an XMP APP1 segment directly for compatibility with older Pillow.
    xmp = b'http://ns.adobe.com/xap/1.0/\0' + metadata
    path.write_bytes(jpeg[:2] + b'\xff\xe1' + (len(xmp) + 2).to_bytes(2, 'big') + xmp + jpeg[2:])
    with Image.open(path) as image:
        assert image.format == 'JPEG'
        assert getattr(image, 'n_frames', 1) == 1
    assert view_thumbnails._render_thumbnail(key(path)) is None
    explicit = view_thumbnails.ThumbnailKey(str(path), key(path).version, 128, True, 75)
    assert view_thumbnails._render_thumbnail(explicit) is None


@pytest.mark.asyncio
async def test_revalidate_and_replace_cached_source(aiohttp_client, tmp_path, monkeypatch):
    path = image_file(tmp_path / 'image.jpg')
    cache = view_thumbnails.ViewThumbnails()
    render = view_thumbnails._render_thumbnail
    renders = []

    def counted(thumbnail_key):
        renders.append(thumbnail_key)
        return render(thumbnail_key)

    monkeypatch.setattr(view_thumbnails, '_render_thumbnail', counted)
    thread_ids = []
    original_stat = os.stat

    def recorded_stat(target, *args, **kwargs):
        if target == str(path):
            thread_ids.append(threading.get_ident())
        return original_stat(target, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', recorded_stat)

    async def get(request):
        try:
            version = key(path).version
        except FileNotFoundError:
            raise web.HTTPNotFound()
        return await cache.response(request, str(path), version, size=128, webp=False)

    app = web.Application()
    app.router.add_get('/view', get)
    client = await aiohttp_client(app)
    first = await client.get('/view')
    old = await first.read()
    assert first.status == 200
    assert first.headers['Cache-Control'] == 'private, no-cache'

    headers = {'If-None-Match': first.headers['ETag']}
    hit = await client.get('/view', headers=headers)
    assert hit.status == 304
    assert await hit.read() == b''
    assert len(renders) == 1
    assert thread_ids and all(thread_id != threading.get_ident() for thread_id in thread_ids)

    replacement = image_file(tmp_path / 'replacement.jpg', color='blue')
    os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
    replacement.replace(path)
    new = await client.get('/view', headers=headers)
    assert new.status == 200
    assert new.headers['ETag'] != first.headers['ETag']
    assert await new.read() != old
    assert len(renders) == 2

    path.unlink()
    assert (await client.get('/view', headers=headers)).status == 404


@pytest.mark.asyncio
async def test_coalesce_and_bound_work_even_if_a_waiter_cancels(tmp_path, monkeypatch):
    paths = [image_file(tmp_path / f'{i}.jpg') for i in range(4)]
    keys = [key(path) for path in paths]
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    renders = []

    def render(thumbnail_key):
        renders.append(thumbnail_key)
        loop.call_soon_threadsafe(started.set)
        if not release.wait(5):
            raise TimeoutError('thumbnail test did not release its worker')
        return b'preview', 'image/jpeg'

    monkeypatch.setattr(view_thumbnails, '_render_thumbnail', render)
    cache = view_thumbnails.ViewThumbnails(workers=1, max_pending=3)

    original = asyncio.create_task(cache._get(keys[0], lambda: True))
    try:
        await started.wait()
        duplicate = asyncio.create_task(cache._get(keys[0], lambda: True))
        queued = asyncio.create_task(cache._get(keys[1], lambda: True))
        abandoned = asyncio.create_task(cache._get(keys[2], lambda: False))
        await asyncio.sleep(0)
        original.cancel()
        with pytest.raises(asyncio.CancelledError):
            await original
        with pytest.raises(view_thumbnails.ThumbnailBusy):
            await cache._get(keys[3], lambda: True)
        assert renders == [keys[0]]
    finally:
        release.set()

    assert await duplicate == await queued == (b'preview', 'image/jpeg')
    assert await abandoned is None
    assert renders == keys[:2]
    assert not cache._inflight


@pytest.mark.asyncio
async def test_cache_bounds_and_failure_retry(tmp_path, monkeypatch):
    keys = [key(image_file(tmp_path / f'{i}.jpg')) for i in range(3)]
    values = iter([None, b'123', b'456', b'789', b'12'])
    renders = []

    def render(thumbnail_key):
        renders.append(thumbnail_key)
        data = next(values)
        return (data, 'image/jpeg') if data is not None else None

    monkeypatch.setattr(view_thumbnails, '_render_thumbnail', render)
    cache = view_thumbnails.ViewThumbnails(max_entries=2, max_bytes=5)
    assert await cache._get(keys[0], lambda: True) is None
    assert await cache._get(keys[0], lambda: True) == (b'123', 'image/jpeg')
    assert await cache._get(keys[1], lambda: True) == (b'456', 'image/jpeg')
    assert await cache._get(keys[2], lambda: True) == (b'789', 'image/jpeg')
    assert await cache._get(keys[0], lambda: True) == (b'12', 'image/jpeg')
    assert renders == [keys[0], keys[0], keys[1], keys[2], keys[0]]
    assert list(cache._cache) == [keys[2], keys[0]]
    assert cache._cache_bytes == 5
