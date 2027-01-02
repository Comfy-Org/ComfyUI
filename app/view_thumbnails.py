"""Small, revalidated image representations for the local /view route."""

import asyncio
import hashlib
import os
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO

from aiohttp import web
from PIL import Image, ImageOps


MIN_SIZE = 64
MAX_SIZE = 1024
MAX_DECODE_PIXELS = 40_000_000
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


class ThumbnailBusy(Exception):
    pass


@dataclass(frozen=True)
class SourceVersion:
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int

    @classmethod
    def from_stat(cls, stat):
        return cls(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@dataclass(frozen=True)
class ThumbnailKey:
    path: str
    version: SourceVersion
    size: int
    webp: bool
    quality: int | None = None

Thumbnail = tuple[bytes, str]
IsConnected = Callable[[], bool]


def _is_sdr_png(file):
    file.seek(0)
    header = file.read(25)
    if len(header) != 25 or header[24] == 16:
        return False

    file.seek(8)
    for _ in range(128):
        chunk = file.read(8)
        if len(chunk) != 8 or chunk[4:] == b'cICP':
            return False
        if chunk[4:] == b'IDAT':
            return True
        file.seek(int.from_bytes(chunk[:4], 'big') + 4, os.SEEK_CUR)
    return False


def _render_thumbnail(key: ThumbnailKey) -> Thumbnail | None:
    try:
        with open(key.path, 'rb') as file:
            if SourceVersion.from_stat(os.fstat(file.fileno())) != key.version:
                return None

            with Image.open(file, formats=['JPEG', 'PNG']) as image:
                if image.format == 'PNG' and not _is_sdr_png(file):
                    return None
                if image.format not in ('JPEG', 'PNG') or getattr(image, 'n_frames', 1) != 1:
                    return None
                if max(image.size) <= key.size and key.quality is None:
                    return None

                if image.format == 'JPEG':
                    # Pillow can expose an Ultra HDR gain-map JPEG as a single
                    # SDR frame. Preserve the original rather than discard the gain map.
                    if any(
                        segment == 'APP1' and (
                            b'hdrgm:Version' in content
                            or b'http://ns.adobe.com/hdr-gain-map/1.0/' in content
                        )
                        for segment, content in image.applist
                    ):
                        return None
                    image.draft(image.mode, (key.size, key.size))
                if image.width * image.height > MAX_DECODE_PIXELS:
                    return None

                profile = image.info.get('icc_profile')
                if image.mode == 'CMYK' or (profile and image.mode not in ('RGB', 'RGBA', 'P')):
                    return None
                has_alpha = 'A' in image.getbands() or 'transparency' in image.info
                ImageOps.exif_transpose(image, in_place=True)
                mode = 'RGBA' if has_alpha else 'RGB'
                format_name = 'webp' if key.webp or has_alpha else 'jpeg'
                quality = 85 if key.quality is None else key.quality
                if image.mode == mode:
                    data = _encode_thumbnail(image, key.size, format_name, quality, profile)
                else:
                    with image.convert(mode) as preview:
                        data = _encode_thumbnail(preview, key.size, format_name, quality, profile)

            if SourceVersion.from_stat(os.fstat(file.fileno())) == key.version:
                return data, f'image/{format_name}'
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None
    return None


def _encode_thumbnail(image, size, format_name, quality, profile):
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        image.save(buffer, format=format_name, quality=quality, icc_profile=profile)
        return buffer.getvalue()


class ViewThumbnails:
    """Coalesce equal requests and bound queued work and compressed cache size."""

    def __init__(self, *, workers=2, max_pending=128, max_entries=128, max_bytes=8 * 1024 * 1024):
        self._workers = asyncio.Semaphore(workers)
        self._max_pending = max_pending
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._cache: OrderedDict[ThumbnailKey, Thumbnail] = OrderedDict()
        self._inflight: dict[
            ThumbnailKey, tuple[asyncio.Task[Thumbnail | None], set[IsConnected]]
        ] = {}
        self._cache_bytes = 0

    async def response(self, request, path, version, *, size, webp, quality=None):
        key = ThumbnailKey(path, version, size, webp, quality)

        def is_connected():
            transport = request.transport
            return transport is not None and not transport.is_closing()

        try:
            thumbnail = await self._get(key, is_connected)
        except ThumbnailBusy:
            return web.Response(status=503, headers={'Cache-Control': 'no-store', 'Retry-After': '1'})

        if thumbnail is None:
            return None
        try:
            if SourceVersion.from_stat(await asyncio.to_thread(os.stat, path)) != version:
                return None
        except OSError:
            return None

        body, content_type = thumbnail
        etag = hashlib.blake2s(body).hexdigest()
        headers = {'ETag': f'"{etag}"', 'Cache-Control': 'private, no-cache', 'X-Content-Type-Options': 'nosniff'}
        if request.if_none_match and any(tag.value in (etag, '*') for tag in request.if_none_match):
            return web.Response(status=304, headers=headers)
        return web.Response(body=body, content_type=content_type, headers=headers)

    async def _get(self, key: ThumbnailKey, is_connected: IsConnected):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        inflight = self._inflight.get(key)
        if inflight is None:
            if len(self._inflight) >= self._max_pending:
                raise ThumbnailBusy()
            waiters: set[IsConnected] = set()
            task = asyncio.create_task(self._load(key, waiters))
            inflight = (task, waiters)
            self._inflight[key] = inflight

        task, waiters = inflight
        waiters.add(is_connected)
        try:
            return await asyncio.shield(task)
        finally:
            waiters.remove(is_connected)

    async def _load(self, key: ThumbnailKey, waiters: set[IsConnected]):
        try:
            async with self._workers:
                if not any(is_connected() for is_connected in waiters):
                    return None
                thumbnail = await asyncio.to_thread(_render_thumbnail, key)
            if thumbnail is not None and (size := len(thumbnail[0])) <= self._max_bytes:
                self._cache[key] = thumbnail
                self._cache_bytes += size
                while self._cache_bytes > self._max_bytes or len(self._cache) > self._max_entries:
                    _, evicted = self._cache.popitem(last=False)
                    self._cache_bytes -= len(evicted[0])
            return thumbnail
        finally:
            self._inflight.pop(key)
