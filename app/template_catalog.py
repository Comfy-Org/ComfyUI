"""Core workflow templates from the Comfy Content Catalog (CCC).

The server answers the CCC's own paths, so the frontend reads templates the same way on
Cloud and on local. Query mode (``GET /api/v1/catalog/templates``) is forwarded to the CCC
with the ComfyUI version added. The full list (``view=full``) and catalog media are served
from a disk cache, so the template dialog keeps working offline. When the server has no
list, the route answers 503 and the frontend loads the package's ``/templates/index.json``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, get_args
from urllib.parse import urlencode

import aiohttp
from aiohttp import web
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError, model_validator
from yarl import URL

import folder_paths
from app.comfy_api_env import catalog_base_url
from comfy.cli_args import args
from comfy_api import feature_flags
from comfyui_version import __version__

SURFACE = "local_templates"
QUERY_TIMEOUT = 4.0
REFRESH_TIMEOUT = 30.0
FULL_MAX_AGE = 300.0
REFRESH_MIN_INTERVAL = 10.0
MEDIA_CACHE_LIMIT = 1024 * 1024 * 1024
PREFETCH_CONCURRENCY = 4
DOWNLOAD_CONCURRENCY = 8
DOWNLOAD_CHUNK = 64 * 1024
MEDIA_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=QUERY_TIMEOUT, sock_read=30.0)
ABANDONED_AFTER = 600.0

Locale = Literal["en", "zh", "zh-TW", "ru", "ja", "ko", "fr", "es", "ar", "tr", "pt-BR", "fa", "he", "it"]
LOCALES = set(get_args(Locale))
USAGE_SOURCES = {"comfy-local", "comfy-desktop"}
FORWARDED_HEADERS = ("Content-Type", "ETag", "X-Catalog-Snapshot")

MEDIA_PATH = re.compile(r"^/api/v1/catalog/media/([A-Za-z0-9_-]{1,128})/([A-Za-z0-9_-]{1,128})$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
PLAIN_VERSION = re.compile(r"^(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})$")

SOURCE_HEADER = "X-Comfy-Template-Source"
FETCHED_AT_HEADER = "X-Comfy-Template-Fetched-At"


class CatalogError(Exception):
    pass


@dataclass
class ListMedia:
    graphs: dict[str, str] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    other: set[str] = field(default_factory=set)

    def all_paths(self) -> set[str]:
        return set(self.graphs) | set(self.inputs) | self.other


@dataclass
class FullList:
    locale: str
    body: bytes
    etag: str | None
    snapshot_id: str
    template_count: int
    media: ListMedia
    fetched_at: float
    checked_at: float = 0.0
    last_error: str | None = None

    @property
    def source(self) -> str:
        return "cache" if self.last_error else "catalog"


def media_key(path: str) -> str:
    match = MEDIA_PATH.match(path)
    if not match:
        raise CatalogError(f"not a catalog media path: {path}")
    return f"{match.group(1)}.{match.group(2)}"


MediaPath = Annotated[str, StringConstraints(pattern=MEDIA_PATH.pattern)]
Sha256 = Annotated[str, StringConstraints(pattern=SHA256.pattern)]


class _CatalogTemplate(BaseModel):
    name: str
    workflow_url: MediaPath = Field(alias="workflowUrl")
    workflow_sha256: Sha256 = Field(alias="workflowSha256")
    thumbnail_urls: list[MediaPath] = Field(alias="thumbnailUrls")
    input_urls: dict[str, MediaPath] = Field(alias="inputUrls")
    input_sha256: dict[str, Sha256] = Field(alias="inputSha256")

    @model_validator(mode="after")
    def _input_hashes_match_input_urls(self) -> "_CatalogTemplate":
        if set(self.input_urls) != set(self.input_sha256):
            raise ValueError("inputSha256 keys differ from inputUrls")
        return self


class _CatalogCategory(BaseModel):
    templates: list[_CatalogTemplate]


class _CatalogFullList(BaseModel):
    snapshot_id: str = Field(min_length=1)
    logo_urls: dict[str, MediaPath] = Field(alias="logoUrls")
    categories: list[_CatalogCategory]


class _FullListQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    surface: Literal["local_templates"]
    view: Literal["full"]
    locale: Locale = "en"


class _StoredList(BaseModel):
    catalog_url: str
    body: str
    etag: str | None
    fetched_at: float


class _MediaEntry(BaseModel):
    type: str
    size: int
    sha256: str
    used: float


_MediaIndex = TypeAdapter(dict[str, _MediaEntry])


def parse_full_list(body: bytes) -> tuple[str, int, ListMedia]:
    """Checks a ``view=full`` body and returns its snapshot id, template count and media."""
    try:
        parsed = _CatalogFullList.model_validate_json(body)
    except ValidationError as exc:
        raise CatalogError(f"the list does not match the catalog schema: {exc.error_count()} errors") from exc
    media = ListMedia()
    media.other.update(parsed.logo_urls.values())
    templates = [template for category in parsed.categories for template in category.templates]
    for template in templates:
        media.graphs[template.workflow_url] = template.workflow_sha256
        media.other.update(template.thumbnail_urls)
        for name, path in template.input_urls.items():
            media.inputs[path] = template.input_sha256[name]
    if not templates:
        raise CatalogError("the list has no templates")
    return parsed.snapshot_id, len(templates), media


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


@dataclass
class Forwarded:
    status: int
    body: bytes
    headers: dict[str, str]


@dataclass
class MediaFile:
    path: Path
    content_type: str


class TemplateCatalogService:
    def __init__(
        self,
        session: Callable[[], aiohttp.ClientSession | None],
        catalog_url: str,
        cache_dir: str | Path,
        comfyui_version: str,
        clock: Callable[[], float] = time.time,
        media_cache_limit: int = MEDIA_CACHE_LIMIT,
    ):
        self.session = session
        self.catalog_url = catalog_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.comfyui_version = comfyui_version
        self.clock = clock
        self.media_cache_limit = media_cache_limit
        self._lists: dict[str, FullList] = {}
        self._staged: dict[str, ListMedia] = {}
        self._cold_locks: dict[str, asyncio.Lock] = {}
        self._refreshes: dict[str, asyncio.Task] = {}
        self._downloads: dict[tuple[str, str | None], asyncio.Task] = {}
        self._background: set[asyncio.Task] = set()
        self._media_index: dict[str, _MediaEntry] = {}
        self._last_forced_refresh: float | None = None
        self._prefetch_slots = asyncio.Semaphore(PREFETCH_CONCURRENCY)
        self._download_slots = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)
        self._load_cache()

    @property
    def _lists_dir(self) -> Path:
        return self.cache_dir / "lists"

    @property
    def _media_dir(self) -> Path:
        return self.cache_dir / "media"

    @property
    def _media_index_path(self) -> Path:
        return self.cache_dir / "media.json"

    def _list_path(self, locale: str) -> Path:
        return self._lists_dir / f"{locale}__{self.comfyui_version}.json"

    def _load_cache(self) -> None:
        self._remove_abandoned_downloads()
        try:
            self._media_index = _MediaIndex.validate_json(self._media_index_path.read_bytes())
        except (OSError, ValidationError):
            self._media_index = {}
        if not self._lists_dir.is_dir():
            return
        suffix = f"__{self.comfyui_version}.json"
        for path in self._lists_dir.glob(f"*{suffix}"):
            try:
                stored = _StoredList.model_validate_json(path.read_bytes())
                if stored.catalog_url != self.catalog_url:
                    continue
                body = stored.body.encode("utf-8")
                snapshot_id, count, media = parse_full_list(body)
                entry = FullList(
                    locale=path.name[: -len(suffix)],
                    body=body,
                    etag=stored.etag,
                    snapshot_id=snapshot_id,
                    template_count=count,
                    media=media,
                    fetched_at=stored.fetched_at,
                )
            except (OSError, ValidationError, CatalogError) as exc:
                logging.warning("Ignoring template catalog cache %s: %s", path.name, exc)
                continue
            self._lists[entry.locale] = entry

    def _remove_abandoned_downloads(self) -> None:
        """Deletes temporary files no download has written to for ABANDONED_AFTER seconds."""
        cutoff = time.time() - ABANDONED_AFTER
        for directory in (self.cache_dir, self._lists_dir, self._media_dir):
            if not directory.is_dir():
                continue
            for tmp in directory.glob(".tmp-*"):
                try:
                    if tmp.stat().st_mtime < cutoff:
                        tmp.unlink()
                except OSError:
                    continue

    def _save_list(self, entry: FullList) -> None:
        stored = _StoredList(
            catalog_url=self.catalog_url, body=entry.body.decode("utf-8"), etag=entry.etag, fetched_at=entry.fetched_at
        )
        try:
            atomic_write(self._list_path(entry.locale), stored.model_dump_json().encode("utf-8"))
        except OSError as exc:
            logging.warning("Could not save the template catalog list for %s: %s", entry.locale, exc)

    def _save_media_index(self) -> None:
        try:
            atomic_write(self._media_index_path, _MediaIndex.dump_json(self._media_index))
        except OSError as exc:
            logging.warning("Could not save the template catalog media index: %s", exc)

    def cancel_tasks(self) -> None:
        for task in [*self._refreshes.values(), *self._downloads.values(), *self._background]:
            task.cancel()

    async def wait_idle(self) -> None:
        while True:
            pending = [*self._refreshes.values(), *self._downloads.values(), *self._background]
            if not pending:
                return
            await asyncio.gather(*pending, return_exceptions=True)

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _require_session(self) -> aiohttp.ClientSession:
        session = self.session()
        if session is None:
            raise CatalogError("the server has no HTTP client session yet")
        return session

    def _templates_url(self, query_string: str) -> URL:
        return URL(f"{self.catalog_url}/api/v1/catalog/templates?{query_string}", encoded=True)

    async def query(self, query_string: str, locale: str, if_none_match: str | None, usage_source: str) -> Forwarded | None:
        """Forwards one query-mode request. Returns None when the CCC cannot be reached."""
        version = urlencode({"comfyui_version": self.comfyui_version})
        headers = {"Comfy-Usage-Source": usage_source}
        if if_none_match:
            headers["If-None-Match"] = if_none_match
        try:
            async with self._require_session().get(
                self._templates_url(f"{query_string}&{version}"),
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=QUERY_TIMEOUT),
            ) as response:
                body = await response.read()
                forwarded = Forwarded(
                    response.status,
                    body,
                    {name: response.headers[name] for name in FORWARDED_HEADERS if name in response.headers},
                )
        except (aiohttp.ClientError, asyncio.TimeoutError, CatalogError) as exc:
            logging.warning("Template catalog query failed: %s", str(exc) or type(exc).__name__)
            return None
        if forwarded.status >= 500:
            logging.warning("Template catalog query answered %s", forwarded.status)
            return None
        if folder_paths.is_dangerous_content_type(forwarded.headers.get("Content-Type")):
            logging.warning("Template catalog query answered %s with %s", forwarded.status, forwarded.headers["Content-Type"])
            return None
        snapshot_id = forwarded.headers.get("X-Catalog-Snapshot")
        if forwarded.status == 200 and snapshot_id and locale in LOCALES:
            entry = self._lists.get(locale)
            if entry is None or entry.snapshot_id != snapshot_id:
                self._schedule_refresh(locale, usage_source)
        return forwarded

    async def _fetch_full(
        self, locale: str, etag: str | None, timeout: float, usage_source: str
    ) -> tuple[bytes, str | None] | None:
        """Returns None for a 304, or the new body and its ETag."""
        query = urlencode({"surface": SURFACE, "view": "full", "locale": locale, "comfyui_version": self.comfyui_version})
        headers = {"Comfy-Usage-Source": usage_source}
        if etag:
            headers["If-None-Match"] = etag
        async with self._require_session().get(
            self._templates_url(query), headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as response:
            if response.status == 304:
                return None
            if response.status != 200:
                raise CatalogError(f"catalog answered {response.status}")
            return await response.read(), response.headers.get("ETag")

    async def get_full(self, locale: str, usage_source: str) -> FullList | None:
        """The full list for a locale: the cache first, the CCC when nothing is cached."""
        entry = self._lists.get(locale)
        if entry is not None:
            if self.clock() - entry.checked_at >= FULL_MAX_AGE:
                self._schedule_refresh(locale, usage_source)
            return entry
        lock = self._cold_locks.setdefault(locale, asyncio.Lock())
        async with lock:
            entry = self._lists.get(locale)
            if entry is not None:
                return entry
            try:
                fetched = await self._fetch_full(locale, None, QUERY_TIMEOUT, usage_source)
                if fetched is None:
                    raise CatalogError("catalog answered 304 without an ETag")
                body, etag = fetched
                snapshot_id, count, media = parse_full_list(body)
            except (aiohttp.ClientError, asyncio.TimeoutError, CatalogError) as exc:
                logging.warning("Template catalog unavailable for %s: %s", locale, str(exc) or type(exc).__name__)
                return None
            now = self.clock()
            entry = FullList(locale, body, etag, snapshot_id, count, media, fetched_at=now, checked_at=now)
            self._lists[locale] = entry
            self._save_list(entry)
            self._spawn(self._prefetch_and_clean(entry.media))
            return entry

    def _schedule_refresh(self, locale: str, usage_source: str) -> asyncio.Task:
        task = self._refreshes.get(locale)
        if task is None or task.done():
            task = asyncio.create_task(self._refresh(locale, usage_source))
            self._refreshes[locale] = task
            task.add_done_callback(lambda t: self._refreshes.pop(locale, None) if self._refreshes.get(locale) is t else None)
        return task

    async def _refresh(self, locale: str, usage_source: str) -> None:
        entry = self._lists.get(locale)
        now = self.clock()
        if entry is not None:
            entry.checked_at = now
        try:
            fetched = await self._fetch_full(locale, entry.etag if entry else None, REFRESH_TIMEOUT, usage_source)
            if fetched is None:
                if entry is not None:
                    await self._store_graphs(entry.media.graphs)
                    entry.fetched_at = self.clock()
                    entry.last_error = None
                    self._save_list(entry)
                return
            body, etag = fetched
            snapshot_id, count, media = parse_full_list(body)
            self._staged[locale] = media
            await self._store_graphs(media.graphs)
        except (aiohttp.ClientError, asyncio.TimeoutError, CatalogError, OSError) as exc:
            message = str(exc) or type(exc).__name__
            if entry is not None:
                entry.last_error = message
            logging.info("Template catalog refresh failed for %s: %s", locale, message)
            return
        finally:
            self._staged.pop(locale, None)
        now = self.clock()
        replacement = FullList(locale, body, etag, snapshot_id, count, media, fetched_at=now, checked_at=now)
        self._lists[locale] = replacement
        self._save_list(replacement)
        self._cleanup()

    async def refresh(self, usage_source: str) -> bool:
        """Checks every cached list now. Returns False when called again within 10 seconds."""
        now = self.clock()
        if self._last_forced_refresh is not None and now - self._last_forced_refresh < REFRESH_MIN_INTERVAL:
            return False
        self._last_forced_refresh = now
        tasks = [self._schedule_refresh(locale, usage_source) for locale in list(self._lists)]
        await asyncio.gather(*tasks, return_exceptions=True)
        return True

    async def _store_graphs(self, graphs: dict[str, str]) -> None:
        """Downloads every graph that is not cached with its expected SHA-256. Raises when one cannot be stored."""
        async def store(path: str) -> None:
            async with self._prefetch_slots:
                status = await self._download(path, graphs[path])
            if status != 200:
                raise CatalogError(f"could not store template graph {path}: {status}")

        missing = [path for path, sha in graphs.items() if not self._is_cached(media_key(path), sha)]
        results = await asyncio.gather(*(store(path) for path in missing), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _prefetch_and_clean(self, media: ListMedia) -> None:
        try:
            await self._store_graphs(media.graphs)
        except (aiohttp.ClientError, asyncio.TimeoutError, CatalogError, OSError) as exc:
            logging.info("Could not prefetch every template graph: %s", exc)
        self._cleanup()

    def _referenced(self) -> ListMedia:
        merged = ListMedia()
        for media in [*(entry.media for entry in self._lists.values()), *self._staged.values()]:
            merged.graphs.update(media.graphs)
            merged.inputs.update(media.inputs)
            merged.other |= media.other
        return merged

    def _cleanup(self) -> None:
        keep = {media_key(path) for path in self._referenced().all_paths()}
        removed = [key for key in self._media_index if key not in keep]
        for key in removed:
            self._delete_media(key)
        if removed:
            self._save_media_index()
        if self._media_dir.is_dir():
            for path in self._media_dir.iterdir():
                if path.name not in self._media_index and not path.name.startswith(".tmp-"):
                    path.unlink(missing_ok=True)

    def _delete_media(self, key: str) -> None:
        self._media_index.pop(key, None)
        (self._media_dir / key).unlink(missing_ok=True)

    def _evictable(self) -> set[str]:
        graphs = {media_key(path) for path in self._referenced().graphs}
        return set(self._media_index) - graphs

    def _evict(self, keep: str) -> None:
        evictable = self._evictable()
        total = sum(info.size for key, info in self._media_index.items() if key in evictable)
        oldest_first = sorted(
            ((key, info) for key, info in self._media_index.items() if key in evictable and key != keep),
            key=lambda item: item[1].used,
        )
        for key, info in oldest_first:
            if total <= self.media_cache_limit:
                break
            total -= info.size
            self._delete_media(key)

    def _is_cached(self, key: str, sha256: str | None) -> bool:
        info = self._media_index.get(key)
        if info is None or (sha256 is not None and info.sha256 != sha256):
            return False
        return (self._media_dir / key).is_file()

    def _expected_sha256(self, path: str) -> str | None:
        referenced = self._referenced()
        return referenced.graphs.get(path) or referenced.inputs.get(path)

    async def _download(self, path: str, expected_sha256: str | None = None) -> int:
        """Downloads one media file into the cache. Returns 200, or the status to answer."""
        key = media_key(path)
        expected = expected_sha256 or self._expected_sha256(path)
        task_key = (key, expected)
        task = self._downloads.get(task_key)
        if task is None:
            task = asyncio.create_task(self._download_once(path, key, expected))
            self._downloads[task_key] = task
            task.add_done_callback(lambda _t: self._downloads.pop(task_key, None))
        status = await asyncio.shield(task)
        if status == 200 and not self._is_cached(key, expected):
            return 502
        return status

    async def _download_once(self, path: str, key: str, expected: str | None) -> int:
        try:
            self._media_dir.mkdir(parents=True, exist_ok=True)
            async with self._download_slots, self._require_session().get(
                f"{self.catalog_url}{path}", timeout=MEDIA_TIMEOUT
            ) as response:
                if response.status in (404, 410):
                    return response.status
                if response.status != 200:
                    logging.info("Template media %s: catalog answered %s", path, response.status)
                    return 502
                content_type = response.headers.get("Content-Type", "application/octet-stream")
                tmp, sha256, size = await _receive(response, self._media_dir, self.media_cache_limit)
        except (aiohttp.ClientError, asyncio.TimeoutError, CatalogError, OSError) as exc:
            logging.info("Could not download template media %s: %s", path, str(exc) or type(exc).__name__)
            return 502
        if expected is None:
            expected = self._expected_sha256(path)
        if expected is not None and sha256 != expected:
            os.remove(tmp)
            logging.warning("Template media %s does not match its SHA-256; not stored", path)
            return 502
        try:
            os.replace(tmp, self._media_dir / key)
        except OSError as exc:
            os.remove(tmp)
            logging.info("Could not store template media %s: %s", path, exc)
            return 502
        self._media_index[key] = _MediaEntry(type=content_type, size=size, sha256=sha256, used=self.clock())
        self._evict(keep=key)
        self._save_media_index()
        return 200

    async def get_media(self, path: str) -> MediaFile | int:
        """A catalog media file from the cache, downloaded on first use, or the status to answer."""
        key = media_key(path)
        if not self._is_cached(key, self._expected_sha256(path)):
            status = await self._download(path)
            if status != 200:
                return status
        info = self._media_index.get(key)
        if info is None:
            return 502
        info.used = self.clock()
        if key in self._evictable():
            self._save_media_index()
        return MediaFile(self._media_dir / key, info.type)

    def status(self) -> dict[str, Any]:
        return {
            "catalog_url": self.catalog_url,
            "comfyui_version": self.comfyui_version,
            "lists": [
                {
                    "locale": entry.locale,
                    "source": entry.source,
                    "etag": entry.etag,
                    "snapshot_id": entry.snapshot_id,
                    "templates": entry.template_count,
                    "fetched_at": entry.fetched_at,
                    "last_error": entry.last_error,
                }
                for entry in self._lists.values()
            ],
        }


async def _receive(response: aiohttp.ClientResponse, directory: Path, max_size: int) -> tuple[str, str, int]:
    """Streams a response body into a temporary file in directory. Returns its path, SHA-256 and size."""
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-")
    digest = hashlib.sha256()
    size = 0
    try:
        with os.fdopen(fd, "wb") as f:
            async for chunk in response.content.iter_chunked(DOWNLOAD_CHUNK):
                size += len(chunk)
                if size > max_size:
                    raise CatalogError(f"larger than the {max_size} byte media cache")
                digest.update(chunk)
                f.write(chunk)
    except BaseException:
        os.remove(tmp)
        raise
    return tmp, digest.hexdigest(), size


def _error(status: int, code: str, message: str) -> web.Response:
    return web.json_response({"code": code, "message": message}, status=status)


def _usage_source(request: web.Request) -> str:
    usage_source = request.headers.get("Comfy-Usage-Source")
    return usage_source if usage_source in USAGE_SOURCES else "comfy-local"


def _media_headers(content_type: str, sec_fetch_dest: str | None) -> dict[str, str]:
    """Headers for a cached media file, with the same XSS guard as ``/view`` for types a browser can execute."""
    headers = {"X-Content-Type-Options": "nosniff", "Content-Type": content_type}
    if not folder_paths.is_dangerous_content_type(content_type):
        headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return headers
    headers["Vary"] = "Sec-Fetch-Dest"
    headers["Cache-Control"] = "no-store"
    if not folder_paths.renders_safely_as_image(content_type, sec_fetch_dest):
        headers["Content-Type"] = "application/octet-stream"
        headers["Content-Disposition"] = "attachment"
    return headers


def _full_list_query(request: web.Request) -> _FullListQuery | None:
    query = request.query
    if len(query) != len(set(query)):
        return None
    try:
        return _FullListQuery.model_validate(dict(query))
    except ValidationError:
        return None


def register_routes(app: web.Application, service: TemplateCatalogService) -> None:
    async def get_templates(request: web.Request) -> web.Response:
        query = request.query
        if query.getall("surface", []) != [SURFACE]:
            return _error(400, "INVALID_REQUEST", f"surface must be {SURFACE}")
        if "comfyui_version" in query:
            return _error(400, "INVALID_REQUEST", "comfyui_version is set by the server")
        locale = query.get("locale", "en")

        if query.getall("view", []) == ["full"]:
            full_query = _full_list_query(request)
            if full_query is None:
                return _error(400, "INVALID_REQUEST", "view=full takes only surface and locale, once each")
            entry = await service.get_full(full_query.locale, _usage_source(request))
            if entry is None:
                return _error(503, "CATALOG_NOT_READY", "the catalog cannot be reached and nothing is cached")
            headers = {
                SOURCE_HEADER: entry.source,
                FETCHED_AT_HEADER: str(int(entry.fetched_at)),
                "X-Catalog-Snapshot": entry.snapshot_id,
                "Cache-Control": "no-store",
            }
            if entry.etag:
                headers["ETag"] = entry.etag
                if request.headers.get("If-None-Match") == entry.etag:
                    return web.Response(status=304, headers=headers)
            return web.Response(body=entry.body, content_type="application/json", headers=headers)

        forwarded = await service.query(
            request.rel_url.raw_query_string, locale, request.headers.get("If-None-Match"), _usage_source(request)
        )
        if forwarded is None:
            return _error(503, "CATALOG_NOT_READY", "the catalog cannot be reached")
        return web.Response(
            status=forwarded.status,
            body=forwarded.body,
            headers={**forwarded.headers, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    async def get_media(request: web.Request) -> web.StreamResponse:
        path = f"/api/v1/catalog/media/{request.match_info['uid']}/{request.match_info['version']}"
        if not MEDIA_PATH.match(path):
            return web.Response(status=404)
        found = await service.get_media(path)
        if isinstance(found, int):
            return web.Response(status=found)
        return web.FileResponse(found.path, headers=_media_headers(found.content_type, request.headers.get("Sec-Fetch-Dest")))

    async def get_status(request: web.Request) -> web.Response:
        return web.json_response(service.status())

    async def post_refresh(request: web.Request) -> web.Response:
        if not await service.refresh(_usage_source(request)):
            return _error(429, "REFRESH_TOO_SOON", "refreshed less than 10 seconds ago")
        return web.json_response(service.status())

    app.add_routes([
        web.get("/api/v1/catalog/templates", get_templates),
        web.get("/api/v1/catalog/media/{uid}/{version}", get_media),
        web.get("/api/templates/status", get_status),
        web.post("/api/templates/refresh", post_refresh),
    ])


def cache_directory(catalog_url: str) -> str:
    return os.path.join(folder_paths.base_path, "cache", "workflow_templates", URL(catalog_url).host)


def create_service(session: Callable[[], aiohttp.ClientSession | None]) -> TemplateCatalogService | None:
    """The service for ``--templates-source auto``, or None when templates come only from the package."""
    if args.templates_source != "auto":
        return None
    if args.offline:
        logging.info("Template catalog disabled by --offline; using the bundled templates.")
        return None
    if not PLAIN_VERSION.match(__version__):
        logging.warning("Template catalog disabled: %r is not a plain x.y.z ComfyUI version", __version__)
        return None
    catalog_url = catalog_base_url()
    return TemplateCatalogService(session, catalog_url, cache_directory(catalog_url), __version__)


class TemplateCatalogRoutes:
    def __init__(self, prompt_server):
        self.service = create_service(lambda: prompt_server.client_session)
        feature_flags.set_server_feature("template_catalog", self.service is not None)

    def add_routes(self, app: web.Application) -> None:
        if self.service is not None:
            register_routes(app, self.service)
