import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web

from app.template_catalog import (
    ABANDONED_AFTER,
    FETCHED_AT_HEADER,
    FULL_MAX_AGE,
    SOURCE_HEADER,
    ListMedia,
    TemplateCatalogRoutes,
    TemplateCatalogService,
    cache_directory,
    media_key,
    register_routes,
)
from app import comfy_api_env
from comfy_api import feature_flags

pytestmark = pytest.mark.asyncio

COMFYUI_VERSION = "0.46.0"
WORKFLOW = b'{"nodes": [], "links": []}'
THUMB = b"webp-bytes"
INPUT = b"png-bytes"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def media(label):
    return f"/api/v1/catalog/media/{label}/v1"


def template(name):
    return {
        "name": name,
        "title": name.title(),
        "description": "",
        "mediaType": "image",
        "mediaSubtype": "webp",
        "workflowUrl": media(f"{name}-w"),
        "workflowSha256": sha(WORKFLOW),
        "thumbnailUrls": [media(f"{name}-t")],
        "inputUrls": {f"{name}.png": media(f"{name}-i")},
        "inputSha256": {f"{name}.png": sha(INPUT)},
    }


class FakeCcc:
    """The CCC template endpoint and catalog media, as the Cloud TDD specifies them."""

    def __init__(self):
        self.templates = []
        self.snapshot = 0
        self.list_status = 200
        self.list_delay = 0.0
        self.media_status = 200
        self.media_type = "image/webp"
        self.media_delay = 0.0
        self.media_at_once = 0
        self.most_media_at_once = 0
        self.error_type = None
        self.full_list_override = None
        self.requests = []
        self.files = {}
        self.publish(template("flux_simple"), template("wan_video"))

    def publish(self, *templates):
        self.templates = list(templates)
        self.snapshot += 1
        for t in templates:
            self.files[t["workflowUrl"]] = WORKFLOW
            self.files[t["thumbnailUrls"][0]] = THUMB
            for path in t["inputUrls"].values():
                self.files[path] = INPUT

    def snapshot_id(self):
        return f"snap-{self.snapshot}"

    def app(self):
        app = web.Application()
        app.router.add_get("/api/v1/catalog/templates", self.get_templates)
        app.router.add_get("/api/v1/catalog/media/{uid}/{version}", self.get_media)
        return app

    async def get_templates(self, request):
        self.requests.append(SimpleNamespace(
            kind="list",
            query=list(request.query.items()),
            headers=request.headers,
        ))
        await asyncio.sleep(self.list_delay)
        if self.list_status != 200:
            return web.Response(status=self.list_status, content_type=self.error_type)
        if request.query.get("view") == "full":
            body = {
                "snapshot_id": self.snapshot_id(),
                "logoUrls": {},
                "categories": [{"moduleName": "default", "title": "Image", "templates": self.templates}],
            }
        else:
            item = {**self.templates[0], "category": {"key": "image", "title": "Image"}}
            body = {"snapshot_id": self.snapshot_id(), "total": 1, "items": [item]}
        if request.query.get("view") == "full" and self.full_list_override is not None:
            body = self.full_list_override(body)
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        etag = f'W/"{sha(raw)[:16]}"'
        headers = {"ETag": etag, "X-Catalog-Snapshot": self.snapshot_id()}
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers=headers)
        return web.Response(body=raw, content_type="application/json", headers=headers)

    async def get_media(self, request):
        self.requests.append(SimpleNamespace(kind="media", query=request.path, headers=request.headers))
        self.media_at_once += 1
        self.most_media_at_once = max(self.most_media_at_once, self.media_at_once)
        try:
            await asyncio.sleep(self.media_delay)
        finally:
            self.media_at_once -= 1
        if self.media_status != 200:
            return web.Response(status=self.media_status)
        if request.path not in self.files:
            return web.Response(status=404)
        return web.Response(body=self.files[request.path], content_type=self.media_type)

    def lists(self, view=None):
        found = [r for r in self.requests if r.kind == "list"]
        if view is not None:
            found = [r for r in found if dict(r.query).get("view") == view]
        return found

    def media_requests(self):
        return [r.query for r in self.requests if r.kind == "media"]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def fake_ccc():
    return FakeCcc()


@pytest.fixture
def clock():
    return Clock()


@pytest_asyncio.fixture
async def ccc_server(aiohttp_server, fake_ccc):
    return await aiohttp_server(fake_ccc.app())


@pytest_asyncio.fixture
async def session():
    async with aiohttp.ClientSession() as client_session:
        yield client_session


@pytest_asyncio.fixture
async def make(ccc_server, tmp_path, clock, aiohttp_client, session):
    services = []

    async def build(version=COMFYUI_VERSION, **options):
        service = TemplateCatalogService(
            lambda: session, str(ccc_server.make_url("")), tmp_path / "cache", version, clock=clock, **options
        )
        services.append(service)
        app = web.Application()
        register_routes(app, service)
        return service, await aiohttp_client(app)

    yield build
    for service in services:
        service.cancel_tasks()


FULL = "/api/v1/catalog/templates?surface=local_templates&view=full&locale="


def names(body):
    return [t["name"] for c in body["categories"] for t in c["templates"]]


async def full_names(client, locale="en"):
    return names(await (await client.get(FULL + locale)).json())


async def test_query_is_forwarded_with_only_the_version_added(make, fake_ccc):
    service, client = await make()
    query = "surface=local_templates&locale=ja&q=flux%20dev&model=a&model=b&distribution=desktop&distribution=windows&sort=popular"

    response = await client.get(f"/api/v1/catalog/templates?{query}", headers={"Comfy-Usage-Source": "comfy-desktop"})
    await service.wait_idle()

    assert response.status == 200
    assert (await response.json())["items"][0]["name"] == "flux_simple"
    assert response.headers["X-Catalog-Snapshot"] == fake_ccc.snapshot_id()
    assert response.headers["Cache-Control"] == "no-store"
    forwarded = fake_ccc.lists()[0]
    assert forwarded.query == [
        ("surface", "local_templates"),
        ("locale", "ja"),
        ("q", "flux dev"),
        ("model", "a"),
        ("model", "b"),
        ("distribution", "desktop"),
        ("distribution", "windows"),
        ("sort", "popular"),
        ("comfyui_version", COMFYUI_VERSION),
    ]
    assert forwarded.headers["Comfy-Usage-Source"] == "comfy-desktop"


async def test_query_results_are_not_cached(make, fake_ccc):
    service, client = await make()
    query = "/api/v1/catalog/templates?surface=local_templates&locale=en"

    await client.get(query)
    await client.get(query)
    await service.wait_idle()

    assert len([r for r in fake_ccc.lists() if dict(r.query).get("view") != "full"]) == 2


async def test_unknown_usage_source_is_sent_as_comfy_local(make, fake_ccc):
    _, client = await make()

    await client.get("/api/v1/catalog/templates?surface=local_templates", headers={"Comfy-Usage-Source": "something"})

    assert fake_ccc.lists()[0].headers["Comfy-Usage-Source"] == "comfy-local"


@pytest.mark.parametrize("query", [
    "locale=en",
    "surface=cloud_templates",
    "surface=local_templates&surface=local_templates",
    "surface=local_templates&comfyui_version=0.1.0",
    "surface=local_templates&view=full&locale=xx",
    "surface=local_templates&view=full&locale=../x",
    "surface=local_templates&view=full&q=flux",
    "surface=local_templates&view=full&locale=en&locale=ja",
])
async def test_bad_requests_answer_400_without_calling_the_catalog(make, fake_ccc, query):
    _, client = await make()

    response = await client.get(f"/api/v1/catalog/templates?{query}")

    assert response.status == 400
    assert (await response.json())["code"] == "INVALID_REQUEST"
    assert fake_ccc.requests == []


async def test_catalog_errors_in_query_mode_are_passed_through(make, fake_ccc):
    fake_ccc.list_status = 429
    _, client = await make()

    response = await client.get("/api/v1/catalog/templates?surface=local_templates&q=x")

    assert response.status == 429


@pytest.mark.parametrize("status", [500, 503])
async def test_query_answers_503_when_the_catalog_fails(make, fake_ccc, status):
    fake_ccc.list_status = status
    _, client = await make()

    response = await client.get("/api/v1/catalog/templates?surface=local_templates")

    assert response.status == 503
    assert (await response.json())["code"] == "CATALOG_NOT_READY"


async def test_query_answers_503_when_the_catalog_is_unreachable(tmp_path, aiohttp_client, unused_tcp_port, session):
    service = TemplateCatalogService(lambda: session, f"http://127.0.0.1:{unused_tcp_port}", tmp_path, COMFYUI_VERSION)
    app = web.Application()
    register_routes(app, service)
    client = await aiohttp_client(app)

    query = await client.get("/api/v1/catalog/templates?surface=local_templates")
    full = await client.get(FULL + "en")
    media_response = await client.get(media("x"))

    assert (query.status, full.status, media_response.status) == (503, 503, 502)
    service.cancel_tasks()


async def test_query_with_a_new_snapshot_refreshes_the_full_list(make, fake_ccc):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    fake_ccc.publish(template("flux_simple"), template("new_one"))

    await client.get("/api/v1/catalog/templates?surface=local_templates&locale=en")
    await service.wait_idle()

    assert len(fake_ccc.lists("full")) == 2
    assert await full_names(client) == ["flux_simple", "new_one"]


async def test_query_with_the_cached_snapshot_does_not_refresh(make, fake_ccc):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()

    await client.get("/api/v1/catalog/templates?surface=local_templates&locale=en")
    await service.wait_idle()

    assert len(fake_ccc.lists("full")) == 1


async def test_no_catalog_call_before_the_frontend_asks(make, fake_ccc):
    await make()

    assert fake_ccc.requests == []


async def test_full_list_is_fetched_once_and_served_from_cache(make, fake_ccc):
    service, client = await make()

    first = await client.get(FULL + "ja")
    second = await client.get(FULL + "ja")
    await service.wait_idle()

    assert first.status == second.status == 200
    assert first.headers[SOURCE_HEADER] == "catalog"
    assert first.headers[FETCHED_AT_HEADER] == "1000"
    assert names(await second.json()) == ["flux_simple", "wan_video"]
    request = fake_ccc.lists("full")[0]
    assert dict(request.query) == {
        "surface": "local_templates",
        "view": "full",
        "locale": "ja",
        "comfyui_version": COMFYUI_VERSION,
    }
    assert len(fake_ccc.lists("full")) == 1


async def test_full_list_prefetches_every_graph(make, fake_ccc):
    service, client = await make()

    await client.get(FULL + "en")
    await service.wait_idle()

    assert sorted(fake_ccc.media_requests()) == [media("flux_simple-w"), media("wan_video-w")]


async def test_stale_full_list_is_revalidated_in_the_background(make, fake_ccc, clock):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()

    clock.now += FULL_MAX_AGE - 1
    await client.get(FULL + "en")
    await service.wait_idle()
    clock.now += 1
    await client.get(FULL + "en")
    await service.wait_idle()
    response = await client.get(FULL + "en")

    assert len(fake_ccc.lists("full")) == 2
    assert fake_ccc.lists("full")[-1].headers["If-None-Match"].startswith('W/"')
    assert response.headers[FETCHED_AT_HEADER] == str(int(clock.now))


async def test_a_much_shorter_list_replaces_the_cache(make, fake_ccc, clock):
    fake_ccc.publish(*[template(f"t{n}") for n in range(6)])
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    fake_ccc.publish(template("t0"))

    clock.now += FULL_MAX_AGE
    await client.get(FULL + "en")
    await service.wait_idle()

    assert await full_names(client) == ["t0"]


@pytest.mark.parametrize("change", ["empty", "503", "500", "bad_hash"])
async def test_a_bad_answer_keeps_the_cache(make, fake_ccc, clock, change):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    if change == "empty":
        fake_ccc.publish()
    elif change == "bad_hash":
        broken = template("broken")
        fake_ccc.publish(template("flux_simple"), broken)
        fake_ccc.files[broken["workflowUrl"]] = b"tampered"
    else:
        fake_ccc.list_status = int(change)

    clock.now += FULL_MAX_AGE
    stale = await client.get(FULL + "en")
    await service.wait_idle()
    response = await client.get(FULL + "en")

    assert stale.headers[SOURCE_HEADER] == "catalog"
    assert response.headers[SOURCE_HEADER] == "cache"
    assert names(await response.json()) == ["flux_simple", "wan_video"]


async def test_full_list_answers_503_without_cache_or_catalog(make, fake_ccc):
    fake_ccc.list_status = 503
    _, client = await make()

    assert (await client.get(FULL + "en")).status == 503


async def test_empty_first_list_answers_503(make, fake_ccc):
    fake_ccc.publish()
    _, client = await make()

    assert (await client.get(FULL + "en")).status == 503


async def test_cached_list_is_served_while_the_catalog_is_down(make, fake_ccc, clock):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    service.cancel_tasks()
    fake_ccc.list_status = 500

    restarted, client = await make()
    response = await client.get(FULL + "en")

    assert response.status == 200
    assert names(await response.json()) == ["flux_simple", "wan_video"]


async def test_cold_fetch_times_out_after_four_seconds(make, fake_ccc, monkeypatch):
    monkeypatch.setattr("app.template_catalog.QUERY_TIMEOUT", 0.05)
    fake_ccc.list_delay = 1.0
    _, client = await make()

    assert (await client.get(FULL + "en")).status == 503


async def test_cache_is_per_comfyui_version(make, fake_ccc):
    service, client = await make(version="0.46.0")
    await client.get(FULL + "en")
    await service.wait_idle()
    service.cancel_tasks()

    upgraded, client = await make(version="0.47.0")
    await client.get(FULL + "en")

    versions = [dict(r.query)["comfyui_version"] for r in fake_ccc.lists("full")]
    assert versions == ["0.46.0", "0.47.0"]
    assert (upgraded.cache_dir / "lists" / "en__0.46.0.json").is_file()


async def test_media_is_downloaded_once_then_served_from_cache(make, fake_ccc):
    service, client = await make()
    path = media("flux_simple-t")

    first = await client.get(path)
    second = await client.get(path, headers={"If-None-Match": first.headers["ETag"]})
    third = await client.get(path)

    assert first.status == 200
    assert await first.read() == THUMB
    assert first.headers["Content-Type"] == "image/webp"
    assert first.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    assert second.status == 304
    assert await third.read() == THUMB
    assert fake_ccc.media_requests() == [path]


async def test_media_miss_answers_404_when_the_catalog_does(make, fake_ccc):
    _, client = await make()

    assert (await client.get(media("missing"))).status == 404


async def test_media_miss_answers_410_when_the_catalog_does(make, fake_ccc):
    fake_ccc.media_status = 410
    _, client = await make()

    assert (await client.get(media("flux_simple-t"))).status == 410


async def test_media_miss_answers_502_when_the_catalog_fails(make, fake_ccc):
    fake_ccc.media_status = 500
    _, client = await make()

    assert (await client.get(media("flux_simple-t"))).status == 502


@pytest.mark.parametrize("path", [
    "/api/v1/catalog/media/a/b/c",
    "/api/v1/catalog/media/..%2F..%2Fx/v1",
    "/api/v1/catalog/media/a.b/v1",
])
async def test_malformed_media_paths_are_refused(make, fake_ccc, path):
    _, client = await make()

    assert (await client.get(path)).status == 404
    assert fake_ccc.media_requests() == []


async def test_input_with_a_wrong_hash_is_not_stored(make, fake_ccc, tmp_path):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    path = media("flux_simple-i")
    fake_ccc.files[path] = b"tampered"

    response = await client.get(path)

    assert response.status == 502
    assert not any(p.name.startswith("flux_simple-i") for p in (tmp_path / "cache" / "media").iterdir())


async def test_media_no_longer_listed_is_deleted(make, fake_ccc, clock, tmp_path):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    await client.get(media("wan_video-t"))
    fake_ccc.publish(template("flux_simple"))

    clock.now += FULL_MAX_AGE
    await client.get(FULL + "en")
    await service.wait_idle()

    stored = sorted(p.name for p in (tmp_path / "cache" / "media").iterdir())
    assert stored == ["flux_simple-w.v1"]


async def test_inputs_beyond_the_limit_drop_the_least_recently_used(make, fake_ccc, clock, tmp_path):
    service, client = await make(media_cache_limit=len(INPUT) * 2)
    await client.get(FULL + "en")
    await service.wait_idle()
    fake_ccc.publish(template("a"), template("b"), template("c"))
    clock.now += FULL_MAX_AGE
    await client.get(FULL + "en")
    await service.wait_idle()

    for name in ("a", "b", "c"):
        clock.now += 1
        await client.get(media(f"{name}-i"))

    stored = {p.name for p in (tmp_path / "cache" / "media").iterdir()}
    assert "a-i.v1" not in stored
    assert {"b-i.v1", "c-i.v1"} <= stored


async def test_refresh_is_limited_to_once_per_ten_seconds(make, fake_ccc, clock):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()

    first = await client.post("/api/templates/refresh")
    second = await client.post("/api/templates/refresh")
    clock.now += 10
    third = await client.post("/api/templates/refresh")

    assert (first.status, second.status, third.status) == (200, 429, 200)
    assert len(fake_ccc.lists("full")) == 3


async def test_status_reports_each_list(make, fake_ccc):
    service, client = await make()
    await client.get(FULL + "en")

    status = await (await client.get("/api/templates/status")).json()

    assert status["comfyui_version"] == COMFYUI_VERSION
    assert status["lists"][0]["locale"] == "en"
    assert status["lists"][0]["snapshot_id"] == fake_ccc.snapshot_id()
    assert status["lists"][0]["templates"] == 2


@pytest.mark.parametrize("source,offline,version,enabled", [
    ("bundled", False, "0.46.0", False),
    ("auto", True, "0.46.0", False),
    ("auto", False, "0.46.0-rc1", False),
    ("auto", False, "0.46.0", True),
])
async def test_routes_follow_the_arguments(tmp_path, monkeypatch, source, offline, version, enabled):
    monkeypatch.setattr(feature_flags, "SERVER_FEATURE_FLAGS", dict(feature_flags.SERVER_FEATURE_FLAGS))
    monkeypatch.setattr("app.template_catalog.args", SimpleNamespace(templates_source=source, offline=offline, comfy_api_base=""))
    monkeypatch.setattr("app.template_catalog.__version__", version)
    monkeypatch.setattr("app.template_catalog.folder_paths.base_path", str(tmp_path))
    app = web.Application()

    TemplateCatalogRoutes(SimpleNamespace(client_session=None)).add_routes(app)

    assert feature_flags.get_server_features()["template_catalog"] is enabled
    assert any(route.resource.canonical == "/api/v1/catalog/templates" for route in app.router.routes()) is enabled


async def test_desktop_usage_source_reaches_the_full_list_fetch(make, fake_ccc):
    _, client = await make()

    await client.get(FULL + "en", headers={"Comfy-Usage-Source": "comfy-desktop"})

    assert fake_ccc.lists()[0].headers["Comfy-Usage-Source"] == "comfy-desktop"


@pytest.mark.parametrize("base,catalog_url", [
    ("", "https://cloud.comfy.org"),
    ("https://api.comfy.org", "https://cloud.comfy.org"),
    ("https://stagingapi.comfy.org", "https://stagingcloud.comfy.org"),
    ("https://pr-7.testenvs.comfy.org", "https://stagingcloud.comfy.org"),
])
async def test_catalog_url_follows_the_api_tier(monkeypatch, base, catalog_url):
    monkeypatch.setattr(comfy_api_env.args, "comfy_api_base", base)

    assert comfy_api_env.catalog_base_url() == catalog_url


async def test_query_answer_a_browser_could_run_is_not_forwarded(make, fake_ccc):
    fake_ccc.list_status = 404
    fake_ccc.error_type = "text/html"
    _, client = await make()

    response = await client.get("/api/v1/catalog/templates?surface=local_templates")

    assert response.status == 503


async def test_forwarded_query_answer_is_not_sniffed(make, fake_ccc):
    _, client = await make()

    response = await client.get("/api/v1/catalog/templates?surface=local_templates")

    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("media_type,dest,content_type,disposition,cache_control", [
    ("image/webp", None, "image/webp", None, "public, max-age=31536000, immutable"),
    ("image/svg+xml", "image", "image/svg+xml", None, "no-store"),
    ("image/svg+xml", "document", "application/octet-stream", "attachment", "no-store"),
    ("text/html", "image", "application/octet-stream", "attachment", "no-store"),
])
async def test_media_a_browser_could_run_is_guarded_like_view(
    make, fake_ccc, media_type, dest, content_type, disposition, cache_control
):
    fake_ccc.media_type = media_type
    fake_ccc.files[media("logo")] = THUMB
    _, client = await make()
    headers = {"Sec-Fetch-Dest": dest} if dest else {}

    response = await client.get(media("logo"), headers=headers)

    assert response.status == 200
    assert response.headers["Content-Type"] == content_type
    assert response.headers.get("Content-Disposition") == disposition
    assert response.headers["Cache-Control"] == cache_control
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def with_first_template(**changes):
    def change(body):
        body["categories"][0]["templates"][0] = {**body["categories"][0]["templates"][0], **changes}
        return body
    return change


@pytest.mark.parametrize("name,override", [
    ("not JSON", lambda body: b"<html>"),
    ("no snapshot_id", lambda body: {**body, "snapshot_id": ""}),
    ("no logoUrls", lambda body: {k: v for k, v in body.items() if k != "logoUrls"}),
    ("a graph outside catalog media", with_first_template(workflowUrl="/templates/x.json")),
    ("a media path that leaves the cache", with_first_template(workflowUrl="/api/v1/catalog/media/../x")),
    ("an upper-case SHA-256", with_first_template(workflowSha256=sha(WORKFLOW).upper())),
    ("input hashes for other files", with_first_template(inputSha256={"other.png": sha(INPUT)})),
    ("no templates", lambda body: {**body, "categories": []}),
])
async def test_full_list_outside_the_catalog_schema_is_refused(make, fake_ccc, name, override):
    fake_ccc.full_list_override = override
    _, client = await make()

    response = await client.get(FULL + "en")

    assert response.status == 503


async def test_media_keys_do_not_collide():
    assert media_key("/api/v1/catalog/media/a__b/c") != media_key("/api/v1/catalog/media/a/b__c")


async def test_a_list_from_another_catalog_is_not_used(make, fake_ccc, session):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()

    other = TemplateCatalogService(lambda: session, "https://other.example", service.cache_dir, COMFYUI_VERSION)

    assert other.status()["lists"] == []


async def test_a_graph_cached_with_other_bytes_is_downloaded_again(make, fake_ccc, tmp_path):
    graph = template("flux_simple")["workflowUrl"]
    fake_ccc.files[graph] = b"tampered"
    service, client = await make()
    await client.get(graph)
    fake_ccc.files[graph] = WORKFLOW

    await client.get(FULL + "en")
    await service.wait_idle()

    assert (tmp_path / "cache" / "media" / "flux_simple-w.v1").read_bytes() == WORKFLOW


async def test_a_check_that_answers_304_restores_a_missing_graph(make, fake_ccc, clock, tmp_path):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    graph_file = tmp_path / "cache" / "media" / "flux_simple-w.v1"
    graph_file.unlink()

    clock.now += FULL_MAX_AGE
    await client.get(FULL + "en")
    await service.wait_idle()

    assert graph_file.read_bytes() == WORKFLOW


async def test_full_list_answers_304_to_its_etag_and_names_its_snapshot(make, fake_ccc):
    _, client = await make()
    first = await client.get(FULL + "en")

    again = await client.get(FULL + "en", headers={"If-None-Match": first.headers["ETag"]})

    assert first.headers["X-Catalog-Snapshot"] == fake_ccc.snapshot_id()
    assert again.status == 304


async def test_a_file_larger_than_the_whole_cache_is_refused_while_streaming(make, fake_ccc, tmp_path):
    _, client = await make(media_cache_limit=len(INPUT) - 1)

    response = await client.get(media("flux_simple-i"))

    assert response.status == 502
    assert list((tmp_path / "cache" / "media").iterdir()) == []


async def test_downloads_abandoned_by_a_stopped_server_are_removed_on_start(make, fake_ccc, tmp_path):
    media_dir = tmp_path / "cache" / "media"
    media_dir.mkdir(parents=True)
    abandoned = [media_dir / ".tmp-abandoned", tmp_path / "cache" / ".tmp-index"]
    for path in abandoned:
        path.write_bytes(b"partial")
        stale = time.time() - ABANDONED_AFTER - 1
        os.utime(path, (stale, stale))
    active = media_dir / ".tmp-active"
    active.write_bytes(b"partial")

    await make()

    assert not any(path.exists() for path in abandoned)
    assert active.read_bytes() == b"partial"


async def test_a_download_started_before_its_list_is_checked_against_the_list(make, fake_ccc, tmp_path):
    fake_ccc.media_delay = 0.05
    graph = media("flux_simple-w")
    fake_ccc.files[graph] = b"tampered"
    service, _ = await make()

    download = asyncio.create_task(service._download(graph))
    await asyncio.sleep(0.01)
    service._staged["en"] = ListMedia(graphs={graph: sha(WORKFLOW)})

    assert await download == 502
    assert list((tmp_path / "cache" / "media").iterdir()) == []


async def test_callers_expecting_different_bytes_do_not_share_a_download(make, fake_ccc):
    service, _ = await make()
    path = media("flux_simple-i")
    fake_ccc.files[path] = WORKFLOW

    results = await asyncio.gather(service._download(path, sha(INPUT)), service._download(path, sha(WORKFLOW)))

    assert results == [502, 200]


async def test_media_downloads_run_at_most_eight_at_a_time(make, fake_ccc):
    fake_ccc.media_delay = 0.05
    paths = [media(f"t{n}") for n in range(12)]
    for path in paths:
        fake_ccc.files[path] = THUMB
    _, client = await make()

    responses = await asyncio.gather(*(client.get(path) for path in paths))

    assert [r.status for r in responses] == [200] * 12
    assert fake_ccc.most_media_at_once == 8


async def test_each_catalog_origin_has_its_own_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("app.template_catalog.folder_paths.base_path", str(tmp_path))

    production = Path(cache_directory("https://cloud.comfy.org"))
    staging = Path(cache_directory("https://stagingcloud.comfy.org"))

    assert production != staging
    assert {production.parent, staging.parent} == {tmp_path / "cache" / "workflow_templates"}


async def test_media_downloaded_before_any_list_counts_toward_the_limit(make, fake_ccc, clock, tmp_path):
    _, client = await make(media_cache_limit=len(INPUT))

    await client.get(media("flux_simple-i"))
    clock.now += 1
    await client.get(media("wan_video-i"))

    assert {p.name for p in (tmp_path / "cache" / "media").iterdir()} == {"wan_video-i.v1"}


async def test_an_unwritable_cache_still_serves_the_list(make, fake_ccc, monkeypatch):
    def fail(path, data):
        raise OSError("read-only")

    monkeypatch.setattr("app.template_catalog.atomic_write", fail)
    _, client = await make()

    response = await client.get(FULL + "en")

    assert response.status == 200
    assert names(await response.json()) == ["flux_simple", "wan_video"]


async def test_cleanup_keeps_the_graphs_of_a_refresh_in_progress(make, fake_ccc, tmp_path):
    service, client = await make()
    await client.get(FULL + "en")
    await service.wait_idle()
    fake_ccc.files[media("extra-w")] = WORKFLOW
    await client.get(media("extra-w"))
    staged = ListMedia(graphs={media("extra-w"): sha(WORKFLOW)})

    service._staged["ja"] = staged
    service._cleanup()

    assert (tmp_path / "cache" / "media" / "extra-w.v1").is_file()
