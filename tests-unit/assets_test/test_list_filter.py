from __future__ import annotations

import urllib.parse
from datetime import datetime, timedelta

import pytest
from sqlalchemy import event

from . import helpers
from .helpers import (
    RouteDatabase,
    RecordSeed,
    error_body as _error_body,
    asset_list_body as _asset_list_body,
    seed_record as _seed_record,
    request_assets as _request_assets,
)
from app.assets.database.queries.records import (
    create_content,
    create_record,
    mark_content_missing,
)
from app.assets.services.cursor import encode_cursor
from app.assets.services.media_kind import with_media_kind
from comfy_api.feature_flags import SERVER_FEATURE_FLAGS

autoclean_unit_test_assets = helpers.autoclean_unit_test_assets
route_database = helpers.route_database
sortable_record_ids = helpers.sortable_record_ids


def test_record_list_filters_record_tags(http, api_base, asset_factory, make_asset_bytes):
    record = asset_factory("filtered.png", ["output", "unit-tests", "chosen"], {}, make_asset_bytes("filtered"))

    response = http.get(f"{api_base}/api/assets", params={"include_tags": "chosen"})

    assert response.status_code == 200
    assert [asset["id"] for asset in response.json()["assets"]] == [record["id"]]


def test_record_list_rejects_metadata_filter(http, api_base):
    response = http.get(
        f"{api_base}/api/assets", params={"metadata_filter": '{"k":"v"}'}
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "code": "UNSUPPORTED_PARAM",
            "message": "metadata_filter is no longer supported",
            "details": {},
        }
    }


@pytest.mark.asyncio
async def test_tags_any_is_accepted(route_database: RouteDatabase) -> None:
    _, session = route_database
    _seed_record(session, RecordSeed("any.png", ("a",)))
    session.commit()

    response = await _request_assets("tags_any=a")

    assert response.status == 200


@pytest.mark.asyncio
async def test_tags_any_matches_any_requested_tag(route_database: RouteDatabase) -> None:
    _, session = route_database
    a_record = _seed_record(session, RecordSeed("a.png", ("a",)))
    b_record = _seed_record(session, RecordSeed("b.png", ("b",)))
    _seed_record(session, RecordSeed("neither.png", ("c",)))
    session.commit()

    response = await _request_assets("tags_any=a,b")

    body = _asset_list_body(response)
    assert {asset["id"] for asset in body["assets"]} == {a_record.id, b_record.id}


@pytest.mark.parametrize(("tag_count", "expected_status"), ((100, 200), (101, 400)))
@pytest.mark.asyncio
async def test_tags_any_enforces_the_shared_tag_cap(
    route_database: RouteDatabase,
    tag_count: int,
    expected_status: int,
) -> None:
    del route_database
    tags = ",".join(f"tag-{index}" for index in range(tag_count))

    response = await _request_assets(urllib.parse.urlencode({"tags_any": tags}))

    assert response.status == expected_status
    if expected_status == 400:
        assert _error_body(response)["error"]["code"] == "INVALID_TAG_FILTER"


@pytest.mark.asyncio
async def test_name_contains_filters_records(route_database: RouteDatabase) -> None:
    _, session = route_database
    match = _seed_record(session, RecordSeed("alpha.png"))
    _seed_record(session, RecordSeed("beta.png"))
    session.commit()

    response = await _request_assets("name_contains=lph")

    body = _asset_list_body(response)
    assert [asset["id"] for asset in body["assets"]] == [match.id]


@pytest.mark.asyncio
async def test_offset_skips_records(route_database: RouteDatabase) -> None:
    _, session = route_database
    _seed_record(session, RecordSeed("a.png", ("offset-case",)))
    second = _seed_record(session, RecordSeed("b.png", ("offset-case",)))
    session.commit()

    response = await _request_assets(
        "tags_all=offset-case&sort=name&order=asc&offset=1&limit=1"
    )

    body = _asset_list_body(response)
    assert [asset["id"] for asset in body["assets"]] == [second.id]


@pytest.mark.asyncio
async def test_default_order_is_newest_first(route_database: RouteDatabase) -> None:
    _, session = route_database
    older = _seed_record(session, RecordSeed("older.png"))
    newer = _seed_record(session, RecordSeed("newer.png"))
    older.created_at = datetime(2026, 1, 1)
    newer.created_at = datetime(2026, 1, 2)
    session.commit()

    response = await _request_assets()

    body = _asset_list_body(response)
    assert [asset["id"] for asset in body["assets"]] == [newer.id, older.id]


@pytest.mark.parametrize(
    ("sort", "order"),
    (
        ("name", "asc"),
        ("created_at", "desc"),
        ("updated_at", "asc"),
        ("size", "desc"),
        ("last_access_time", "desc"),
    ),
)
@pytest.mark.asyncio
async def test_each_sort_field_orders_records(
    route_database: RouteDatabase,
    sortable_record_ids: tuple[str, str],
    sort: str,
    order: str,
) -> None:
    del route_database
    query = urllib.parse.urlencode(
        {"tags_all": "sort-case", "sort": sort, "order": order}
    )

    response = await _request_assets(query)

    body = _asset_list_body(response)
    assert response.status == 200
    assert [asset["id"] for asset in body["assets"]] == list(sortable_record_ids)


@pytest.mark.asyncio
async def test_total_counts_all_filtered_records(route_database: RouteDatabase) -> None:
    _, session = route_database
    for index in range(5):
        _seed_record(session, RecordSeed(f"total-{index}.png", ("total-case",)))
    session.commit()

    response = await _request_assets("tags_all=total-case&limit=2")

    body = _asset_list_body(response)
    assert len(body["assets"]) == 2
    assert body["total"] == 5


@pytest.mark.parametrize(("offset", "expected"), ((0, True), (4, False)))
@pytest.mark.asyncio
async def test_offset_mode_has_more_uses_total(
    route_database: RouteDatabase,
    offset: int,
    expected: bool,
) -> None:
    _, session = route_database
    for index in range(5):
        _seed_record(session, RecordSeed(f"more-{index}.png", ("more-case",)))
    session.commit()

    response = await _request_assets(
        f"tags_all=more-case&sort=name&order=asc&offset={offset}&limit=1"
    )

    body = _asset_list_body(response)
    assert body["has_more"] is expected


@pytest.mark.asyncio
async def test_bad_cursor_returns_400(route_database: RouteDatabase) -> None:
    del route_database

    response = await _request_assets("after=not-a-cursor")

    assert response.status == 400
    assert _error_body(response)["error"]["code"] == "INVALID_CURSOR"


@pytest.mark.asyncio
async def test_cursor_rejects_last_access_time_sort(route_database: RouteDatabase) -> None:
    del route_database

    response = await _request_assets("after=not-a-cursor&sort=last_access_time")

    assert response.status == 400
    assert _error_body(response)["error"]["code"] == "INVALID_CURSOR"


@pytest.mark.parametrize(
    "query",
    (
        "sort=created_at&order=asc",
        "sort=name&order=desc",
    ),
)
@pytest.mark.asyncio
async def test_cursor_rejects_sort_or_order_mismatch(
    route_database: RouteDatabase,
    query: str,
) -> None:
    del route_database
    cursor = encode_cursor("name", "a.png", "cursor-id", order="asc")

    response = await _request_assets(f"{query}&after={cursor}")

    assert response.status == 400
    assert _error_body(response)["error"]["code"] == "INVALID_CURSOR"


@pytest.mark.asyncio
async def test_terminal_page_has_no_cursor(route_database: RouteDatabase) -> None:
    _, session = route_database
    only_record = _seed_record(session, RecordSeed("only.png", ("terminal-case",)))
    session.commit()

    response = await _request_assets(
        "tags_all=terminal-case&sort=name&order=asc&limit=1"
    )

    body = _asset_list_body(response)
    assert [asset["id"] for asset in body["assets"]] == [only_record.id]
    assert body["has_more"] is False
    assert "next_cursor" not in body


@pytest.mark.asyncio
async def test_page_query_budget_is_four_statements(
    route_database: RouteDatabase,
) -> None:
    engine, session = route_database
    preview = _seed_record(session, RecordSeed("preview.png", ("preview",)))
    for index in range(3):
        record = _seed_record(
            session,
            RecordSeed(f"page-{index}.png", ("budget-case",)),
        )
        record.preview_id = preview.id
    session.commit()
    statements: list[str] = []

    def count_statements(_, __, statement, ___, ____, _____) -> None:
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", count_statements)
    try:
        response = await _request_assets("tags_all=budget-case&limit=3")
    finally:
        event.remove(engine, "before_cursor_execute", count_statements)

    body = _asset_list_body(response)
    assert len(body["assets"]) == 3
    assert {asset.get("preview_id") for asset in body["assets"]} == {preview.id}
    assert len(statements) == 4


@pytest.mark.asyncio
async def test_missing_content_is_listed_with_missing_tag(
    route_database: RouteDatabase,
) -> None:
    _, session = route_database
    live = _seed_record(session, RecordSeed("live.png", ("live-case",)))
    missing_content = create_content(session, "/output/missing.png")
    missing = create_record(
        session,
        content_id=missing_content.id,
        name="missing.png",
        tags=("live-case",),
    )
    mark_content_missing(session, missing_content.id)
    session.commit()

    response = await _request_assets("tags_all=live-case&sort=name&order=asc")

    body = _asset_list_body(response)
    assert {asset["id"] for asset in body["assets"]} == {live.id, missing.id}
    assert body["total"] == 2
    missing_asset = next(a for a in body["assets"] if a["id"] == missing.id)
    assert "missing" in missing_asset["tags"]


@pytest.mark.asyncio
async def test_missing_content_is_reachable_via_tags_all_missing(
    route_database: RouteDatabase,
) -> None:
    _, session = route_database
    _seed_record(session, RecordSeed("live.png", ("live-case",)))
    missing_content = create_content(session, "/output/missing.png")
    missing = create_record(
        session,
        content_id=missing_content.id,
        name="missing.png",
        tags=("live-case",),
    )
    mark_content_missing(session, missing_content.id)
    session.commit()

    response = await _request_assets("tags_all=missing")

    body = _asset_list_body(response)
    assert {asset["id"] for asset in body["assets"]} == {missing.id}
    assert body["total"] == 1


@pytest.fixture
def asset_management_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(SERVER_FEATURE_FLAGS, "assets", True)
    monkeypatch.setitem(SERVER_FEATURE_FLAGS, "asset_management", True)


def _seed_kind_record(
    session,
    name: str,
    mime_type: str | None,
    tags: tuple[str, ...] = (),
    created_at: datetime | None = None,
):
    content = create_content(session, path=f"/output/{name}")
    return create_record(
        session,
        content_id=content.id,
        name=name,
        mime_type=mime_type,
        tags=tags,
        system_metadata=with_media_kind({"filename": name}, mime_type, name),
        created_at=created_at,
    )


def _listed_ids(response) -> set[str]:
    return {asset["id"] for asset in _asset_list_body(response)["assets"]}


@pytest.mark.asyncio
async def test_media_type_returns_only_that_kind(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    image = _seed_kind_record(session, "a.png", "image/png")
    _seed_kind_record(session, "b.mp4", "video/mp4")
    _seed_kind_record(session, "c.safetensors", "application/safetensors")
    session.commit()

    response = await _request_assets("media_type=image")

    body = _asset_list_body(response)
    assert [asset["id"] for asset in body["assets"]] == [image.id]
    assert body["total"] == 1, "total counts the filtered set"


@pytest.mark.asyncio
async def test_media_type_matches_any_listed_kind(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    image = _seed_kind_record(session, "a.png", "image/png")
    audio = _seed_kind_record(session, "b.flac", "audio/flac")
    _seed_kind_record(session, "c.mp4", "video/mp4")
    session.commit()

    response = await _request_assets("media_type=image,audio")

    assert _listed_ids(response) == {image.id, audio.id}


@pytest.mark.asyncio
async def test_media_type_matches_a_kind_decided_by_extension(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    mesh = _seed_kind_record(session, "mesh.glb", None)
    _seed_kind_record(session, "a.png", "image/png")
    session.commit()

    response = await _request_assets("media_type=3d")

    assert _listed_ids(response) == {mesh.id}


@pytest.mark.asyncio
async def test_media_type_skips_assets_without_stored_metadata(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    unenriched = _seed_record(session, RecordSeed("pending.png"))
    session.commit()

    filtered = await _request_assets("media_type=image")
    unfiltered = await _request_assets("")

    assert _listed_ids(filtered) == set()
    assert _listed_ids(unfiltered) == {unenriched.id}


@pytest.mark.asyncio
async def test_empty_media_type_and_created_after_do_not_filter(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    record = _seed_kind_record(session, "c.safetensors", "application/safetensors")
    session.commit()

    response = await _request_assets("media_type=&created_after=")

    assert _listed_ids(response) == {record.id}


@pytest.mark.asyncio
async def test_created_after_includes_the_boundary_and_excludes_earlier(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    boundary = datetime(2026, 3, 1, 12, 0, 0)
    _seed_kind_record(session, "before.png", "image/png", created_at=boundary - timedelta(microseconds=1))
    at = _seed_kind_record(session, "at.png", "image/png", created_at=boundary)
    after = _seed_kind_record(session, "after.png", "image/png", created_at=boundary + timedelta(seconds=1))
    session.commit()

    response = await _request_assets(
        "created_after=" + urllib.parse.quote("2026-03-01T12:00:00Z")
    )

    assert _listed_ids(response) == {at.id, after.id}


@pytest.mark.asyncio
async def test_created_after_offset_is_converted_to_utc(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    _seed_kind_record(session, "before.png", "image/png", created_at=datetime(2026, 3, 1, 2, 59, 59))
    at = _seed_kind_record(session, "at.png", "image/png", created_at=datetime(2026, 3, 1, 3, 0, 0))
    session.commit()

    response = await _request_assets(
        "created_after=" + urllib.parse.quote("2026-03-01T12:00:00+09:00")
    )

    assert _listed_ids(response) == {at.id}


@pytest.mark.asyncio
async def test_media_type_and_created_after_combine_with_tags_and_cursor(
    route_database: RouteDatabase, asset_management_on: None
) -> None:
    _, session = route_database
    base = datetime(2026, 3, 1)
    matching = [
        _seed_kind_record(session, f"keep-{index}.png", "image/png", ("output",), base + timedelta(hours=index))
        for index in range(1, 4)
    ]
    _seed_kind_record(session, "old.png", "image/png", ("output",), base - timedelta(days=1))
    _seed_kind_record(session, "clip.mp4", "video/mp4", ("output",), base + timedelta(hours=2))
    _seed_kind_record(session, "input.png", "image/png", ("input",), base + timedelta(hours=2))
    session.commit()
    query = "tags_any=output&media_type=image&limit=2&created_after=" + urllib.parse.quote("2026-03-01T00:00:00Z")

    first = _asset_list_body(await _request_assets(query))
    second = _asset_list_body(
        await _request_assets(f"{query}&after={urllib.parse.quote(first['next_cursor'])}")
    )

    assert [asset["id"] for asset in first["assets"]] == [matching[2].id, matching[1].id]
    assert [asset["id"] for asset in second["assets"]] == [matching[0].id]
    assert first["total"] == second["total"] == 3
    assert "next_cursor" not in second


@pytest.mark.parametrize(
    "query",
    (
        "media_type=gif",
        "media_type=image,unknown",
        "created_after=" + urllib.parse.quote("2026-03-01T12:00:00"),
        "created_after=2026-03-01",
        "created_after=" + urllib.parse.quote("2026-03-01T12:00Z"),
        "created_after=" + urllib.parse.quote("2026-03-01 12:00:00Z"),
        "created_after=yesterday",
        "created_after=1772366400",
        "created_after=" + urllib.parse.quote("0001-01-01T00:00:00+09:00"),
        "created_after=" + urllib.parse.quote("9999-12-31T23:59:59-01:00"),
    ),
)
@pytest.mark.asyncio
async def test_bad_media_type_or_created_after_is_invalid_query(
    route_database: RouteDatabase, asset_management_on: None, query: str
) -> None:
    response = await _request_assets(query)

    assert response.status == 400
    assert _error_body(response)["error"]["code"] == "INVALID_QUERY"


@pytest.mark.parametrize("flags", ({}, {"asset_management": True}, {"assets": True}))
@pytest.mark.asyncio
async def test_new_filters_are_not_read_while_asset_management_is_off(
    route_database: RouteDatabase, monkeypatch: pytest.MonkeyPatch, flags: dict[str, bool]
) -> None:
    for name in ("assets", "asset_management"):
        monkeypatch.setitem(SERVER_FEATURE_FLAGS, name, flags.get(name, False))
    _, session = route_database
    image = _seed_kind_record(session, "a.png", "image/png", created_at=datetime(2020, 1, 1))
    video = _seed_kind_record(session, "b.mp4", "video/mp4", created_at=datetime(2020, 1, 1))
    session.commit()

    for query in (
        "media_type=image&created_after=" + urllib.parse.quote("2026-03-01T12:00:00Z"),
        "media_type=gif&created_after=yesterday",
    ):
        response = await _request_assets(query)

        assert response.status == 200
        assert _listed_ids(response) == {image.id, video.id}


@pytest.mark.parametrize("include_total", (None, "true", "false"))
@pytest.mark.parametrize("sort", ("name", "created_at", "updated_at", "size", "last_access_time"))
@pytest.mark.parametrize("order", ("asc", "desc"))
@pytest.mark.asyncio
async def test_list_optional_total(route_database, include_total, sort, order):
    engine, session = route_database
    for index in range(5):
        _seed_record(session, RecordSeed(f"count-{index}.png", ("count-case",)))
    _seed_record(session, RecordSeed("excluded.png"))
    session.commit()

    for offset in (0, 2, 3, 4, 5, 10):
        params = dict(tags_all="count-case", sort=sort, order=order, limit=2, offset=offset)
        baseline = _asset_list_body(await _request_assets(urllib.parse.urlencode(params)))
        if include_total is not None:
            params["include_total"] = include_total
        statements = []

        def capture(_, __, statement, ___, ____, _____):
            statements.append(statement)

        event.listen(engine, "before_cursor_execute", capture)
        try:
            response = await _request_assets(urllib.parse.urlencode(params))
        finally:
            event.remove(engine, "before_cursor_execute", capture)

        assert response.status == 200
        body = _asset_list_body(response)
        assert sum("count(" in sql.lower() for sql in statements) == (include_total != "false")
        rows = len(body["assets"])
        lower_bound = offset + rows + body["has_more"] if rows else 0
        assert body["total"] == (lower_bound if include_total == "false" else 5)
        assert body["assets"] == baseline["assets"]
        assert body["has_more"] == baseline["has_more"]
        assert body.get("next_cursor") == baseline.get("next_cursor")


@pytest.mark.parametrize("sort", ("name", "created_at", "updated_at", "size"))
@pytest.mark.parametrize("order", ("asc", "desc"))
@pytest.mark.asyncio
async def test_cursor_without_total(route_database, sort, order):
    _, session = route_database
    for index in range(5):
        record = _seed_record(session, RecordSeed(f"cursor-{index}.png", ("count-cursor",)))
        record.created_at = datetime(2026, 1, 1)
        record.updated_at = datetime(2026, 1, 1)
    session.commit()
    params = dict(tags_all="count-cursor", sort=sort, order=order)
    baseline = _asset_list_body(await _request_assets(urllib.parse.urlencode(dict(params, limit=50))))
    ids = []
    cursor = None
    for index in range(3):
        query = dict(params, limit=2, include_total="false")
        if cursor:
            query.update(after=cursor, offset=999)
        response = await _request_assets(urllib.parse.urlencode(query))
        assert response.status == 200
        body = _asset_list_body(response)
        ids.extend(asset["id"] for asset in body["assets"])
        assert body["total"] == (3, 3, 1)[index], "a cursor page counts from its cursor"
        assert body["has_more"] is (index < 2)
        cursor = body.get("next_cursor")
        assert bool(cursor) is (index < 2)
    assert ids == [asset["id"] for asset in baseline["assets"]]


@pytest.mark.asyncio
async def test_invalid_include_total(route_database):
    response = await _request_assets("include_total=invalid")
    assert response.status == 400
    assert _error_body(response)["error"]["code"] == "INVALID_QUERY"
