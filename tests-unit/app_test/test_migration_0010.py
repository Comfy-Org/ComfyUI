import json
import os
import sqlite3

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

_BEFORE = "0009_created_at_from_mtime"
_FILL_KIND = "0010_fill_media_kind"


def _make_config(db_path: str) -> Config:
    root = os.path.join(os.path.dirname(__file__), "../..")
    cfg = Config(os.path.abspath(os.path.join(root, "alembic.ini")))
    cfg.set_main_option("script_location", os.path.abspath(os.path.join(root, "alembic_db")))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return cfg


@pytest.fixture
def migrate(tmp_path):
    db_path = str(tmp_path / "test.db")
    cfg = _make_config(db_path)
    command.upgrade(cfg, _BEFORE)

    def _migrate(rows: dict[str, tuple[str, str | None, str | None]], raw: bool = False) -> dict:
        """rows: id -> (path, mime_type, system_metadata JSON). Returns id -> metadata after 0010."""
        with sqlite3.connect(db_path) as conn:
            for record_id, (path, mime_type, system_metadata) in rows.items():
                conn.execute(
                    "INSERT INTO asset_contents(id, path, is_missing, size_bytes, created_at)"
                    " VALUES (?, ?, 0, 0, '2024-01-01')",
                    (f"c-{record_id}", path),
                )
                conn.execute(
                    "INSERT INTO assets(id, content_id, name, mime_type, system_metadata, created_at, updated_at)"
                    " VALUES (?, ?, 'a name without an extension', ?, ?, '2024-01-01', '2024-01-01')",
                    (record_id, f"c-{record_id}", mime_type, system_metadata),
                )
            conn.commit()
        command.upgrade(cfg, _FILL_KIND)
        with sqlite3.connect(db_path) as conn:
            stored = dict(conn.execute("SELECT id, system_metadata FROM assets"))
        if raw:
            return stored
        return {record_id: None if value is None else json.loads(value) for record_id, value in stored.items()}

    return _migrate


def test_kind_comes_from_the_mime_type(migrate):
    after = migrate({
        "image": ("/out/a", "image/png", "{}"),
        "video": ("/out/b", "Video/MP4", "{}"),
        "audio": ("/out/c", "audio/flac", "{}"),
        "3d": ("/out/d", "model/gltf-binary", "{}"),
        "text": ("/out/e", "text/plain", "{}"),
        "json": ("/out/f", "application/json", "{}"),
    })

    assert {record_id: metadata["kind"] for record_id, metadata in after.items()} == {
        "image": "image", "video": "video", "audio": "audio", "3d": "3d", "text": "text", "json": "text",
    }


def test_kind_comes_from_the_extension_when_the_mime_type_names_no_kind(migrate):
    after = migrate({
        "no-mime": ("/out/mesh.GLB", None, "{}"),
        "empty-mime": ("/out/cloud.ply", "", "{}"),
        "other-mime": ("/out/config.yaml", "application/yaml", "{}"),
        "obj": ("/out/mesh.obj", "application/x-tgif", "{}"),
    })

    assert {record_id: metadata["kind"] for record_id, metadata in after.items()} == {
        "no-mime": "3d", "empty-mime": "3d", "other-mime": "text", "obj": "3d",
    }


def test_the_mime_type_wins_over_the_extension(migrate):
    after = migrate({"a": ("/out/clip.png", "video/mp4", "{}")})

    assert after["a"]["kind"] == "video"


def test_other_metadata_is_kept(migrate):
    after = migrate({"a": ("/out/a.png", "image/png", '{"filename": "a.png", "width": 4}')})

    assert after["a"] == {"filename": "a.png", "width": 4, "kind": "image"}


def test_a_stored_kind_is_not_replaced(migrate):
    after = migrate({"a": ("/out/a.png", "image/png", '{"kind": "video", "width": 4}')})

    assert after["a"] == {"kind": "video", "width": 4}


def test_an_asset_of_no_kind_is_left_as_it_was(migrate):
    after = migrate({
        "model": ("/models/m.safetensors", "application/safetensors", '{"filename": "m"}'),
        "bare": ("/out/png", None, "{}"),
        "folder": ("/out/folder.png/readme", None, "{}"),
    })

    assert after == {"model": {"filename": "m"}, "bare": {}, "folder": {}}


def test_a_row_the_scanner_has_not_enriched_stays_unenriched(migrate):
    after = migrate({"pending": ("/out/a.png", "image/png", None)})

    assert after["pending"] is None, "NULL is how the scanner finds rows to enrich"


def test_a_row_with_malformed_metadata_does_not_stop_the_migration(migrate):
    after_raw = migrate({"good": ("/out/a.png", "image/png", "{}"), "bad": ("/out/b.png", "image/png", '{"width": ')}, raw=True)

    assert after_raw == {"good": '{"kind":"image"}', "bad": '{"width": '}


def test_the_migration_agrees_with_the_shared_classification_cases(migrate):
    cases = json.loads(
        (Path(__file__).parent.parent / "assets_test" / "fixtures" / "media_kind_cases.json").read_text()
    )

    after = migrate({
        str(index): (f"/out/{index}/{case['filename']}", case["mime_type"], "{}") for index, case in enumerate(cases)
    })

    assert [after[str(index)].get("kind") for index in range(len(cases))] == [case["kind"] for case in cases]
