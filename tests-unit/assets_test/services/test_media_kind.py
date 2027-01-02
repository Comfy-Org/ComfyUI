import json
import os
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.assets.database.models import Asset
from app.assets.database.queries import create_content, create_record
from app.assets.scanner import enrich_asset
from app.assets.services.ingest import _extract_system_metadata_sync
from app.assets.services.media_kind import classify_media_kind, with_media_kind

# File name + MIME type -> kind. Kept as data so Cloud can run the same cases.
_CASES = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "media_kind_cases.json").read_text()
)


@pytest.mark.parametrize(
    "case", _CASES, ids=[f"{case['filename']}|{case['mime_type']}" for case in _CASES]
)
def test_kind_follows_the_shared_table(case: dict[str, str | None]) -> None:
    assert classify_media_kind(case["mime_type"], case["filename"]) == case["kind"]


def test_a_kind_an_extractor_set_is_kept() -> None:
    metadata = {"kind": "video", "width": 4, "height": 2}

    assert with_media_kind(metadata, "image/png", "clip.png") == metadata


def test_an_asset_of_no_kind_gets_no_kind_key() -> None:
    assert with_media_kind({"filename": "m"}, "application/safetensors", "m.safetensors") == {"filename": "m"}


@pytest.mark.parametrize(
    ("name", "mime_type", "expected"),
    (
        ("mesh.glb", None, "3d"),
        ("notes.txt", "text/plain", "text"),
        ("voice.flac", "audio/flac", "audio"),
        ("broken.png", "image/png", "image"),
    ),
)
def test_registration_stores_the_kind_without_a_media_extractor(
    temp_dir: Path, name: str, mime_type: str | None, expected: str
) -> None:
    path = temp_dir / name
    path.write_bytes(b"not real media")

    assert _extract_system_metadata_sync(str(path), mime_type)["kind"] == expected


def test_registration_stores_no_kind_for_a_model_file(temp_dir: Path) -> None:
    path = temp_dir / "weights.bin"
    path.write_bytes(b"0")

    assert "kind" not in _extract_system_metadata_sync(str(path), None)


def _scanned_record(session: Session, path: Path) -> Asset:
    stat_result = os.stat(path)
    content = create_content(
        session, str(path), size_bytes=stat_result.st_size, mtime_ns=stat_result.st_mtime_ns
    )
    record = create_record(session, content.id, path.name)
    session.commit()
    return record


@pytest.mark.parametrize(("name", "expected"), (("cloud.ply", "3d"), ("run.log", "text"), ("mesh.obj", "3d")))
def test_scanner_enrichment_stores_the_kind(
    session: Session, temp_dir: Path, name: str, expected: str
) -> None:
    path = temp_dir / name
    path.write_bytes(b"data")
    record = _scanned_record(session, path)
    assert record.system_metadata is None, "a scanned row starts unenriched"

    assert enrich_asset(session, str(path), record.content_id, record.id)

    assert session.get(Asset, record.id).system_metadata["kind"] == expected
