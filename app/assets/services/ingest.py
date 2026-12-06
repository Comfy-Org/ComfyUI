"""Turns incoming bytes into catalogued assets: multipart uploads moved into a
hash-addressed destination, files registered where they already sit, and
records created from a hash the catalog already holds. Registration persists
the stat that hashing verified, so a row's recorded size and mtime describe the
same observation as its hash; an upload records the stat of the file once it is
in place, since a copy across volumes has its own mtime. A live row already at
the destination is reconciled before the write, so an upload never adopts a
fresh hash onto records created for bytes it just replaced.
"""

import contextlib
import errno
import logging
import mimetypes
import os
import re
import shutil
from typing import Any, Callable, NamedTuple, Sequence

from sqlalchemy import false, func, select
from sqlalchemy.orm import Session, aliased

import folder_paths
from app.assets import mode
from app.assets.database.models import Asset, AssetContent, AssetTag
from app.assets.database.queries.records import (
    create_content_reporting_insert,
    create_record,
    mark_content_missing,
)
from app.assets.helpers import normalize_tags, to_stored_hash
from app.assets.services.file_utils import get_mtime_ns, get_size_and_mtime_ns
from app.assets.services.lookup import (
    claim_qualified_content,
    lookup_for_from_hash,
    lookup_for_view,
    refresh_qualified_content,
)
from app.assets.services.media_metadata import extract_media_metadata
from app.assets.services.metadata_extract import extract_file_metadata
from app.assets.services.path_utils import (
    compute_loader_path,
    get_name_and_tags_from_asset_path,
    resolve_destination_from_tags,
    validate_path_within_base,
)
from app.assets.services.schemas import (
    AssetData,
    RegisteredAsset,
    ReferenceData,
    UploadResult,
    UserMetadata,
)
from app.assets.services.snapshot_hash import snapshot_hash
from app.assets.services.preview_limits import PreviewSkipped
from app.assets.services.video_preview import needs_video_preview, write_video_preview
from app.database.db import create_session, create_write_session


def _normalize_hash_input(hash_str: str) -> str:
    if not hash_str:
        return hash_str
    normalized = hash_str.strip().lower()
    digest = normalized.partition(":")[2] or normalized
    return to_stored_hash(digest)


def _extract_system_metadata_sync(
    locator: str,
    mime_type: str | None,
    stat_result: os.stat_result | None = None,
) -> dict[str, Any]:
    """Extract ``system_metadata`` at registration time (S29/D8).

    Mirrors the ``scanner.enrich`` pass: tier-1/tier-2 file metadata plus media
    metadata for image and video MIME types, so records carry metadata at creation
    instead of waiting for the background enrich pass to fill it.
    """
    metadata = extract_file_metadata(
        locator,
        stat_result=stat_result,
        relative_filename=compute_loader_path(locator),
    )
    system_metadata = metadata.to_user_metadata()
    dims = extract_media_metadata(locator, mime_type=mime_type)
    if dims:
        system_metadata.update(dims)
    return system_metadata


def _live_sibling_preview_id(session: Session, content_id: str) -> str | None:
    """A ``preview``-tagged preview another record of the same content has, if its file is still there.

    A preview tagged otherwise was nominated by hand for that record, not made for the bytes.
    """
    preview = aliased(Asset)
    preview_content = aliased(AssetContent)
    rows = session.execute(
        select(Asset.preview_id, preview_content.path)
        .join(preview, preview.id == Asset.preview_id)
        .join(preview_content, preview_content.id == preview.content_id)
        .join(AssetTag, (AssetTag.asset_id == preview.id) & (AssetTag.tag_name == "preview"))
        .where(
            Asset.content_id == content_id,
            preview_content.is_missing == false(),
        )
        .order_by(Asset.created_at.desc())
    )
    # previews/ is never scanned, so a file removed by hand still reads as live.
    return next((preview_id for preview_id, path in rows if os.path.isfile(path)), None)


_PREVIEW_FILENAME = re.compile(r"[0-9a-f]{64}\.(jpg|webp|mp4)")
_PREVIEW_MEDIA = {"jpg": ("image/jpeg", "image"), "webp": ("image/webp", "image"), "mp4": ("video/mp4", "video")}


def _probe_preview(preview_ref: dict | None) -> tuple[str, str, int, int, os.stat_result] | None:
    """The file named as an asset's preview: trusted by name, so stat only."""
    if preview_ref is None:
        return None
    try:
        filename = preview_ref["filename"]
        if not isinstance(filename, str) or not _PREVIEW_FILENAME.fullmatch(filename):
            raise ValueError(f"not a preview file name: {filename!r}")
        path = os.path.join(folder_paths.get_previews_directory(), filename)
        return path, filename, int(preview_ref["width"]), int(preview_ref["height"]), os.stat(path)
    except Exception:
        logging.warning("Ignoring the preview named for an asset: %r", preview_ref, exc_info=True)
        return None


def _link_preview(session: Session, record: Asset, preview: tuple[str, str, int, int, os.stat_result]) -> None:
    """Link the asset to its preview's record, creating it on first use; never fails the asset."""
    path, filename, width, height, stat_result = preview
    try:
        with session.begin_nested():
            if not os.path.isfile(path):
                return  # deleted with its last user since the probe; the write lock rules out a later delete
            content, _ = create_content_reporting_insert(
                session, path, f"blake3:{filename.partition('.')[0]}", stat_result.st_size, get_mtime_ns(stat_result)
            )
            preview_id = session.scalar(
                select(Asset.id)
                .join(AssetTag, (AssetTag.asset_id == Asset.id) & (AssetTag.tag_name == "preview"))
                .where(Asset.content_id == content.id)
                .limit(1)
            )
            if preview_id is None:
                mime_type, kind = _PREVIEW_MEDIA[filename.rpartition(".")[2]]
                preview_id = create_record(
                    session,
                    content.id,
                    filename,
                    mime_type=mime_type,
                    tags=["preview"],
                    system_metadata={"kind": kind, "width": width, "height": height},
                ).id
            record.preview_id = preview_id
            session.flush()
    except Exception:
        logging.warning("Could not link the preview %s", filename, exc_info=True)


def _unchanged_file_preview(locator: str, size_bytes: int, mtime_ns: int) -> tuple[str, str, int, int, os.stat_result] | None:
    """The preview an earlier record of this same, unchanged file was given."""
    preview = aliased(Asset)
    with create_session() as session:
        row = session.execute(
            select(preview.name, preview.system_metadata)
            .join(Asset, Asset.preview_id == preview.id)
            .join(AssetContent, AssetContent.id == Asset.content_id)
            .join(AssetTag, (AssetTag.asset_id == preview.id) & (AssetTag.tag_name == "preview"))
            .where(AssetContent.path == locator, AssetContent.size_bytes == size_bytes, AssetContent.mtime_ns == mtime_ns)
            .order_by(Asset.created_at.desc())
            .limit(1)
        ).first()
    if row is None or not os.path.isfile(os.path.join(folder_paths.get_previews_directory(), row.name)):
        return None
    system_metadata = row.system_metadata or {}
    return _probe_preview({"filename": row.name, "width": system_metadata.get("width"), "height": system_metadata.get("height")})


def _video_preview(
    locator: str, system_metadata: dict | None, size_bytes: int, mtime_ns: int, interrupt_check: Callable[[], bool] | None
) -> tuple[str, str, int, int, os.stat_result] | None:
    """The preview of a video browsers can't play: the one it already has, else one transcoded now."""
    if not needs_video_preview(system_metadata):
        return None
    reused = _unchanged_file_preview(locator, size_bytes, mtime_ns)
    if reused is not None:
        return reused
    try:
        return _probe_preview(write_video_preview(locator, interrupt_check))
    except PreviewSkipped as skipped:
        logging.info("Skipped the video preview for %s: %s", locator, skipped.args[0])
    except Exception:
        logging.warning("Could not write a video preview for %s", locator, exc_info=True)
    return None


def link_preview(asset_id: str, preview_ref: dict) -> str | None:
    """Link a generated preview to an asset that has none; None if it is gone or got one meanwhile."""
    preview = _probe_preview(preview_ref)
    if preview is None:
        return None
    with create_write_session() as session:
        record = session.get(Asset, asset_id)
        if record is None or record.preview_id is not None:
            return None
        _link_preview(session, record, preview)
        preview_id = record.preview_id
        session.commit()
    return preview_id


def _discard_unreferenced_content(session: Session, content_id: str) -> None:
    """Remove a content row left orphaned by a failed registration.

    ``create_content`` inserts inside a SAVEPOINT (``begin_nested``); under
    pysqlite that insert survives the enclosing ``rollback`` because pysqlite
    has no real nested transaction. When the follow-on ``create_record`` fails
    we would otherwise leak an unreferenced content row, so delete it explicitly
    once we have confirmed no record points at it. Best-effort: cleanup errors
    are logged and swallowed so the original failure is what surfaces.
    """
    try:
        ref_count = session.scalar(
            select(func.count())
            .select_from(Asset)
            .where(Asset.content_id == content_id)
        )
        if ref_count:
            return
        content = session.get(AssetContent, content_id)
        if content is not None:
            session.delete(content)
            session.commit()
    except Exception:
        logging.exception("Failed to discard orphan content %s", content_id)


def _sanitize_filename(name: str | None, fallback: str) -> str:
    n = os.path.basename((name or "").strip() or fallback)
    return n if n else fallback


class HashMismatchError(Exception):
    pass


class UploadUnstableError(Exception):
    pass


class DependencyMissingError(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


_UPLOAD_HASH_ATTEMPTS = 3


def _remove_temp_path(temp_path: str | None) -> None:
    if not temp_path:
        return
    with contextlib.suppress(OSError):
        if os.path.exists(temp_path):
            os.remove(temp_path)
    parent = os.path.dirname(temp_path)
    with contextlib.suppress(OSError):
        if parent and os.path.isdir(parent):
            os.rmdir(parent)


def _snapshot_hash_with_retry(path: str) -> tuple[str, os.stat_result]:
    for _ in range(_UPLOAD_HASH_ATTEMPTS):
        snapshot = snapshot_hash(path)
        if snapshot is not None:
            return snapshot
    raise UploadUnstableError("upload file changed during hashing")


def _hash_mode_dest_path(
    tags: list[str],
    digest: str,
    client_filename: str | None,
    name: str | None,
) -> str:
    base_dir, subdirs = resolve_destination_from_tags(tags)
    dest_dir = os.path.join(base_dir, *subdirs) if subdirs else base_dir
    os.makedirs(dest_dir, exist_ok=True)
    src_for_ext = (client_filename or name or "").strip()
    _ext = os.path.splitext(os.path.basename(src_for_ext))[1] if src_for_ext else ""
    ext = _ext if 0 < len(_ext) <= 16 else ""
    hashed_basename = f"{digest}{ext}"
    dest_abs = os.path.abspath(os.path.join(dest_dir, hashed_basename))
    validate_path_within_base(dest_abs, base_dir)
    return dest_abs


def _guess_upload_mime_type(
    mime_type: str | None,
    client_filename: str | None,
    name: str | None,
    fallback_basename: str,
) -> str:
    src_for_ext = (client_filename or name or "").strip()
    if mime_type:
        return mime_type
    guessed = mimetypes.guess_type(os.path.basename(src_for_ext), strict=False)[0]
    if guessed:
        return guessed
    guessed = mimetypes.guess_type(fallback_basename, strict=False)[0]
    return guessed or "application/octet-stream"


def _move_temp_to_dest(temp_path: str, dest_abs: str) -> None:
    os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
    try:
        try:
            os.replace(temp_path, dest_abs)
        except OSError as e:  # EXDEV: destination is on another volume
            if e.errno != errno.EXDEV:
                raise
            shutil.copyfile(temp_path, dest_abs)
    except Exception as e:
        raise RuntimeError(f"failed to move uploaded file into place: {e}") from e


def _create_upload_record(
    session: Session,
    content_id: str,
    name: str,
    abs_path: str,
    tags: Sequence[str],
    mime_type: str | None,
    user_metadata: UserMetadata,
    preview_id: str | None,
    system_metadata: dict[str, Any],
) -> Asset:
    if preview_id is not None and session.get(Asset, preview_id) is None:
        raise ValueError(f"preview_id {preview_id!r} does not reference an existing asset")
    if preview_id is None:
        # Same bytes, same picture: reuse the preview instead of generating another.
        preview_id = _live_sibling_preview_id(session, content_id)
    record = create_record(
        session,
        content_id,
        name,
        mime_type=mime_type,
        loader_path=compute_loader_path(abs_path),
        tags=list(tags),
        system_metadata=system_metadata,
    )
    if user_metadata:
        record.user_metadata = dict(user_metadata)
    if preview_id:
        record.preview_id = preview_id
    session.flush()
    return record


def _record_to_upload_result(
    session: Session, record: Asset, *, created_new: bool
) -> UploadResult:
    content = session.get(AssetContent, record.content_id)
    tag_names = list(
        session.scalars(
            select(AssetTag.tag_name)
            .where(AssetTag.asset_id == record.id)
            .order_by(AssetTag.tag_name)
        )
    )
    api_hash = content.hash if content else None
    ref = ReferenceData(
        id=record.id,
        name=record.name,
        file_path=content.path if content else None,
        loader_path=record.loader_path,
        user_metadata=record.user_metadata,
        preview_id=record.preview_id,
        system_metadata=record.system_metadata,
        job_id=record.job_id,
        created_at=record.created_at,
        updated_at=record.updated_at,
        last_access_time=record.last_access_time,
    )
    asset = AssetData(
        hash=api_hash,
        size_bytes=content.size_bytes if content else None,
        mime_type=record.mime_type,
    )
    return UploadResult(
        ref=ref,
        content_id=record.content_id,
        asset=asset,
        tags=tag_names,
        created_new=created_new,
    )


class _ContentFacts(NamedTuple):

    stored_hash: str
    size_bytes: int
    mtime_ns: int


def _reconcile_live_content_at_path(
    session: Session,
    locator: str,
    facts: _ContentFacts,
    *,
    content_written: bool,
) -> None:
    """Make the live content row at ``locator`` honest about the bytes there.

    ``create_content`` resolves a live-path uniqueness conflict
    (``uq_asset_contents_path_live``) by handing back the row already at that
    path, so a caller that registers a path without reconciling first gets the
    OLD row's hash and size.

    ``content_written`` is the caller's own knowledge of whether it just wrote
    bytes at ``locator``, and it is what makes an unhashed row readable at all:
    equal ``size_bytes`` is NOT proof of equal bytes, so a caller that replaced
    the file cannot adopt a fresh hash onto records that were created for the
    bytes it destroyed. Cases, in order:

    * the hash already matches - proof the bytes are identical, so the OBSERVED
      stat is the trustworthy one. Refresh it: a touch, a copy, or a same-bytes
      rewrite moves ``mtime_ns`` without changing a byte, and a row left stale
      fails ``lookup._stat_consistent``, which makes the content unservable by
      hash and silently routes the caller into creating a duplicate record.
    * the hash is ``None`` and the caller wrote nothing - "not yet hashed" is
      NOT evidence of different bytes. Scanner-seeded rows and executed outputs
      (D14a) both defer hashing to the enrich pass, so retiring here would mark
      every record on the row missing for a file that never changed. Adopt the
      hash we just computed the way ``scanner.enrich_asset`` would, unless the
      row's recorded ``size_bytes`` positively contradicts the file. A
      differing ``mtime_ns`` is deliberately not a contradiction: renaming a
      file into place, copying it, or touching it all move the mtime while the
      bytes stay identical.
    * anything else - a known but different hash, or unhashed bytes the caller
      has just overwritten. Either way the row can no longer speak for what is
      at ``locator``: retire it so the fresh ``create_content`` inserts a new
      live row and the old records keep describing the old bytes.
    """
    existing = session.scalars(
        select(AssetContent).where(
            AssetContent.path == locator,
            AssetContent.is_missing == false(),
        )
    ).first()
    if existing is None:
        return
    if existing.hash == facts.stored_hash:
        existing.size_bytes = facts.size_bytes
        existing.mtime_ns = facts.mtime_ns
        session.flush()
        return
    if (
        existing.hash is None
        and not content_written
        and existing.size_bytes == facts.size_bytes
    ):
        existing.hash = facts.stored_hash
        existing.mtime_ns = facts.mtime_ns
        session.flush()
        return
    mark_content_missing(session, existing.id)


def _upload_destination_or_none(
    tags: list[str] | None,
    digest: str,
    client_filename: str | None,
    name: str | None,
) -> str | None:
    if not tags:
        return None
    try:
        return _hash_mode_dest_path(tags, digest, client_filename, name)
    except ValueError:
        return None


def _settle_destination_before_write(session: Session, dest_abs: str) -> None:
    """Resolve the live row at an upload destination while its bytes still exist.

    ``upload_from_temp_path`` is about to replace whatever sits at ``dest_abs``,
    and that write destroys the only evidence of what the incumbent row was
    created for. So reconcile against the INCUMBENT file's own hash first: an
    unhashed row learns the hash of the bytes it actually describes, and a row
    whose hash no longer matches the file is retired. Both outcomes leave the
    post-move reconciliation with a known hash to compare, so it never has to
    read equal sizes as equal bytes.

    Running before ``lookup_for_view`` is what keeps a merely stale row from
    being skipped as stat-inconsistent and duplicated.
    """
    if not os.path.isfile(dest_abs):
        return
    existing = session.scalars(
        select(AssetContent).where(
            AssetContent.path == dest_abs,
            AssetContent.is_missing == false(),
        )
    ).first()
    if existing is None:
        return
    size_bytes, mtime_ns = get_size_and_mtime_ns(dest_abs)
    if (
        existing.hash is not None
        and existing.size_bytes == size_bytes
        and existing.mtime_ns == mtime_ns
    ):
        return
    try:
        incumbent_digest, verified_stat = _snapshot_hash_with_retry(dest_abs)
    except (UploadUnstableError, OSError):
        mark_content_missing(session, existing.id)
        return
    _reconcile_live_content_at_path(
        session,
        dest_abs,
        _ContentFacts(
            to_stored_hash(incumbent_digest),
            verified_stat.st_size,
            verified_stat.st_mtime_ns,
        ),
        content_written=False,
    )


class _UploadRecordSpec(NamedTuple):

    name: str
    tags: list[str]
    mime_type: str | None
    user_metadata: UserMetadata
    preview_id: str | None


def _reuse_qualified_content(
    session: Session, stored_hash: str, spec: _UploadRecordSpec
) -> UploadResult | None:
    content = lookup_for_view(session, stored_hash)
    if content is None:
        return None
    content_id = content.id
    # Read the file before the claim below opens the write transaction.
    system_metadata = _extract_system_metadata_sync(content.path, spec.mime_type)
    if not claim_qualified_content(session, content_id, stored_hash):
        session.rollback()
        return None
    content = refresh_qualified_content(session, content_id)
    if content is None:
        session.rollback()
        return None
    record = _create_upload_record(
        session,
        content_id,
        spec.name,
        content.path,
        spec.tags,
        spec.mime_type,
        spec.user_metadata,
        spec.preview_id,
        system_metadata,
    )
    session.commit()
    return _record_to_upload_result(session, record, created_new=True)


def upload_from_temp_path(
    temp_path: str,
    name: str | None = None,
    tags: list[str] | None = None,
    user_metadata: dict | None = None,
    client_filename: str | None = None,
    expected_hash: str | None = None,
    mime_type: str | None = None,
    preview_id: str | None = None,
) -> UploadResult:
    display_name = _sanitize_filename(name or client_filename, fallback="upload")
    user_metadata = user_metadata or {}

    try:
        digest, _ = _snapshot_hash_with_retry(temp_path)
    except UploadUnstableError:
        _remove_temp_path(temp_path)
        raise
    stored_hash = to_stored_hash(digest)
    if expected_hash and stored_hash != _normalize_hash_input(expected_hash):
        _remove_temp_path(temp_path)
        raise HashMismatchError("Uploaded file hash does not match provided hash.")

    settle_target = _upload_destination_or_none(tags, digest, client_filename, name)
    with create_session() as session:
        if settle_target is not None:
            _settle_destination_before_write(session, settle_target)
            session.commit()
        reused = _reuse_qualified_content(
            session,
            stored_hash,
            _UploadRecordSpec(
                display_name,
                normalize_tags([*(tags or []), "uploaded"]),
                mime_type,
                user_metadata,
                preview_id,
            ),
        )
    if reused is not None:
        _remove_temp_path(temp_path)
        return reused

    if not tags:
        _remove_temp_path(temp_path)
        raise ValueError("tags are required for new asset uploads")

    try:
        dest_abs = _hash_mode_dest_path(tags, digest, client_filename, name)
        content_type = _guess_upload_mime_type(
            mime_type, client_filename, name, os.path.basename(dest_abs)
        )
        _move_temp_to_dest(temp_path, dest_abs)
    finally:
        _remove_temp_path(temp_path)
    # A cross-volume copy gets a new mtime, so record the file on disk (a rename keeps it).
    placed_stat = os.stat(dest_abs)
    size_bytes, mtime_ns = placed_stat.st_size, placed_stat.st_mtime_ns
    system_metadata = _extract_system_metadata_sync(dest_abs, content_type)
    with create_session() as session:
        _reconcile_live_content_at_path(
            session,
            dest_abs,
            _ContentFacts(stored_hash, size_bytes, mtime_ns),
            content_written=True,
        )
        content, inserted = create_content_reporting_insert(
            session, dest_abs, stored_hash, size_bytes, mtime_ns
        )
        created_content_id = content.id if inserted else None
        try:
            record = _create_upload_record(
                session,
                content.id,
                display_name,
                dest_abs,
                normalize_tags([*(tags or []), "uploaded"]),
                content_type,
                user_metadata,
                preview_id,
                system_metadata,
            )
            session.commit()
        except Exception:
            session.rollback()
            if created_content_id is not None:
                _discard_unreferenced_content(session, created_content_id)
            raise
        return _record_to_upload_result(session, record, created_new=True)


def register_file_in_place(
    abs_path: str,
    name: str,
    tags: list[str],
    mime_type: str | None = None,
    *,
    content_written: bool = True,
) -> UploadResult:
    """Register an already-saved file in the asset database without moving it.

    Used by ``/upload/image`` after the handler writes (or reuses) bytes on disk.
    ``compare_image_hash`` same-name dedup is legacy physical behavior and stays
    outside hash-mode policy (parallel to path-form ``/view`` semantics).

    Dedup is scoped to ``abs_path``, deliberately weaker than the multipart
    endpoint's global content dedup. ``_reconcile_live_content_at_path`` already
    settles the same-path row before this returns, so a global hash match adds
    nothing there - the only thing it can still reach is a DIFFERENT file, and
    honouring that would leave the just-written ``abs_path`` untracked and hand
    back an asset describing someone else's path. Equal hashes across paths stay
    discoverable by hash, they are simply not merged.
    ``_reconcile_live_content_at_path`` is the whole dedup story here - it leaves
    at most one live row at ``abs_path``, so re-registering unchanged bytes reuses
    that content row while still writing a new record, which is what a repeat save
    through ``/upload/image`` is.

    ``content_written`` reports whether the caller just wrote bytes at
    ``abs_path``. The handler always knows - ``/upload/image`` skips the write
    exactly when ``compare_image_hash`` proves the bytes are already there - and
    it is the only sound way to reconcile an unhashed row at that path, because
    the bytes it was created for are gone by the time we are called. It defaults
    to the conservative answer so a caller that does not know retires rather
    than adopts.
    """
    locator = os.path.abspath(abs_path)
    display_name = _sanitize_filename(name, fallback=os.path.basename(locator))
    try:
        _, path_tags = get_name_and_tags_from_asset_path(locator)
    except ValueError:
        path_tags = []
    merged_tags = normalize_tags([*path_tags, *tags, "uploaded"])
    content_type = _guess_upload_mime_type(
        mime_type, name, name, os.path.basename(locator)
    )
    digest, verified_stat = _snapshot_hash_with_retry(locator)
    size_bytes, mtime_ns = verified_stat.st_size, verified_stat.st_mtime_ns
    stored_hash = to_stored_hash(digest)
    system_metadata = _extract_system_metadata_sync(locator, content_type)
    with create_session() as session:
        _reconcile_live_content_at_path(
            session,
            locator,
            _ContentFacts(stored_hash, size_bytes, mtime_ns),
            content_written=content_written,
        )
        session.commit()

    with create_session() as session:
        content, inserted = create_content_reporting_insert(
            session, locator, stored_hash, size_bytes, mtime_ns
        )
        created_content_id = content.id if inserted else None
        try:
            record = _create_upload_record(
                session,
                content.id,
                display_name,
                locator,
                merged_tags,
                content_type,
                None,
                None,
                system_metadata,
            )
            session.commit()
        except Exception:
            session.rollback()
            if created_content_id is not None:
                _discard_unreferenced_content(session, created_content_id)
            raise
        return _record_to_upload_result(session, record, created_new=True)


def create_from_hash(
    hash_str: str,
    name: str,
    tags: list[str] | None = None,
    user_metadata: dict | None = None,
    mime_type: str | None = None,
    preview_id: str | None = None,
) -> UploadResult | None:
    if not mode.hashing_enabled():
        return None

    stored_hash = _normalize_hash_input(hash_str)
    bare_digest = stored_hash.partition(":")[2] or stored_hash
    display_name = _sanitize_filename(
        name, fallback=bare_digest
    )

    with create_session() as session:
        content = lookup_for_from_hash(session, stored_hash)
        if content is None:
            logging.warning("create_from_hash: no asset found for hash %s", hash_str)
            return None
        content_id = content.id
        # Read the file before the claim below opens the write transaction.
        system_metadata = _extract_system_metadata_sync(
            content.path, mime_type or mimetypes.guess_type(content.path, strict=False)[0]
        )
        if not claim_qualified_content(session, content_id, stored_hash):
            session.rollback()
            return None
        content = refresh_qualified_content(session, content_id)
        if content is None:
            session.rollback()
            return None
        record = _create_upload_record(
            session,
            content_id,
            display_name,
            content.path,
            tags or [],
            mime_type,
            user_metadata,
            preview_id,
            system_metadata,
        )
        session.commit()
        return _record_to_upload_result(session, record, created_new=True)


def register_cached_output(
    abs_path: str, job_id: str | None = None
) -> RegisteredAsset | None:
    locator = os.path.abspath(abs_path)
    try:
        with create_session() as session:
            existing = session.scalars(
                select(AssetContent).where(
                    AssetContent.path == locator, AssetContent.is_missing == false()
                )
            ).first()
            if existing is None:
                logging.info(
                    "Cached output registration is a non-event; no live content "
                    "for %s",
                    locator,
                )
                return None

            name, path_tags = get_name_and_tags_from_asset_path(locator)
            mime_type = mimetypes.guess_type(locator, strict=False)[0]

            sibling = session.scalars(
                select(Asset)
                .where(Asset.content_id == existing.id)
                .order_by(Asset.created_at.asc(), Asset.id.asc())
                .limit(1)
            ).first()
            if sibling is not None:
                system_metadata = (
                    dict(sibling.system_metadata)
                    if sibling.system_metadata is not None
                    else None
                )
            else:
                system_metadata = _extract_system_metadata_sync(locator, mime_type)

            try:
                record = create_record(
                    session,
                    existing.id,
                    name,
                    mime_type=mime_type,
                    job_id=job_id,
                    loader_path=compute_loader_path(locator),
                    tags=path_tags,
                    system_metadata=system_metadata,
                )
                sibling_preview_id = _live_sibling_preview_id(session, existing.id)
                if sibling_preview_id is not None:
                    record.preview_id = sibling_preview_id
                session.commit()
            except Exception:
                session.rollback()
                raise
            record_id = record.id
            record_content_id = record.content_id
            record_job_id = record.job_id
            record_name = record.name
            record_preview_id = record.preview_id
    except Exception:
        logging.exception("Failed to register cached output: %s", locator)
        return None

    return RegisteredAsset(
        id=record_id,
        content_id=record_content_id,
        job_id=record_job_id,
        name=record_name,
        preview_id=record_preview_id,
    )


def register_executed_output(
    abs_path: str,
    job_id: str | None = None,
    preview_ref: dict | None = None,
    interrupt_check: Callable[[], bool] | None = None,
) -> RegisteredAsset | None:
    locator = os.path.abspath(abs_path)
    try:
        stat_result = os.stat(locator, follow_symlinks=True)
        size_bytes = stat_result.st_size
        mtime_ns = get_mtime_ns(stat_result)
        mime_type = mimetypes.guess_type(locator, strict=False)[0]
        name, path_tags = get_name_and_tags_from_asset_path(locator)
        system_metadata = _extract_system_metadata_sync(
            locator, mime_type, stat_result
        )
        preview = (
            _probe_preview(preview_ref)
            if preview_ref is not None
            else _video_preview(locator, system_metadata, size_bytes, mtime_ns, interrupt_check)
        )
        with create_write_session() as session:
            created_content_id: str | None = None
            try:
                existing = session.scalars(
                    select(AssetContent).where(
                        AssetContent.path == locator,
                        AssetContent.is_missing == false(),
                    )
                ).first()
                if existing is not None:
                    mark_content_missing(session, existing.id)
                content, inserted = create_content_reporting_insert(
                    session, locator, None, size_bytes, mtime_ns
                )
                if inserted:
                    created_content_id = content.id
                record = create_record(
                    session,
                    content.id,
                    name,
                    mime_type=mime_type,
                    job_id=job_id,
                    loader_path=compute_loader_path(locator),
                    tags=path_tags,
                    system_metadata=system_metadata,
                )
                if preview is not None:
                    _link_preview(session, record, preview)
                # Read before commit: expiry would reload them in a second write transaction.
                record_id = record.id
                record_content_id = record.content_id
                record_job_id = record.job_id
                record_name = record.name
                record_preview_id = record.preview_id
                session.commit()
            except Exception:
                session.rollback()
                if created_content_id is not None:
                    _discard_unreferenced_content(session, created_content_id)
                raise
    except Exception:
        logging.exception("Failed to register executed output: %s", locator)
        return None

    return RegisteredAsset(
        id=record_id,
        content_id=record_content_id,
        job_id=record_job_id,
        name=record_name,
        preview_id=record_preview_id,
    )
