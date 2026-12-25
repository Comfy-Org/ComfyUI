"""
Give existing assets their media kind, which the list endpoint's media_type filter reads.

Revision ID: 0010_fill_media_kind
Revises: 0009_created_at_from_mtime
Create Date: 2026-12-21
"""

from alembic import op
import sqlalchemy as sa

revision = "0010_fill_media_kind"
down_revision = "0009_created_at_from_mtime"
branch_labels = None
depends_on = None

# A copy of app.assets.services.media_kind's table, not an import, so this migration
# can't change if that table does.
_MIME_PREFIXES = (
    ("image/", "image"),
    ("video/", "video"),
    ("audio/", "audio"),
    ("model/", "3d"),
    ("text/", "text"),
    ("application/json", "text"),
)
_EXTENSIONS = {
    "image": ("avif", "bmp", "exr", "hdr", "ico", "gif", "jpeg", "jpg", "png", "svg", "tif", "tiff", "webp"),
    "video": ("mp4", "m4v", "webm", "mov", "avi", "mkv"),
    "audio": ("mp3", "wav", "ogg", "flac", "opus", "m4a"),
    "3d": ("obj", "fbx", "gltf", "glb", "stl", "usdz", "ply", "spz", "splat", "ksplat"),
    "text": ("txt", "md", "markdown", "json", "csv", "yaml", "yml", "xml", "log"),
}


def _kind_expression() -> str:
    # The MIME type decides when it has a known prefix, otherwise the extension does.
    branches = [f"WHEN lower(assets.mime_type) LIKE '{prefix}%' THEN '{kind}'" for prefix, kind in _MIME_PREFIXES]
    for kind, extensions in _EXTENSIONS.items():
        matches = " OR ".join(f"lower(c.path) LIKE '%.{extension}'" for extension in extensions)
        branches.append(f"WHEN {matches} THEN '{kind}'")
    return (
        "(SELECT CASE " + " ".join(branches) + " END"
        " FROM asset_contents AS c WHERE c.id = assets.content_id)"
    )


def upgrade() -> None:
    # No file is opened: the MIME type and the path are already in the database.
    # A row with no system_metadata is left alone. NULL is how the scanner knows a row
    # is not enriched yet, and enrichment writes the kind with the rest of the metadata.
    kind = _kind_expression()
    op.get_bind().execute(sa.text(
        f"UPDATE assets SET system_metadata = json_set(system_metadata, '$.kind', {kind})"
        " WHERE system_metadata IS NOT NULL"
        # CASE, not AND: SQLite may test AND terms in any order, and the JSON functions raise on a malformed row.
        " AND CASE WHEN json_valid(system_metadata) THEN json_type(system_metadata) = 'object'"
        " AND json_extract(system_metadata, '$.kind') IS NULL ELSE 0 END"
        f" AND {kind} IS NOT NULL"
    ))


def downgrade() -> None:
    pass
