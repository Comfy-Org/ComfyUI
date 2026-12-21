"""Decides the media kind of an asset (image, video, audio, 3d or text) from its MIME
type and its file name. The kind is stored on the asset as ``system_metadata["kind"]``
when the asset is created, and the list endpoint's ``media_type`` filter reads the
stored value. One table, so the filter and the stored kind cannot disagree.
"""

from typing import Any, Literal, get_args

MediaKind = Literal["image", "video", "audio", "3d", "text"]
MEDIA_KINDS: tuple[MediaKind, ...] = get_args(MediaKind)

MIME_PREFIXES: tuple[tuple[str, MediaKind], ...] = (
    ("image/", "image"),
    ("video/", "video"),
    ("audio/", "audio"),
    ("model/", "3d"),
    ("text/", "text"),
    ("application/json", "text"),
)

EXTENSIONS: dict[MediaKind, tuple[str, ...]] = {
    "image": ("avif", "bmp", "exr", "hdr", "ico", "gif", "jpeg", "jpg", "png", "svg", "tif", "tiff", "webp"),
    "video": ("mp4", "m4v", "webm", "mov", "avi", "mkv"),
    "audio": ("mp3", "wav", "ogg", "flac", "opus", "m4a"),
    "3d": ("obj", "fbx", "gltf", "glb", "stl", "usdz", "ply", "spz", "splat", "ksplat"),
    "text": ("txt", "md", "markdown", "json", "csv", "yaml", "yml", "xml", "log"),
}

_KIND_BY_EXTENSION: dict[str, MediaKind] = {
    extension: kind for kind, extensions in EXTENSIONS.items() for extension in extensions
}


def classify_media_kind(mime_type: str | None, filename: str | None) -> MediaKind | None:
    """The kind for a MIME type and a file name or path, or None when neither is known.

    The MIME type decides when it starts with a known prefix. Otherwise the extension
    decides: Python has no MIME type for several 3D formats, and guesses a type outside
    the table for others (``.obj``, ``.stl``, ``.yaml``, ``.xml``).
    """
    mime = (mime_type or "").lower()
    for prefix, kind in MIME_PREFIXES:
        if mime.startswith(prefix):
            return kind
    _, dot, extension = (filename or "").lower().rpartition(".")
    if not dot:
        return None
    return _KIND_BY_EXTENSION.get(extension)


def with_media_kind(
    system_metadata: dict[str, Any], mime_type: str | None, filename: str | None
) -> dict[str, Any]:
    """``system_metadata`` with ``kind`` set, unless an extractor already set it or
    the asset matches no kind."""
    if "kind" in system_metadata:
        return system_metadata
    kind = classify_media_kind(mime_type, filename)
    if kind is None:
        return system_metadata
    return {**system_metadata, "kind": kind}
