"""Content-addressed URLs for custom-node web assets."""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from aiohttp import hdrs, web


CONTENT_SCOPE_MARKER = "@v1-"
CONTENT_REVISION_HEX_LENGTH = 32
IMMUTABLE_PRIVATE_CACHE = "private, max-age=31536000, immutable"
REFUSAL_CACHE = "private, no-store"


def extension_content_revision(root: str | Path) -> str:
    """Return a deterministic digest of every regular file served by *root*."""
    directory = Path(root).resolve(strict=True)
    digest = hashlib.blake2b(digest_size=CONTENT_REVISION_HEX_LENGTH // 2)
    files = sorted(
        (candidate for candidate in directory.rglob("*") if candidate.is_file()),
        key=lambda candidate: candidate.relative_to(directory).as_posix(),
    )
    for candidate in files:
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(directory):
            raise ValueError(f"Extension asset escapes its web root: {candidate}")
        relative = candidate.relative_to(directory).as_posix().encode("utf-8")
        body = resolved.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(body).to_bytes(8, "big"))
        digest.update(body)
    return digest.hexdigest()


def _content_digest(body: bytes) -> bytes:
    return hashlib.blake2b(body, digest_size=16).digest()


def _response_range(body: bytes, value: str | None) -> tuple[bytes, int, dict[str, str]]:
    if value is None:
        return body, 200, {}
    if not value.startswith("bytes=") or "," in value:
        raise ValueError("Unsupported byte range")
    start_value, separator, end_value = value.removeprefix("bytes=").partition("-")
    if not separator or (not start_value and not end_value) or not body:
        raise ValueError("Invalid byte range")
    if not start_value:
        suffix = int(end_value)
        if suffix <= 0:
            raise ValueError("Invalid byte range")
        start = max(0, len(body) - suffix)
        end = len(body) - 1
    else:
        start = int(start_value)
        end = int(end_value) if end_value else len(body) - 1
        if start < 0 or start >= len(body) or end < start:
            raise ValueError("Unsatisfiable byte range")
        end = min(end, len(body) - 1)
    return (
        body[start : end + 1],
        206,
        {hdrs.CONTENT_RANGE: f"bytes {start}-{end}/{len(body)}"},
    )


@dataclass(frozen=True)
class ExtensionContentManifest:
    revision: str
    files: dict[str, bytes]


class ExtensionContentIndex:
    """Current manifests used by `/extensions` and immutable file reads."""

    def __init__(self, extension_roots: dict[str, str]):
        self.extension_roots = extension_roots
        self._manifests: dict[str, ExtensionContentManifest] = {}

    def refresh(self, pack: str) -> ExtensionContentManifest:
        root = Path(self.extension_roots[pack]).resolve(strict=True)
        files: dict[str, bytes] = {}
        revision = hashlib.blake2b(digest_size=CONTENT_REVISION_HEX_LENGTH // 2)
        candidates = sorted(
            (candidate for candidate in root.rglob("*") if candidate.is_file()),
            key=lambda candidate: candidate.relative_to(root).as_posix(),
        )
        for candidate in candidates:
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise ValueError(f"Extension asset escapes its web root: {candidate}")
            relative = candidate.relative_to(root).as_posix()
            relative_bytes = relative.encode("utf-8")
            body = resolved.read_bytes()
            body_digest = _content_digest(body)
            files[relative] = body_digest
            revision.update(len(relative_bytes).to_bytes(4, "big"))
            revision.update(relative_bytes)
            revision.update(len(body).to_bytes(8, "big"))
            revision.update(body)
        manifest = ExtensionContentManifest(revision.hexdigest(), files)
        self._manifests[pack] = manifest
        return manifest

    def get(self, pack: str) -> ExtensionContentManifest:
        return self._manifests.get(pack) or self.refresh(pack)


def content_scoped_pack(pack: str, revision: str) -> str:
    """Encode a pack name and append its validated content revision."""
    if len(revision) != CONTENT_REVISION_HEX_LENGTH or any(
        char not in "0123456789abcdef" for char in revision
    ):
        raise ValueError("Invalid extension content revision")
    # quote() escapes '@', reserving the raw marker for server-generated scope.
    return f"{quote(pack, safe='')}{CONTENT_SCOPE_MARKER}{revision}"


def parse_content_scoped_pack(segment: str) -> tuple[str, str] | None:
    """Split a decoded pack scope from the right, if it has a valid revision."""
    pack, marker, revision = segment.rpartition(CONTENT_SCOPE_MARKER)
    if not marker or not pack:
        return None
    if len(revision) != CONTENT_REVISION_HEX_LENGTH or any(
        char not in "0123456789abcdef" for char in revision
    ):
        return None
    return pack, revision


def content_scoped_extension_handler(index: ExtensionContentIndex):
    """Serve a validated immutable custom-node asset from a content-scoped URL."""

    async def handler(request: web.Request) -> web.StreamResponse:
        parsed = parse_content_scoped_pack(request.match_info["pack_scope"])
        if parsed is None:
            return web.Response(status=404, headers={"Cache-Control": REFUSAL_CACHE})
        pack, requested_revision = parsed
        root_value = index.extension_roots.get(pack)
        if root_value is None:
            return web.Response(status=404, headers={"Cache-Control": REFUSAL_CACHE})

        try:
            root = Path(root_value).resolve(strict=True)
            manifest = index.get(pack)
            relative = request.match_info["path"]
            candidate = (root / relative).resolve(strict=True)
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise FileNotFoundError(relative)
            expected_digest = manifest.files.get(relative)
            body = candidate.read_bytes()
        except (FileNotFoundError, OSError, ValueError):
            return web.Response(status=404, headers={"Cache-Control": REFUSAL_CACHE})

        if (
            manifest.revision != requested_revision
            or expected_digest is None
            or _content_digest(body) != expected_digest
        ):
            return web.Response(status=404, headers={"Cache-Control": REFUSAL_CACHE})
        try:
            response_body, status, range_headers = _response_range(
                body, request.headers.get(hdrs.RANGE)
            )
        except (ValueError, OverflowError):
            return web.Response(
                status=416,
                headers={
                    "Cache-Control": REFUSAL_CACHE,
                    hdrs.CONTENT_RANGE: f"bytes */{len(body)}",
                },
            )
        content_type, _ = mimetypes.guess_type(candidate.name)
        return web.Response(
            body=response_body,
            status=status,
            content_type=content_type or "application/octet-stream",
            headers={
                "Cache-Control": IMMUTABLE_PRIVATE_CACHE,
                hdrs.ACCEPT_RANGES: "bytes",
                **range_headers,
            },
        )

    return handler
