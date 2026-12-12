"""Unit tests for RFC 2183 / RFC 6266 Content-Disposition header formatting on /view."""

import ast
from email.message import EmailMessage
from pathlib import Path

import pytest

import folder_paths


def _parse_content_disposition(header_value: str) -> tuple[str | None, str | None]:
    msg = EmailMessage()
    msg["Content-Disposition"] = header_value
    return msg.get_content_disposition(), msg.get_filename()


def test_inline_ascii_filename():
    header = folder_paths.build_content_disposition("vace14b_00003.mp4")
    assert header == 'inline; filename="vace14b_00003.mp4"'
    assert _parse_content_disposition(header) == ("inline", "vace14b_00003.mp4")


def test_attachment_ascii_filename():
    header = folder_paths.build_content_disposition("report.html", disposition="attachment")
    assert header == 'attachment; filename="report.html"'
    assert _parse_content_disposition(header) == ("attachment", "report.html")


def test_escapes_quotes_and_backslashes():
    filename = 'my "quoted" \\file; (1).png'
    header = folder_paths.build_content_disposition(filename)
    assert header.startswith("inline; ")
    assert _parse_content_disposition(header) == ("inline", filename)


def test_non_ascii_filename_includes_rfc5987_parameter():
    filename = "测试_café.png"
    header = folder_paths.build_content_disposition(filename)
    assert header.isascii()
    assert header == (
        'inline; filename="___caf_.png"; '
        "filename*=UTF-8''%E6%B5%8B%E8%AF%95_caf%C3%A9.png"
    )
    msg = EmailMessage()
    msg["Content-Disposition"] = header
    assert msg.get_content_disposition() == "inline"
    params = dict(msg.get_params(header="Content-Disposition"))
    assert params["filename"] == "___caf_.png"
    # Verify filename* parses cleanly as RFC 2231/5987 when passed without the legacy fallback
    msg_ext = EmailMessage()
    msg_ext["Content-Disposition"] = "inline; " + header.split("; ", 2)[2]
    assert msg_ext.get_filename() == filename


def test_strips_control_characters():
    header = folder_paths.build_content_disposition("ok\r\nX-Injected: 1\x00\x7f.png")
    assert "\r" not in header
    assert "\n" not in header
    assert "\x00" not in header
    assert "\x7f" not in header
    assert _parse_content_disposition(header) == ("inline", "okX-Injected: 1.png")


def test_rejects_invalid_disposition_type():
    with pytest.raises(ValueError, match="Unsupported Content-Disposition type"):
        folder_paths.build_content_disposition("image.png", disposition="invalid")  # type: ignore[arg-type]


def test_view_image_uses_build_content_disposition_on_all_branches():
    """Verify server.py view_image delegates all Content-Disposition headers to the helper."""
    server_path = Path(folder_paths.__file__).resolve().parent / "server.py"
    tree = ast.parse(server_path.read_text(encoding="utf-8"))

    view_image_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "view_image"
    ]
    assert len(view_image_nodes) == 1
    view_image_fn = view_image_nodes[0]

    cd_calls = [
        node
        for node in ast.walk(view_image_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "build_content_disposition"
    ]
    # preview, channel=rgb, channel=a, and default FileResponse branch
    assert len(cd_calls) == 4
