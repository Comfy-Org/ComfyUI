import contextlib
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>'
XML_SVG = b'\xef\xbb\xbf<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"></svg>'
COMMENT_FIRST_SVG = b"<!-- Generator: Adobe Illustrator -->\n<svg/>"
DOCTYPE_SUBSET_SVG = b'<?xml version="1.0"?>\n<!DOCTYPE x [ <!ENTITY a "b"> ]>\n<svg/>'
LONG_PROLOG_SVG = b'<?xml version="1.0"?><!-- ' + b"licence " * 1500 + b"-->\n<svg/>"
LATER_LINE_SVG = b'<?xml version="1.0"?>\n<html>\n<svg width="8" height="8"></svg>\n'
COMMENT_THEN_TEXT_SVG = b"<!-- c -->\nhello\n<svg></svg>\n"
WHITESPACE_PADDED_SVG = b" " * 9000 + b"<svg></svg>"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return server_socket.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    base = tmp_path_factory.mktemp("comfy")
    for directory in ("models", "custom_nodes", "input", "output", "temp", "user"):
        (base / directory).mkdir()
    port = _free_port()
    process = subprocess.Popen(
        [sys.executable, "main.py", f"--base-directory={base}", "--listen", "127.0.0.1", "--port", str(port), "--cpu"],
        cwd=Path(__file__).resolve().parents[2],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError(f"Server exited with {process.returncode}")
        try:
            if requests.get(f"{base_url}/system_stats", timeout=1).status_code == 200:
                break
        except requests.ConnectionError:
            pass
        time.sleep(0.25)
    else:
        raise RuntimeError("Server did not start")
    yield base_url, base / "input"
    process.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=15)


@pytest.mark.parametrize(
    "filename,content,content_type",
    [
        ("vector.svg", SVG, "image/svg+xml"),
        ("vector.SVG", SVG, "application/octet-stream"),
        ("vector.svgz", b"\x1f\x8b", "application/octet-stream"),
        ("renamed.png", SVG, "image/svg+xml"),
        ("renamed.png", SVG, "image/png"),
        ("renamed.png", XML_SVG, "image/png"),
        ("comment.png", COMMENT_FIRST_SVG, "image/png"),
        ("subset.png", DOCTYPE_SUBSET_SVG, "image/png"),
        ("long.png", LONG_PROLOG_SVG, "image/png"),
        ("later.png", LATER_LINE_SVG, "image/png"),
        ("text.png", COMMENT_THEN_TEXT_SVG, "image/png"),
        ("formfeed.png", b"\x0c<svg></svg>", "image/png"),
        ("vtab.png", b"\x0b<svg></svg>", "image/png"),
        ("padded.bin", WHITESPACE_PADDED_SVG, "application/octet-stream"),
        ("vector.svg.", b'<?xml version="1.0"?><svg/>', "image/png"),
    ],
)
def test_svg_upload_is_rejected(server, filename, content, content_type):
    base_url, input_dir = server
    resp = requests.post(f"{base_url}/upload/image", files={"image": (filename, content, content_type)}, timeout=10)

    assert resp.status_code == 415
    assert "SVG" in resp.reason
    assert "SVG" in resp.text
    assert not (input_dir / filename).exists()


@pytest.mark.parametrize(
    "filename,content,content_type",
    [
        ("photo.png", b"\x89PNG\r\n\x1a\nnot-really-a-png", "image/png"),
        ("notes.txt", b"plain text that mentions <svg> later on", "text/plain"),
        ("data.xml", b'<?xml version="1.0"?><root/>', "application/xml"),
        ("page.html", b"<!-- note --><!DOCTYPE html><html></html>", "text/html"),
        ("open.txt", b"<!-- never closed", "text/plain"),
        ("big.xml", b'<?xml version="1.0"?><!-- ' + b"x" * 9000 + b" --><root/>", "application/xml"),
        ("inline.txt", b"<?xml version=\"1.0\"?><root>text <svg/> inline</root>", "text/plain"),
    ],
)
def test_non_svg_upload_is_accepted(server, filename, content, content_type):
    base_url, input_dir = server
    resp = requests.post(f"{base_url}/upload/image", files={"image": (filename, content, content_type)}, timeout=10)

    assert resp.status_code == 200
    assert (input_dir / resp.json()["name"]).read_bytes() == content
