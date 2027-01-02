import json
import struct

import pytest

from app.assets.services.metadata_extract import _read_safetensors_header


def _write_safetensors(path, header_bytes: bytes) -> str:
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)
    return str(path)


@pytest.mark.parametrize("payload", ["[]", "42", '"text"', "true", "null"])
def test_read_safetensors_header_rejects_non_dict_json(tmp_path, payload):
    file_path = _write_safetensors(tmp_path / "bad.safetensors", payload.encode("utf-8"))
    assert _read_safetensors_header(file_path) is None


def test_read_safetensors_header_returns_dict_for_valid_header(tmp_path):
    header = {"__metadata__": {"base_model": "sdxl"}}
    file_path = _write_safetensors(
        tmp_path / "good.safetensors", json.dumps(header).encode("utf-8")
    )
    assert _read_safetensors_header(file_path) == header
