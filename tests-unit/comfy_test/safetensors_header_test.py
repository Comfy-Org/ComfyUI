import json
import struct

from comfy.utils import safetensors_header


def write_file(tmp_path, data):
    path = tmp_path / "model.safetensors"
    path.write_bytes(data)
    return str(path)


def test_empty_file(tmp_path):
    assert safetensors_header(write_file(tmp_path, b"")) is None


def test_file_shorter_than_length_prefix(tmp_path):
    assert safetensors_header(write_file(tmp_path, b"abc")) is None


def test_zero_length_header(tmp_path):
    assert safetensors_header(write_file(tmp_path, struct.pack("<Q", 0))) is None


def test_truncated_header(tmp_path):
    header = json.dumps({"__metadata__": {"a": "b"}}).encode()
    data = struct.pack("<Q", len(header)) + header[:5]
    assert safetensors_header(write_file(tmp_path, data)) is None


def test_header_over_max_size(tmp_path):
    header = json.dumps({"__metadata__": {"a": "b"}}).encode()
    data = struct.pack("<Q", len(header)) + header
    assert safetensors_header(write_file(tmp_path, data), max_size=4) is None


def test_valid_header(tmp_path):
    header = json.dumps({"__metadata__": {"a": "b"}}).encode()
    data = struct.pack("<Q", len(header)) + header
    assert safetensors_header(write_file(tmp_path, data)) == header
