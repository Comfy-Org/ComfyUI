import torch
import safetensors.torch

import comfy.utils


def _make_file(tmp_path):
    sd = {
        "a": torch.arange(5_000_000, dtype=torch.float32),  # spans several prefetch chunks
        "b": torch.randn(3, 7, dtype=torch.float16),
        "empty": torch.empty(0, dtype=torch.float32),
    }
    path = tmp_path / "model.safetensors"
    safetensors.torch.save_file(sd, str(path))
    return str(path), sd


def test_prefetch_file_reads_whole_file(tmp_path, monkeypatch):
    path, _ = _make_file(tmp_path)
    monkeypatch.setattr(comfy.utils, "_PREFETCH_CHUNK", 1 << 20)
    comfy.utils.prefetch_file(path, threads=4)  # must not raise
    comfy.utils.prefetch_file(path, threads=4)  # second pass hits the cached-chunk probe


def test_prefetch_file_handles_empty_file(tmp_path):
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    comfy.utils.prefetch_file(str(path), threads=4)


def test_load_torch_file_with_prefetch_matches(tmp_path, monkeypatch):
    path, expected = _make_file(tmp_path)
    calls = []
    real_prefetch = comfy.utils.prefetch_file
    monkeypatch.setattr(comfy.utils, "prefetch_file", lambda p, t: (calls.append((p, t)), real_prefetch(p, t)))

    monkeypatch.setattr(comfy.utils.args, "parallel_safetensors_prefetch", 0)
    comfy.utils.load_torch_file(path)
    assert calls == []

    monkeypatch.setattr(comfy.utils.args, "parallel_safetensors_prefetch", 8)
    sd = comfy.utils.load_torch_file(path)
    assert calls == [(path, 8)]
    assert sd.keys() == expected.keys()
    for k, v in expected.items():
        assert torch.equal(sd[k], v)
