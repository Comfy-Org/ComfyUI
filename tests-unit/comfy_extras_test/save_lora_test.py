from comfy.cli_args import args
args.cpu = True

import torch
import safetensors.torch
import pytest

import folder_paths
from comfy_extras import nodes_train


def _setup(tmp_path, monkeypatch):
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(out_dir))
    lora = {"a.lora_down.weight": torch.ones(2, 2), "a.lora_up.weight": torch.zeros(2, 2)}
    return out_dir, lora


def test_save_lora_reports_saved_file(tmp_path, monkeypatch):
    out_dir, lora = _setup(tmp_path, monkeypatch)

    out = nodes_train.SaveLoRA.execute(lora, "loras/test_lora")

    assert out.ui == {"files": [{"filename": "test_lora_00001_.safetensors", "subfolder": "loras", "type": "output", "tags": ["models", "loras"]}]}
    assert out.result is None
    saved = safetensors.torch.load_file(str(out_dir / "loras" / "test_lora_00001_.safetensors"))
    assert set(saved) == set(lora)
    for key, value in lora.items():
        assert torch.equal(saved[key], value)


def test_save_lora_steps_name(tmp_path, monkeypatch):
    out_dir, lora = _setup(tmp_path, monkeypatch)

    out = nodes_train.SaveLoRA.execute(lora, "loras/test_lora", steps=10)

    assert out.ui is not None
    assert out.ui["files"][0]["filename"] == "test_lora_10_steps_00001_.safetensors"
    assert (out_dir / "loras" / "test_lora_10_steps_00001_.safetensors").is_file()


def test_save_lora_refuses_prefix_outside_output(tmp_path, monkeypatch):
    _, lora = _setup(tmp_path, monkeypatch)

    with pytest.raises(Exception, match="Saving image outside the output folder is not allowed"):
        nodes_train.SaveLoRA.execute(lora, "../escape/x")

    assert not (tmp_path / "escape").exists()
    assert list(tmp_path.rglob("*.safetensors")) == []


def _lora(value):
    return {"a.lora_down.weight": torch.full((2, 2), float(value))}


def _assert_holds(path, value):
    assert torch.equal(safetensors.torch.load_file(str(path))["a.lora_down.weight"], torch.full((2, 2), float(value)))


def test_save_lora_steps_counter_increments(tmp_path, monkeypatch):
    out_dir, _ = _setup(tmp_path, monkeypatch)

    names = [nodes_train.SaveLoRA.execute(_lora(i), "loras/test_lora", steps=16).ui["files"][0]["filename"] for i in range(3)]

    assert names == [f"test_lora_16_steps_{c:05}_.safetensors" for c in (1, 2, 3)]
    for i, name in enumerate(names):
        _assert_holds(out_dir / "loras" / name, i)


@pytest.mark.parametrize("steps, stem", [(None, "ComfyUI_trained_lora"), (16, "ComfyUI_trained_lora_16_steps")])
def test_save_lora_empty_prefix_uses_default_name(tmp_path, monkeypatch, steps, stem):
    out_dir, _ = _setup(tmp_path, monkeypatch)

    files = [nodes_train.SaveLoRA.execute(_lora(i), "", steps=steps).ui["files"][0] for i in range(2)]

    names = [f"{stem}_{c:05}_.safetensors" for c in (1, 2)]
    assert files == [{"filename": name, "subfolder": "", "type": "output", "tags": ["models", "loras"]} for name in names]
    assert sorted(p.name for p in out_dir.iterdir()) == names
    for i, name in enumerate(names):
        _assert_holds(out_dir / name, i)


def test_save_lora_directory_prefix_uses_default_name(tmp_path, monkeypatch):
    out_dir, lora = _setup(tmp_path, monkeypatch)

    out = nodes_train.SaveLoRA.execute(lora, "loras/")

    assert out.ui == {"files": [{"filename": "ComfyUI_trained_lora_00001_.safetensors", "subfolder": "loras", "type": "output", "tags": ["models", "loras"]}]}
    assert (out_dir / "loras" / "ComfyUI_trained_lora_00001_.safetensors").is_file()


@pytest.mark.parametrize("steps, stem", [(None, "ComfyUI_trained_lora"), (16, "ComfyUI_trained_lora_16_steps")])
def test_save_lora_parent_dir_prefix_uses_default_name(tmp_path, monkeypatch, steps, stem):
    out_dir, _ = _setup(tmp_path, monkeypatch)

    files = [nodes_train.SaveLoRA.execute(_lora(i), "run/..", steps=steps).ui["files"][0] for i in range(2)]

    names = [f"{stem}_{c:05}_.safetensors" for c in (1, 2)]
    assert files == [{"filename": name, "subfolder": "", "type": "output", "tags": ["models", "loras"]} for name in names]
    assert sorted(p.name for p in out_dir.iterdir()) == names
    for i, name in enumerate(names):
        _assert_holds(out_dir / name, i)


def test_save_lora_nested_parent_dir_prefix_uses_default_name(tmp_path, monkeypatch):
    out_dir, lora = _setup(tmp_path, monkeypatch)

    out = nodes_train.SaveLoRA.execute(lora, "loras/run/..")

    assert out.ui == {"files": [{"filename": "ComfyUI_trained_lora_00001_.safetensors", "subfolder": "loras", "type": "output", "tags": ["models", "loras"]}]}
    assert (out_dir / "loras" / "ComfyUI_trained_lora_00001_.safetensors").is_file()


@pytest.mark.parametrize("steps", [None, 16])
def test_save_lora_refuses_parent_prefix(tmp_path, monkeypatch, steps):
    _, lora = _setup(tmp_path, monkeypatch)

    with pytest.raises(Exception, match="Saving image outside the output folder is not allowed"):
        nodes_train.SaveLoRA.execute(lora, "..", steps=steps)

    assert list(tmp_path.rglob("*.safetensors")) == []
