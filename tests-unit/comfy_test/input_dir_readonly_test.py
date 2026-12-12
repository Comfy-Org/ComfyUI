"""Regression tests ensuring schema discovery never writes to input_dir."""

import errno
import os

import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths
from comfy_extras.nodes_audio import LoadAudio
from comfy_extras.nodes_load_3d import Load3D, Load3DAdvanced


def test_define_schema_handles_missing_readonly_input_dir(tmp_path, monkeypatch):
    readonly_input = tmp_path / "readonly_input"

    def fail_makedirs(*args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system", str(args[0]) if args else "")

    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(readonly_input))
    monkeypatch.setattr(os, "makedirs", fail_makedirs)

    schema_3d = Load3D.define_schema()
    schema_3d_adv = Load3DAdvanced.define_schema()
    schema_audio = LoadAudio.define_schema()

    assert schema_3d.inputs[0].options == ["none"]
    assert schema_3d_adv.inputs[0].options == ["none"]
    assert schema_audio.inputs[0].options == []


def test_define_schema_lists_existing_input_files_without_makedirs(tmp_path, monkeypatch):
    input_root = tmp_path / "input"
    dir_3d = input_root / "3d"
    dir_3d.mkdir(parents=True)
    (dir_3d / "scene.glb").write_bytes(b"glb")
    (input_root / "clip.wav").write_bytes(b"RIFF")

    def fail_makedirs(*args, **kwargs):
        raise AssertionError(f"Unexpected os.makedirs call: {args} {kwargs}")

    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(input_root))
    monkeypatch.setattr(os, "makedirs", fail_makedirs)

    schema_3d = Load3D.define_schema()
    schema_3d_adv = Load3DAdvanced.define_schema()
    schema_audio = LoadAudio.define_schema()

    assert schema_3d.inputs[0].options == ["none", "3d/scene.glb"]
    assert schema_3d_adv.inputs[0].options == ["none", "3d/scene.glb"]
    assert schema_audio.inputs[0].options == ["clip.wav"]
