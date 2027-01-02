from __future__ import annotations

import ast
import importlib
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import time

import folder_paths
from app import governance


def _load_execute_prestartup_script():
    main_path = Path(__file__).resolve().parents[1] / "main.py"
    module = ast.parse(main_path.read_text(), filename=str(main_path))
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "execute_prestartup_script")
    compiled = compile(ast.Module(body=[function], type_ignores=[]), filename=str(main_path), mode="exec")
    namespace = {
        "args": SimpleNamespace(disable_all_custom_nodes=False, whitelist_custom_nodes=[], enable_manager=False),
        "folder_paths": folder_paths,
        "governance": governance,
        "importlib": importlib,
        "logging": logging,
        "os": os,
        "time": time,
    }
    exec(compiled, namespace)  # noqa: S102 - trusted AST extracted from main.py itself, not external input
    return namespace["execute_prestartup_script"]


def _load_prestartup_script_for_paths(monkeypatch, custom_nodes_paths: list[str]):
    monkeypatch.setattr(
        folder_paths,
        "get_folder_paths",
        lambda name: list(custom_nodes_paths) if name == "custom_nodes" else [],
    )
    return _load_execute_prestartup_script()


def _make_pack(root: Path, name: str) -> Path:
    pack = root / name
    pack.mkdir(parents=True)
    (pack / "prestartup_script.py").write_text("VALUE = 1\n")
    return pack


def test_execute_prestartup_script_handles_empty_custom_nodes_paths(monkeypatch):
    execute_prestartup_script = _load_prestartup_script_for_paths(monkeypatch, [])

    execute_prestartup_script()


def test_execute_prestartup_script_keeps_all_timing_entries(monkeypatch, tmp_path):
    first_custom_nodes = tmp_path / "custom_nodes_1"
    second_custom_nodes = tmp_path / "custom_nodes_2"
    pack_one = _make_pack(first_custom_nodes, "pack_one")
    pack_two = _make_pack(second_custom_nodes, "pack_two")

    execute_prestartup_script = _load_prestartup_script_for_paths(monkeypatch, [str(first_custom_nodes), str(second_custom_nodes)])

    messages: list[str] = []
    monkeypatch.setattr(logging, "info", lambda message, *args, **kwargs: messages.append(message))

    execute_prestartup_script()

    joined = "\n".join(messages)
    assert str(pack_one) in joined
    assert str(pack_two) in joined


def test_debug_hang_interval_reports_a_waiting_custom_node(tmp_path):
    (tmp_path / "custom_nodes" / "slow_café").mkdir(parents=True)
    # Take the name as the filesystem lists it: HFS+ stores it decomposed, and
    # the traceback shows that form.
    (pack,) = (tmp_path / "custom_nodes").iterdir()
    script = pack / "prestartup_script.py"
    script.write_text("import time\ntime.sleep(3)\nraise SystemExit(0)\n")
    # main.py reads extra_model_paths.yaml beside itself even with --base-directory.
    root = Path(__file__).resolve().parents[1]
    main = tmp_path / "main.py"
    shutil.copyfile(root / "main.py", main)
    result = subprocess.run(
        [sys.executable, str(main), "--cpu", "--offline", "--base-directory", str(tmp_path),
         "--debug-hang-interval", "1", "--disable-all-custom-nodes",
         "--whitelist-custom-nodes", pack.name],
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True, text=True, timeout=90, check=True,
    )

    traceback_path = str(script).encode("ascii", "backslashreplace").decode("ascii")
    assert result.stderr.count(f'File "{traceback_path}", line 2') >= 2
