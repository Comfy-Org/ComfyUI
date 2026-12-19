"""Tests for load_custom_node handling dangling symlinks and missing paths (#18171)."""

import asyncio
import logging
import os

from comfy.cli_args import args as cli_args
import torch

if not torch.cuda.is_available():
    cli_args.cpu = True

import nodes


def test_load_custom_node_skips_missing_path(tmp_path, caplog):
    missing = tmp_path / "does_not_exist"
    with caplog.at_level(logging.WARNING):
        result = asyncio.run(nodes.load_custom_node(str(missing)))

    assert result is False
    assert "Skipping invalid custom node path" in caplog.text


def test_load_custom_node_skips_dangling_symlink(
    tmp_path, monkeypatch, caplog
):
    link_path = tmp_path / "comfyui-ghost"
    target_path = tmp_path / "deleted-target"
    try:
        os.symlink(target_path, link_path)
    except OSError:
        monkeypatch.setattr(nodes.os.path, "isfile", lambda p: False)
        monkeypatch.setattr(nodes.os.path, "isdir", lambda p: False)
        monkeypatch.setattr(
            nodes.os.path, "islink", lambda p: p == str(link_path)
        )

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(nodes.load_custom_node(str(link_path)))

    assert result is False
    assert "Skipping broken symlink" in caplog.text
