import logging
import math

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
import folder_paths
import nodes
from comfy_api.latest import io
from comfy_execution.graph import DynamicPrompt
from comfy_extras.nodes_audio import LoadAudio
from comfy_extras.nodes_video import LoadVideo
from comfy_extras.nodes_webcam import WebcamCapture


class _AnyStringSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"default": "example.png"})}}

    RETURN_TYPES = ("*",)
    FUNCTION = "run"

    def run(self, value):
        return (value,)


class _AnySink(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="_AnySink",
            inputs=[io.AnyType.Input("value")],
            outputs=[],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, value):
        return io.NodeOutput()


def test_exists_annotated_filepath_non_string_returns_false():
    assert folder_paths.exists_annotated_filepath(None) is False
    assert folder_paths.exists_annotated_filepath(123) is False


@pytest.mark.parametrize(
    "loader_cls,validate_attr,is_changed_attr,extra_is_changed_args,expected_prefix",
    [
        (nodes.LoadImage, "VALIDATE_INPUTS", "IS_CHANGED", (), "Invalid image file:"),
        (nodes.LoadImageMask, "VALIDATE_INPUTS", "IS_CHANGED", ("alpha",), "Invalid image file:"),
        (nodes.LoadImageOutput, "VALIDATE_INPUTS", "IS_CHANGED", (), "Invalid image file:"),
        (WebcamCapture, "VALIDATE_INPUTS", "IS_CHANGED", (0, 0, True), "Invalid image file:"),
        (nodes.LoadLatent, "VALIDATE_INPUTS", "IS_CHANGED", (), "Invalid latent file:"),
        (LoadAudio, "validate_inputs", "fingerprint_inputs", (), "Invalid audio file:"),
        (LoadVideo, "validate_inputs", "fingerprint_inputs", (), "Invalid video file:"),
    ],
)
def test_loader_nodes_handle_none_and_invalid_values(
    loader_cls, validate_attr, is_changed_attr, extra_is_changed_args, expected_prefix
):
    validate_fn = getattr(loader_cls, validate_attr)
    is_changed_fn = getattr(loader_cls, is_changed_attr)

    assert validate_fn(None) is True
    assert math.isnan(is_changed_fn(None, *extra_is_changed_args))

    missing_result = validate_fn("definitely_missing_file_11017.bin")
    assert isinstance(missing_result, str)
    assert missing_result.startswith(expected_prefix)

    non_str_result = validate_fn(12345)
    assert isinstance(non_str_result, str)
    assert non_str_result.startswith(expected_prefix)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "class_type,loader_cls,input_key,extra_inputs,sample_filename",
    [
        ("LoadImage", nodes.LoadImage, "image", {}, "sample.png"),
        ("LoadImageMask", nodes.LoadImageMask, "image", {"channel": "alpha"}, "sample.png"),
        ("LoadImageOutput", nodes.LoadImageOutput, "image", {}, "sample.png"),
        ("LoadLatent", nodes.LoadLatent, "latent", {}, "sample.latent"),
        ("LoadAudio", LoadAudio, "audio", {}, "sample.wav"),
        ("LoadVideo", LoadVideo, "file", {}, "sample.mp4"),
    ],
)
async def test_dynamically_linked_loader_validates_and_fingerprints_cleanly(
    monkeypatch, caplog, class_type, loader_cls, input_key, extra_inputs, sample_filename
):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "_AnyStringSource", _AnyStringSource)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "_AnySink", _AnySink)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, class_type, loader_cls)

    prompt = {
        "1": {"class_type": "_AnyStringSource", "inputs": {"value": sample_filename}},
        "2": {
            "class_type": class_type,
            "inputs": {input_key: ["1", 0], **extra_inputs},
        },
        "3": {"class_type": "_AnySink", "inputs": {"value": ["2", 0]}},
    }

    valid, _, good_outputs, node_errors = await execution.validate_prompt("linked-loader", prompt, None)
    assert valid is True, node_errors
    assert node_errors == {}
    assert good_outputs == ["3"]

    cache = execution.IsChangedCache("linked-loader", DynamicPrompt(prompt), None)
    with caplog.at_level(logging.WARNING):
        is_changed = await cache.get("2")
    assert isinstance(is_changed, list)
    assert len(is_changed) == 1
    assert math.isnan(is_changed[0])
    assert not any("NoneType" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "class_type,loader_cls,input_key,extra_inputs,sample_filename",
    [
        ("LoadImage", nodes.LoadImage, "image", {}, "sample.png"),
        ("LoadLatent", nodes.LoadLatent, "latent", {}, "sample.latent"),
        ("LoadAudio", LoadAudio, "audio", {}, "sample.wav"),
        ("LoadVideo", LoadVideo, "file", {}, "sample.mp4"),
    ],
)
async def test_static_loader_validation_still_rejects_missing_and_accepts_existing(
    monkeypatch, tmp_path, class_type, loader_cls, input_key, extra_inputs, sample_filename
):
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path))
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "_AnySink", _AnySink)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, class_type, loader_cls)

    missing_prompt = {
        "2": {
            "class_type": class_type,
            "inputs": {input_key: f"missing_{sample_filename}", **extra_inputs},
        },
        "3": {"class_type": "_AnySink", "inputs": {"value": ["2", 0]}},
    }
    valid, _, _, node_errors = await execution.validate_prompt("missing-static", missing_prompt, None)
    assert valid is False
    assert {e["type"] for e in node_errors["2"]["errors"]} == {"custom_validation_failed"}

    (tmp_path / sample_filename).write_bytes(b"test-bytes")
    existing_prompt = {
        "2": {
            "class_type": class_type,
            "inputs": {input_key: sample_filename, **extra_inputs},
        },
        "3": {"class_type": "_AnySink", "inputs": {"value": ["2", 0]}},
    }
    valid, _, good_outputs, node_errors = await execution.validate_prompt("existing-static", existing_prompt, None)
    assert valid is True, node_errors
    assert good_outputs == ["3"]

    cache = execution.IsChangedCache("existing-static", DynamicPrompt(existing_prompt), None)
    is_changed = await cache.get("2")
    assert isinstance(is_changed, list)
    assert len(is_changed) == 1
    assert not (isinstance(is_changed[0], float) and math.isnan(is_changed[0]))
