import asyncio
from unittest.mock import AsyncMock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_api_nodes import nodes_meshy
from comfy_api_nodes.apis.meshy import (
    MeshyImageToModelRequest,
    MeshyModelResult,
    MeshyModelsUrls,
    MeshyMultiImageToModelRequest,
    MeshyTaskResponse,
    MeshyTextToModelRequest,
)


def _model_options(node) -> list[str]:
    for spec in node.define_schema().inputs:
        if spec.id == "model":
            return list(spec.options)
    raise AssertionError(f"No model input on {node.__name__}")


@pytest.mark.parametrize(
    "node",
    [
        nodes_meshy.MeshyTextToModelNode,
        nodes_meshy.MeshyImageToModelNode,
        nodes_meshy.MeshyMultiImageToModelNode,
    ],
)
def test_3d_generation_nodes_exclude_retiring_meshy_7(node):
    options = _model_options(node)
    assert options == ["latest", "meshy-7.5", "meshy-7.1", "meshy-6"]
    assert "meshy-7" not in options


def test_texture_and_refine_nodes_keep_meshy_7_texture_model():
    assert _model_options(nodes_meshy.MeshyRefineNode) == ["latest", "meshy-7.5", "meshy-7.1", "meshy-7", "meshy-6"]
    assert _model_options(nodes_meshy.MeshyTextureNode) == ["latest", "meshy-7", "meshy-6"]
    assert _model_options(nodes_meshy.MeshyTextureMultiViewNode) == ["meshy-7"]


def test_validate_ultra_mode():
    nodes_meshy.validate_ultra_mode("latest", True)
    nodes_meshy.validate_ultra_mode("meshy-7.5", True)
    nodes_meshy.validate_ultra_mode("meshy-7.1", True)
    nodes_meshy.validate_ultra_mode("meshy-6", False)
    with pytest.raises(ValueError, match="meshy-7.5, meshy-7.1 or latest"):
        nodes_meshy.validate_ultra_mode("meshy-6", True)
    with pytest.raises(ValueError, match="meshy-7.5, meshy-7.1 or latest"):
        nodes_meshy.validate_ultra_mode("meshy-7", True)


def _mock_meshy_pipeline(monkeypatch):
    sync = AsyncMock(return_value=MeshyTaskResponse(result="task-123"))
    poll = AsyncMock(
        return_value=MeshyModelResult(
            id="task-123",
            type="text-to-3d",
            model_urls=MeshyModelsUrls(
                glb="https://example.com/model.glb",
                fbx="https://example.com/model.fbx",
            ),
            thumbnail_url="https://example.com/thumb.png",
            status="SUCCEEDED",
            progress=100,
        )
    )
    upload = AsyncMock(return_value=["https://example.com/input.png"])
    download = AsyncMock(side_effect=lambda url, fmt, **kw: f"{fmt}-file")
    monkeypatch.setattr(nodes_meshy, "sync_op", sync)
    monkeypatch.setattr(nodes_meshy, "poll_op", poll)
    monkeypatch.setattr(nodes_meshy, "upload_images_to_comfyapi", upload)
    monkeypatch.setattr(nodes_meshy, "download_url_to_file_3d", download)
    return sync, poll


def test_text_to_model_sends_geometry_resolution_for_ultra(monkeypatch):
    sync, poll = _mock_meshy_pipeline(monkeypatch)
    output = asyncio.run(
        nodes_meshy.MeshyTextToModelNode.execute(
            model="latest",
            prompt="a ceramic fox figurine",
            style="realistic",
            should_remesh={"should_remesh": "true", "topology": "triangle", "target_polycount": 30000},
            symmetry_mode="auto",
            pose_mode="",
            seed=1,
            ultra_mode=True,
            ultra_resolution="4k",
        )
    )

    request = sync.call_args.kwargs["data"]
    assert isinstance(request, MeshyTextToModelRequest)
    assert request.ai_model == "latest"
    assert request.geometry_resolution == "4k"
    assert "ultra_mode" not in request.model_dump()
    assert poll.call_args.args[1].path == "/proxy/meshy/openapi/v2/text-to-3d/task-123"
    assert output[1] == "task-123"


def test_image_to_model_sends_geometry_resolution_for_ultra(monkeypatch):
    sync, _ = _mock_meshy_pipeline(monkeypatch)
    asyncio.run(
        nodes_meshy.MeshyImageToModelNode.execute(
            model="latest",
            image=torch.zeros((1, 8, 8, 3)),
            should_remesh={"should_remesh": "false"},
            symmetry_mode="auto",
            should_texture={"should_texture": "false"},
            pose_mode="",
            seed=1,
            ultra_mode=True,
            ultra_resolution="2k",
        )
    )

    request = sync.call_args.kwargs["data"]
    assert isinstance(request, MeshyImageToModelRequest)
    assert request.ai_model == "latest"
    assert request.geometry_resolution == "2k"
    assert "ultra_mode" not in request.model_dump()


def test_multi_image_to_model_sends_geometry_resolution_for_ultra(monkeypatch):
    sync, _ = _mock_meshy_pipeline(monkeypatch)
    img = torch.zeros((1, 8, 8, 3))
    asyncio.run(
        nodes_meshy.MeshyMultiImageToModelNode.execute(
            model="latest",
            images={"image0": img, "image1": img},
            should_remesh={"should_remesh": "false"},
            symmetry_mode="auto",
            should_texture={"should_texture": "false"},
            pose_mode="",
            seed=1,
            ultra_mode=True,
            ultra_resolution="4k",
        )
    )

    request = sync.call_args.kwargs["data"]
    assert isinstance(request, MeshyMultiImageToModelRequest)
    assert request.ai_model == "latest"
    assert request.geometry_resolution == "4k"
    assert "ultra_mode" not in request.model_dump()
