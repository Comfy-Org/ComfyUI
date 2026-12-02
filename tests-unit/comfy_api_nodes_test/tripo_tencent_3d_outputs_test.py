import asyncio
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths  # noqa: E402
from comfy_api.latest import IO, Types  # noqa: E402
from comfy_api_nodes import nodes_hunyuan3d, nodes_tripo  # noqa: E402
from comfy_api_nodes.apis.hunyuan3d import Hunyuan3D36Result, ResultFile3D  # noqa: E402
from comfy_execution.graph import DynamicPrompt  # noqa: E402
from comfy_extras.nodes_save_3d import SaveGLB  # noqa: E402

IMAGE = torch.zeros(1, 64, 64, 3)


@pytest.fixture
def output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path))
    monkeypatch.setattr(args, "disable_metadata", True)
    monkeypatch.setattr(SaveGLB, "hidden", IO.HiddenHolder.from_dict({}))
    return tmp_path


def saved_files(output_dir, model):
    SaveGLB.execute(model, "3d/test")
    return sorted(p.name for p in (output_dir / "3d").iterdir())


def file_3d(file_format):
    return Types.File3D(BytesIO(f"{file_format} bytes".encode()), file_format)


def fake_tripo(monkeypatch, url):
    async def sync_op(*_args, **_kwargs):
        return None

    async def poll_task(*_args, **_kwargs):
        return SimpleNamespace(data=SimpleNamespace(task_id="task", output=SimpleNamespace(model_url=url)))

    async def download(_url, file_format, **_kwargs):
        return file_3d(file_format)

    async def upload(*_args, **_kwargs):
        return ["https://example.com/image.png"]

    monkeypatch.setattr(nodes_tripo, "sync_op", sync_op)
    monkeypatch.setattr(nodes_tripo, "poll_task", poll_task)
    monkeypatch.setattr(nodes_tripo, "download_url_to_file_3d", download)
    monkeypatch.setattr(nodes_tripo, "upload_images_to_comfyapi", upload)


def tripo_image_to_model(monkeypatch, url, quad):
    fake_tripo(monkeypatch, url)
    return asyncio.run(nodes_tripo.TripoImageToModelNode.execute(image=IMAGE, quad=quad)).result


def test_tripo_glb_fills_the_fbx_output(monkeypatch, output_dir):
    _, _, glb, fbx = tripo_image_to_model(monkeypatch, "https://example.com/model.glb", quad=False)
    assert glb is fbx and fbx.format == "glb"
    assert saved_files(output_dir, fbx) == ["test_00001_.glb"]


def test_tripo_fbx_fills_the_glb_output(monkeypatch, output_dir):
    _, _, glb, fbx = tripo_image_to_model(monkeypatch, "https://example.com/model.fbx", quad=True)
    assert glb is fbx and glb.format == "fbx"
    assert saved_files(output_dir, glb) == ["test_00001_.fbx"]


def test_tripo_unexpected_format_still_raises(monkeypatch):
    with pytest.raises(RuntimeError, match="Tripo returned a file of type OBJ"):
        tripo_image_to_model(monkeypatch, "https://example.com/model.obj", quad=False)


def test_p_series_with_quad_off_feeds_save_on_its_fbx_output(monkeypatch, output_dir):
    fake_tripo(monkeypatch, "https://example.com/model.glb")
    node = nodes_tripo.TripoPSeriesImageToModelNode
    prompt = {
        "1": {"class_type": node.__name__, "inputs": {}},
        "2": {"class_type": "SaveGLB", "inputs": {"mesh": ["1", 2], "filename_prefix": "3d/test"}},
    }
    hidden = IO.HiddenHolder.from_dict({IO.Hidden.unique_id: "1", IO.Hidden.dynprompt: DynamicPrompt(prompt)})
    monkeypatch.setattr(node, "hidden", hidden)
    model = {
        "model": next(iter(nodes_tripo.P_SERIES_MODELS)),
        "image": IMAGE,
        "quad": False,
        "face_limit": -1,
        "model_seed": 42,
        "compress_geometry": False,
        "texture": "none",
        "export_uv": False,
        "enable_image_autofix": False,
    }
    _, glb, fbx = asyncio.run(node.execute(model=model)).result
    assert glb is fbx
    assert saved_files(output_dir, fbx) == ["test_00001_.glb"]


def fake_tencent(monkeypatch, file_types):
    async def sync_op(*_args, **_kwargs):
        return SimpleNamespace(Error=None, JobId="job")

    async def poll_op(*_args, **_kwargs):
        return SimpleNamespace(
            ResultFile3Ds=[ResultFile3D(Type=t, Url=f"https://example.com/model.{t}") for t in file_types]
        )

    async def download(_url, file_format, **_kwargs):
        return file_3d(file_format)

    async def extract_obj_zip(_url):
        return nodes_hunyuan3d.ObjZipResult(obj=file_3d("obj"), texture=IMAGE)

    async def upload(*_args, **_kwargs):
        return "https://example.com/image.webp"

    monkeypatch.setattr(nodes_hunyuan3d, "sync_op", sync_op)
    monkeypatch.setattr(nodes_hunyuan3d, "poll_op", poll_op)
    monkeypatch.setattr(nodes_hunyuan3d, "download_url_to_file_3d", download)
    monkeypatch.setattr(nodes_hunyuan3d, "download_and_extract_obj_zip", extract_obj_zip)
    monkeypatch.setattr(nodes_hunyuan3d, "upload_image_to_comfyapi", upload)


def tencent_text_to_model(monkeypatch, file_types):
    fake_tencent(monkeypatch, file_types)
    return asyncio.run(
        nodes_hunyuan3d.TencentTextToModelNode.execute(
            model="3.0", prompt="a fennec plush", face_count=500000, generate_type={"generate_type": "Geometry"}, seed=0
        )
    ).result


def tencent_image_to_model(monkeypatch, file_types):
    fake_tencent(monkeypatch, file_types)
    return asyncio.run(
        nodes_hunyuan3d.TencentImageToModelNode.execute(
            model="3.0", image=torch.zeros(1, 128, 128, 3), face_count=500000, generate_type={"generate_type": "Geometry"}, seed=0
        )
    ).result


def hy3d36_output(file_types):
    result = Hunyuan3D36Result(data=[{"type": t, "url": f"https://example.com/model.{t}"} for t in file_types])
    return asyncio.run(nodes_hunyuan3d._hy3d36_node_output(result)).args


@pytest.fixture
def fake_hy3d36_downloads(monkeypatch):
    fake_tencent(monkeypatch, [])


@pytest.mark.parametrize("run", [tencent_text_to_model, tencent_image_to_model])
def test_tencent_without_obj_fills_the_obj_output(monkeypatch, output_dir, run):
    _, glb, obj, *_ = run(monkeypatch, ["GLB"])
    assert obj is glb
    assert saved_files(output_dir, obj) == ["test_00001_.glb"]


@pytest.mark.parametrize("run", [tencent_text_to_model, tencent_image_to_model])
def test_tencent_with_obj_keeps_the_obj_file(monkeypatch, run):
    _, glb, obj, *_ = run(monkeypatch, ["GLB", "OBJ"])
    assert glb.format == "glb" and obj.format == "obj"


def test_hy3d36_without_obj_fills_the_obj_output(fake_hy3d36_downloads, output_dir):
    glb, obj, *_ = hy3d36_output(["GLB"])
    assert obj is glb
    assert saved_files(output_dir, obj) == ["test_00001_.glb"]


def test_hy3d36_with_obj_keeps_the_obj_file(fake_hy3d36_downloads):
    glb, obj, *_ = hy3d36_output(["GLB", "OBJ"])
    assert glb.format == "glb" and obj.format == "obj"
