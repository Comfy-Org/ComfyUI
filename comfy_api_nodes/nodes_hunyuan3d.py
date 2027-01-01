import colorsys
import json
import struct
import zipfile
from io import BytesIO

import numpy as np
import torch
from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input, Types
from comfy_api_nodes.apis.hunyuan3d import (
    Hunyuan3D36GenerateType,
    Hunyuan3D36Request,
    Hunyuan3D36Result,
    Hunyuan3D36ViewImage,
    Hunyuan3DPolygenMeshRequest,
    Hunyuan3DPolygenMeshResult,
    Hunyuan3DTextureRequest,
    Hunyuan3DTextureUrl,
    Hunyuan3DUVFile,
    Hunyuan3DUVRequest,
    Hunyuan3DUVResult,
    Hunyuan3DViewImage,
    InputGenerateType,
    ResultFile3D,
    SmartTopologyRequest,
    TaskFile3DInput,
    TextureEditTaskRequest,
    To3DPartTaskRequest,
    To3DPartTaskResultResponse,
    To3DProTaskCreateResponse,
    To3DProTaskQueryRequest,
    To3DProTaskRequest,
    To3DProTaskResultResponse,
    To3DUVTaskRequest,
)
from comfy_api_nodes.util import (
    ApiEndpoint,
    bytesio_to_image_tensor,
    download_url_as_bytesio,
    download_url_to_bytesio,
    download_url_to_file_3d,
    download_url_to_image_tensor,
    downscale_image_tensor_by_max_side,
    poll_op,
    router_op,
    sync_op,
    upload_3d_model_to_comfyapi,
    upload_image_to_comfyapi,
    validate_image_dimensions,
    validate_string,
)
from comfy_extras.mesh3d.fileio.gltf_read import load_gltf


def _is_tencent_rate_limited(status: int, body: object) -> bool:
    return (
        status == 400
        and isinstance(body, dict)
        and "RequestLimitExceeded" in str(body.get("Response", {}).get("Error", {}).get("Code", ""))
    )


class ObjZipResult:
    __slots__ = ("obj", "texture", "metallic", "normal", "roughness")

    def __init__(
        self,
        obj: Types.File3D,
        texture: Input.Image | None = None,
        metallic: Input.Image | None = None,
        normal: Input.Image | None = None,
        roughness: Input.Image | None = None,
    ):
        self.obj = obj
        self.texture = texture
        self.metallic = metallic
        self.normal = normal
        self.roughness = roughness


async def download_and_extract_obj_zip(url: str) -> ObjZipResult:
    """The Tencent API returns OBJ results as ZIP archives containing the .obj mesh, and texture images.

    When PBR is enabled, the ZIP may contain additional metallic, normal, and roughness maps
    identified by their filename suffixes.
    """
    data = BytesIO()
    await download_url_to_bytesio(url, data)
    data.seek(0)
    if not zipfile.is_zipfile(data):
        data.seek(0)
        return ObjZipResult(obj=Types.File3D(source=data, file_format="obj"))
    data.seek(0)
    obj_bytes = None
    textures: dict[str, Input.Image] = {}
    with zipfile.ZipFile(data) as zf:
        for name in zf.namelist():
            lower = name.lower()
            if lower.endswith(".obj"):
                obj_bytes = zf.read(name)
            elif any(lower.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")):
                stem = lower.rsplit(".", 1)[0]
                tensor = bytesio_to_image_tensor(BytesIO(zf.read(name)), mode="RGB")
                matched_key = "texture"
                for suffix, key in {
                    "_metallic": "metallic",
                    "_normal": "normal",
                    "_roughness": "roughness",
                }.items():
                    if stem.endswith(suffix):
                        matched_key = key
                        break
                textures[matched_key] = tensor
    if obj_bytes is None:
        raise ValueError("ZIP archive does not contain an OBJ file.")
    return ObjZipResult(
        obj=Types.File3D(source=BytesIO(obj_bytes), file_format="obj"),
        texture=textures.get("texture"),
        metallic=textures.get("metallic"),
        normal=textures.get("normal"),
        roughness=textures.get("roughness"),
    )


def get_file_from_response(
    response_objs: list[ResultFile3D], file_type: str, raise_if_not_found: bool = True
) -> ResultFile3D | None:
    for i in response_objs:
        if i.Type.lower() == file_type.lower():
            return i
    if raise_if_not_found:
        raise ValueError(f"'{file_type}' file type is not found in the response.")
    return None


def split_glb_into_parts(glb: bytes, part_info: bytes) -> BytesIO:
    primitives = load_gltf(glb, None, lambda *_: None)[2]
    labels = np.frombuffer(part_info[12:] if part_info[:4] == b"LSEG" else b"", np.uint8)
    if len(primitives) != 1 or len(labels) != len(primitives[0]["faces"]):
        raise ValueError("Tencent returned part data that does not match the 3D model.")
    vertices, faces = primitives[0]["positions"], primitives[0]["faces"]

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [{"doubleSided": True, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}],
        "accessors": [],
        "bufferViews": [],
    }
    chunks = bytearray()

    def add_accessor(data: np.ndarray, target: int, **fields) -> int:
        gltf["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(chunks), "byteLength": data.nbytes, "target": target}
        )
        gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, **fields})
        chunks.extend(data.tobytes())
        return len(gltf["accessors"]) - 1

    for i, label in enumerate(np.unique(labels)):
        used, indices = np.unique(faces[labels == label].reshape(-1), return_inverse=True)
        positions = vertices[used]
        rgb = colorsys.hsv_to_rgb(i * 0.618034 % 1.0, 0.75, 0.9)
        colors = np.tile(np.array([*(round(c * 255) for c in rgb), 255], np.uint8), (len(used), 1))
        attributes = {
            "POSITION": add_accessor(
                positions,
                34962,
                componentType=5126,
                count=len(used),
                type="VEC3",
                min=positions.min(axis=0).tolist(),
                max=positions.max(axis=0).tolist(),
            ),
            "COLOR_0": add_accessor(
                colors, 34962, componentType=5121, normalized=True, count=len(used), type="VEC4"
            ),
        }
        index = add_accessor(
            indices.astype(np.uint32), 34963, componentType=5125, count=len(indices), type="SCALAR"
        )
        gltf["meshes"].append(
            {"name": f"part_{i}", "primitives": [{"attributes": attributes, "indices": index, "material": 0}]}
        )
        gltf["nodes"].append({"name": f"part_{i}", "mesh": i})
        gltf["scenes"][0]["nodes"].append(i)

    gltf["buffers"] = [{"byteLength": len(chunks)}]
    header = json.dumps(gltf, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return BytesIO(
        struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(chunks))
        + struct.pack("<I4s", len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(chunks), b"BIN\0")
        + chunks
    )


def remove_glb_animations(glb: bytes) -> bytes:
    if glb[:4] != b"glTF" or glb[16:20] != b"JSON":
        return glb
    end = 20 + struct.unpack_from("<I", glb, 12)[0]
    gltf = json.loads(glb[20:end])
    if not gltf.pop("animations", None):
        return glb
    header = json.dumps(gltf, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 20 + len(header) + len(glb) - end)
        + struct.pack("<I4s", len(header), b"JSON")
        + header
        + glb[end:]
    )


class TencentTextToModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentTextToModelNode",
            display_name="Hy3D: Text to Model",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            essentials_category="3D",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=["3.0", "3.1"],
                    tooltip="The LowPoly option is unavailable for the `3.1` model.",
                ),
                IO.String.Input("prompt", multiline=True, default="", tooltip="Supports up to 1024 characters."),
                IO.Int.Input("face_count", default=500000, min=3000, max=1500000),
                IO.DynamicCombo.Input(
                    "generate_type",
                    options=[
                        IO.DynamicCombo.Option("Normal", [IO.Boolean.Input("pbr", default=False)]),
                        IO.DynamicCombo.Option(
                            "LowPoly",
                            [
                                IO.Combo.Input("polygon_type", options=["triangle", "quadrilateral"]),
                                IO.Boolean.Input("pbr", default=False),
                            ],
                        ),
                        IO.DynamicCombo.Option("Geometry", []),
                    ],
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.String.Output(display_name="model_file"),  # for backward compatibility only
                IO.File3DGLB.Output(display_name="GLB"),
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.Image.Output(display_name="texture_image"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_output_node=True,
            is_deprecated=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["generate_type", "generate_type.pbr", "face_count"]),
                expr="""
                (
                  $base := widgets.generate_type = "normal" ? 25 : widgets.generate_type = "lowpoly" ? 30 : 15;
                  $pbr := $lookup(widgets, "generate_type.pbr") ? 10 : 0;
                  $face := widgets.face_count != 500000 ? 10 : 0;
                  {"type":"usd","usd": ($base + $pbr + $face) * 0.02}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        prompt: str,
        face_count: int,
        generate_type: InputGenerateType,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        validate_string(prompt, field_name="prompt", min_length=1, max_length=1024)
        if model == "3.1" and generate_type["generate_type"].lower() == "lowpoly":
            raise ValueError("The LowPoly option is currently unavailable for the 3.1 model.")
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-pro", method="POST"),
            response_model=To3DProTaskCreateResponse,
            data=To3DProTaskRequest(
                Model=model,
                Prompt=prompt,
                FaceCount=face_count,
                GenerateType=generate_type["generate_type"],
                EnablePBR=generate_type.get("pbr", None),
                PolygonType=generate_type.get("polygon_type", None),
            ),
            is_rate_limited=_is_tencent_rate_limited,
        )
        if response.Error:
            raise ValueError(f"Task creation failed with code {response.Error.Code}: {response.Error.Message}")
        task_id = response.JobId
        result = await poll_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-pro/query", method="POST"),
            data=To3DProTaskQueryRequest(JobId=task_id),
            response_model=To3DProTaskResultResponse,
            status_extractor=lambda r: r.Status,
        )
        glb = await download_url_to_file_3d(
            get_file_from_response(result.ResultFile3Ds, "glb").Url, "glb", task_id=task_id
        )
        obj_file_response = get_file_from_response(result.ResultFile3Ds, "obj", raise_if_not_found=False)
        if obj_file_response:
            obj_result = await download_and_extract_obj_zip(obj_file_response.Url)
            return IO.NodeOutput(f"{task_id}.glb", glb, obj_result.obj, obj_result.texture)
        return IO.NodeOutput(f"{task_id}.glb", glb, glb, None)


class TencentImageToModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentImageToModelNode",
            display_name="Hy3D: Image(s) to Model",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            essentials_category="3D",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=["3.0", "3.1"],
                    tooltip="The LowPoly option is unavailable for the `3.1` model.",
                ),
                IO.Image.Input("image"),
                IO.Image.Input("image_left", optional=True),
                IO.Image.Input("image_right", optional=True),
                IO.Image.Input("image_back", optional=True),
                IO.Int.Input("face_count", default=500000, min=3000, max=1500000),
                IO.DynamicCombo.Input(
                    "generate_type",
                    options=[
                        IO.DynamicCombo.Option("Normal", [IO.Boolean.Input("pbr", default=False)]),
                        IO.DynamicCombo.Option(
                            "LowPoly",
                            [
                                IO.Combo.Input("polygon_type", options=["triangle", "quadrilateral"]),
                                IO.Boolean.Input("pbr", default=False),
                            ],
                        ),
                        IO.DynamicCombo.Option("Geometry", []),
                    ],
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.String.Output(display_name="model_file"),  # for backward compatibility only
                IO.File3DGLB.Output(display_name="GLB"),
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.Image.Output(display_name="texture_image"),
                IO.Image.Output(display_name="optional_metallic"),
                IO.Image.Output(display_name="optional_normal"),
                IO.Image.Output(display_name="optional_roughness"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_output_node=True,
            is_deprecated=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(
                    widgets=["generate_type", "generate_type.pbr", "face_count"],
                    inputs=["image_left", "image_right", "image_back"],
                ),
                expr="""
                (
                  $base := widgets.generate_type = "normal" ? 25 : widgets.generate_type = "lowpoly" ? 30 : 15;
                  $multiview := (
                    inputs.image_left.connected or inputs.image_right.connected or inputs.image_back.connected
                  ) ? 10 : 0;
                  $pbr := $lookup(widgets, "generate_type.pbr") ? 10 : 0;
                  $face := widgets.face_count != 500000 ? 10 : 0;
                  {"type":"usd","usd": ($base + $multiview + $pbr + $face) * 0.02}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        image: Input.Image,
        face_count: int,
        generate_type: InputGenerateType,
        seed: int,
        image_left: Input.Image | None = None,
        image_right: Input.Image | None = None,
        image_back: Input.Image | None = None,
    ) -> IO.NodeOutput:
        _ = seed
        if model == "3.1" and generate_type["generate_type"].lower() == "lowpoly":
            raise ValueError("The LowPoly option is currently unavailable for the 3.1 model.")
        validate_image_dimensions(image, min_width=128, min_height=128)
        multiview_images = []
        for k, v in {
            "left": image_left,
            "right": image_right,
            "back": image_back,
        }.items():
            if v is None:
                continue
            validate_image_dimensions(v, min_width=128, min_height=128)
            multiview_images.append(
                Hunyuan3DViewImage(
                    ViewType=k,
                    ViewImageUrl=await upload_image_to_comfyapi(
                        cls,
                        downscale_image_tensor_by_max_side(v, max_side=4900),
                        mime_type="image/webp",
                        total_pixels=24_010_000,
                    ),
                )
            )
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-pro", method="POST"),
            response_model=To3DProTaskCreateResponse,
            data=To3DProTaskRequest(
                Model=model,
                FaceCount=face_count,
                GenerateType=generate_type["generate_type"],
                ImageUrl=await upload_image_to_comfyapi(
                    cls,
                    downscale_image_tensor_by_max_side(image, max_side=4900),
                    mime_type="image/webp",
                    total_pixels=24_010_000,
                ),
                MultiViewImages=multiview_images if multiview_images else None,
                EnablePBR=generate_type.get("pbr", None),
                PolygonType=generate_type.get("polygon_type", None),
            ),
            is_rate_limited=_is_tencent_rate_limited,
        )
        if response.Error:
            raise ValueError(f"Task creation failed with code {response.Error.Code}: {response.Error.Message}")
        task_id = response.JobId
        result = await poll_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-pro/query", method="POST"),
            data=To3DProTaskQueryRequest(JobId=task_id),
            response_model=To3DProTaskResultResponse,
            status_extractor=lambda r: r.Status,
        )
        glb = await download_url_to_file_3d(
            get_file_from_response(result.ResultFile3Ds, "glb").Url, "glb", task_id=task_id
        )
        obj_file_response = get_file_from_response(result.ResultFile3Ds, "obj", raise_if_not_found=False)
        if obj_file_response:
            obj_result = await download_and_extract_obj_zip(obj_file_response.Url)
            return IO.NodeOutput(
                f"{task_id}.glb",
                glb,
                obj_result.obj,
                obj_result.texture,
                obj_result.metallic if obj_result.metallic is not None else torch.zeros(1, 1, 1, 3),
                obj_result.normal if obj_result.normal is not None else torch.zeros(1, 1, 1, 3),
                obj_result.roughness if obj_result.roughness is not None else torch.zeros(1, 1, 1, 3),
            )
        return IO.NodeOutput(f"{task_id}.glb", glb, glb, None, None, None, None)


def _hy3d36_generate_type_input() -> IO.DynamicCombo.Input:
    return IO.DynamicCombo.Input(
        "generate_type",
        options=[
            IO.DynamicCombo.Option(
                "Normal",
                [
                    IO.Combo.Input("texture_resolution", options=["2k", "4k", "8k"], default="4k"),
                    IO.Boolean.Input("pbr", default=False),
                    IO.Boolean.Input(
                        "bake_lighting",
                        default=False,
                        tooltip="Bake lighting and shadows into the texture. "
                        "Off keeps flat base colors that relight correctly in 3D apps.",
                    ),
                ],
            ),
            IO.DynamicCombo.Option("Geometry", []),
        ],
        tooltip="Geometry returns an untextured mesh as GLB only, which the OBJ output then carries too.",
    )


async def _hy3d36_node_output(result: Hunyuan3D36Result) -> IO.NodeOutput:
    urls = {f.type.lower(): f.url for f in result.data}
    glb = await download_url_to_file_3d(urls["glb"], "glb")
    if "obj" not in urls:
        return IO.NodeOutput(glb, glb, None, None, None, None)
    obj = await download_and_extract_obj_zip(urls["obj"])
    empty = torch.zeros(1, 1, 1, 3)
    return IO.NodeOutput(
        glb,
        obj.obj,
        obj.texture,
        empty if obj.metallic is None else obj.metallic,
        empty if obj.normal is None else obj.normal,
        empty if obj.roughness is None else obj.roughness,
    )


class TencentHunyuan3D36TextToModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentHunyuan3D36TextToModelNode",
            display_name="Hy3D 3.6: Text to Model",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            inputs=[
                IO.String.Input("prompt", multiline=True, default="", tooltip="Up to 1024 characters."),
                IO.Combo.Input(
                    "style",
                    options=["none", "cartoon", "china_style", "cyberpunk", "qinghuaci", "sculpture"],
                    default="none",
                    tooltip="qinghuaci is blue-and-white porcelain.",
                ),
                IO.Int.Input(
                    "face_count",
                    default=500000,
                    min=1000,
                    max=2000000,
                    tooltip="Approximate target; the result can differ.",
                ),
                _hy3d36_generate_type_input(),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="GLB"),
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.Image.Output(display_name="texture_image"),
                IO.Image.Output(display_name="metallic"),
                IO.Image.Output(display_name="normal"),
                IO.Image.Output(display_name="roughness"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_output_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["generate_type", "generate_type.texture_resolution"]),
                expr="""
                widgets.generate_type = "geometry"
                  ? {"type":"usd","usd":0.858}
                  : {"type":"usd","usd": $lookup(widgets, "generate_type.texture_resolution") = "8k" ? 2.145 : 2.002}
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        style: str,
        face_count: int,
        generate_type: Hunyuan3D36GenerateType,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        validate_string(prompt, field_name="prompt", min_length=1, max_length=1024)
        result = await router_op(
            cls,
            "tencent/hy-3d-3.6",
            response_model=Hunyuan3D36Result,
            data=Hunyuan3D36Request(
                prompt=prompt,
                style=None if style == "none" else style,
                generate_type=generate_type["generate_type"],
                face_count=face_count,
                tex_res=generate_type.get("texture_resolution"),
                enable_pbr=generate_type.get("pbr"),
                bake_lighting=generate_type.get("bake_lighting"),
            ),
        )
        return await _hy3d36_node_output(result)


class TencentHunyuan3D36ImageToModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentHunyuan3D36ImageToModelNode",
            display_name="Hy3D 3.6: Image(s) to Model",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            inputs=[
                IO.Image.Input("image", tooltip="Front view."),
                IO.Image.Input("image_left", optional=True),
                IO.Image.Input("image_right", optional=True),
                IO.Image.Input("image_back", optional=True),
                IO.Int.Input(
                    "face_count",
                    default=500000,
                    min=1000,
                    max=2000000,
                    tooltip="Approximate target; the result can differ.",
                ),
                _hy3d36_generate_type_input(),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="GLB"),
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.Image.Output(display_name="texture_image"),
                IO.Image.Output(display_name="metallic"),
                IO.Image.Output(display_name="normal"),
                IO.Image.Output(display_name="roughness"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_output_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(
                    widgets=["generate_type", "generate_type.texture_resolution"],
                    inputs=["image_left", "image_right", "image_back"],
                ),
                expr="""
                (
                  $multiview := inputs.image_left.connected or inputs.image_right.connected
                    or inputs.image_back.connected;
                  $tex8k := $lookup(widgets, "generate_type.texture_resolution") = "8k";
                  widgets.generate_type = "geometry"
                    ? {"type":"usd","usd":0.715}
                    : {"type":"usd","usd": $multiview ? ($tex8k ? 2.574 : 2.431) : ($tex8k ? 2.002 : 1.859)}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        image: Input.Image,
        face_count: int,
        generate_type: Hunyuan3D36GenerateType,
        seed: int,
        image_left: Input.Image | None = None,
        image_right: Input.Image | None = None,
        image_back: Input.Image | None = None,
    ) -> IO.NodeOutput:
        _ = seed
        images = {
            view_type: downscale_image_tensor_by_max_side(img, max_side=4900)
            for view_type, img in (("front", image), ("left", image_left), ("right", image_right), ("back", image_back))
            if img is not None
        }
        for img in images.values():
            validate_image_dimensions(img, min_width=128, min_height=128)
        urls = {
            view_type: await upload_image_to_comfyapi(cls, img, mime_type="image/webp", total_pixels=24_010_000)
            for view_type, img in images.items()
        }
        result = await router_op(
            cls,
            "tencent/hy-3d-3.6",
            response_model=Hunyuan3D36Result,
            data=Hunyuan3D36Request(
                image_url=urls.pop("front"),
                multi_view_images=[
                    Hunyuan3D36ViewImage(view_type=view_type, view_image_url=url) for view_type, url in urls.items()
                ]
                or None,
                generate_type=generate_type["generate_type"],
                face_count=face_count,
                tex_res=generate_type.get("texture_resolution"),
                enable_pbr=generate_type.get("pbr"),
                bake_lighting=generate_type.get("bake_lighting"),
            ),
        )
        return await _hy3d36_node_output(result)


class TencentModelTo3DUVNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentModelTo3DUVNode",
            display_name="Hy3D: Model to UV",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            description="Perform UV unfolding on a 3D model to generate UV texture. "
            "Input model must have less than 30000 faces.",
            inputs=[
                IO.MultiType.Input(
                    "model_3d",
                    types=[IO.File3DGLB, IO.File3DOBJ, IO.File3DFBX, IO.File3DAny],
                    tooltip="Input 3D model (GLB, OBJ, or FBX)",
                ),
                IO.Int.Input(
                    "seed",
                    default=1,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.File3DFBX.Output(display_name="FBX"),
                IO.Image.Output(display_name="uv_image"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":0.2}'),
        )

    SUPPORTED_FORMATS = {"glb", "obj", "fbx"}

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        file_format = model_3d.format.lower()
        if file_format not in cls.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: '{file_format}'. "
                f"Supported formats: {', '.join(sorted(cls.SUPPORTED_FORMATS))}."
            )
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-uv", method="POST"),
            response_model=To3DProTaskCreateResponse,
            data=To3DUVTaskRequest(
                File=TaskFile3DInput(
                    Type=file_format.upper(),
                    Url=await upload_3d_model_to_comfyapi(cls, model_3d, file_format),
                )
            ),
            is_rate_limited=_is_tencent_rate_limited,
        )
        if response.Error:
            raise ValueError(f"Task creation failed with code {response.Error.Code}: {response.Error.Message}")
        result = await poll_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-uv/query", method="POST"),
            data=To3DProTaskQueryRequest(JobId=response.JobId),
            response_model=To3DProTaskResultResponse,
            status_extractor=lambda r: r.Status,
        )
        uv_image_file = get_file_from_response(result.ResultFile3Ds, "uv_image", raise_if_not_found=False)
        uv_image = (
            await download_url_to_image_tensor(uv_image_file.Url)
            if uv_image_file is not None
            else torch.zeros(1, 1, 1, 3)
        )
        return IO.NodeOutput(
            await download_url_to_file_3d(get_file_from_response(result.ResultFile3Ds, "obj").Url, "obj"),
            await download_url_to_file_3d(get_file_from_response(result.ResultFile3Ds, "fbx").Url, "fbx"),
            uv_image,
        )


class Tencent3DTextureEditNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Tencent3DTextureEditNode",
            display_name="Hy3D: 3D Texture Edit",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            description="After inputting the 3D model, perform 3D model texture redrawing.",
            inputs=[
                IO.MultiType.Input(
                    "model_3d",
                    types=[IO.File3DFBX, IO.File3DAny],
                    tooltip="3D model in FBX format. Model should have less than 100000 faces.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Describes texture editing. Supports up to 1024 UTF-8 characters.",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="GLB"),
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.Image.Output(display_name="texture_image"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=IO.PriceBadge(
                expr="""{"type":"usd","usd": 0.6}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        prompt: str,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        file_format = model_3d.format.lower()
        if file_format != "fbx":
            raise ValueError(f"Unsupported file format: '{file_format}'. Only FBX format is supported.")
        validate_string(prompt, field_name="prompt", min_length=1, max_length=1024)
        model_url = await upload_3d_model_to_comfyapi(cls, model_3d, file_format)
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-texture-edit", method="POST"),
            response_model=To3DProTaskCreateResponse,
            data=TextureEditTaskRequest(
                File3D=TaskFile3DInput(Type=file_format.upper(), Url=model_url),
                Prompt=prompt,
                EnablePBR=True,
            ),
            is_rate_limited=_is_tencent_rate_limited,
        )
        if response.Error:
            raise ValueError(f"Task creation failed with code {response.Error.Code}: {response.Error.Message}")

        result = await poll_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-texture-edit/query", method="POST"),
            data=To3DProTaskQueryRequest(JobId=response.JobId),
            response_model=To3DProTaskResultResponse,
            status_extractor=lambda r: r.Status,
        )
        return IO.NodeOutput(
            await download_url_to_file_3d(get_file_from_response(result.ResultFile3Ds, "glb").Url, "glb"),
            await download_url_to_file_3d(get_file_from_response(result.ResultFile3Ds, "obj").Url, "obj"),
            await download_url_to_image_tensor(get_file_from_response(result.ResultFile3Ds, "texture_image").Url),
        )


class TencentHunyuan3DTexture36Node(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentHunyuan3DTexture36Node",
            display_name="Hy3D Texture 3.6",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D", "texture edit", "retexture", "texture model", "pbr"],
            description="Texture a 3D model from one image or from several views of the same subject. "
            "Shape and size stay as they are; old textures and rigging are not kept, and the UV layout can change. "
            "Input up to 50 MB.",
            inputs=[
                IO.MultiType.Input(
                    "model_3d",
                    types=[IO.File3DGLB, IO.File3DOBJ, IO.File3DAny],
                    tooltip="3D model in GLB or OBJ format.",
                ),
                IO.Image.Input("image", tooltip="Front view."),
                IO.Image.Input("image_left", optional=True),
                IO.Image.Input("image_right", optional=True),
                IO.Image.Input("image_back", optional=True),
                IO.Combo.Input("texture_resolution", options=["2k", "4k", "8k"], default="4k"),
                IO.Boolean.Input(
                    "pbr",
                    default=False,
                    tooltip="Add metallic, roughness and normal maps to the GLB, and return them as images.",
                ),
                IO.Boolean.Input(
                    "bake_lighting",
                    default=False,
                    tooltip="Bake lighting and shadows into the texture. "
                    "Off keeps flat base colors that relight correctly in 3D apps.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="GLB"),
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.Image.Output(display_name="texture_image"),
                IO.Image.Output(display_name="metallic"),
                IO.Image.Output(display_name="normal"),
                IO.Image.Output(display_name="roughness"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(
                    widgets=["texture_resolution"],
                    inputs=["image_left", "image_right", "image_back"],
                ),
                expr="""
                (
                  $multiview := inputs.image_left.connected or inputs.image_right.connected
                    or inputs.image_back.connected;
                  $tex8k := widgets.texture_resolution = "8k";
                  {"type":"usd","usd": $multiview ? ($tex8k ? 1.859 : 1.716) : ($tex8k ? 1.287 : 1.144)}
                )
                """,
            ),
        )

    SUPPORTED_FORMATS = {"glb", "obj"}

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        image: Input.Image,
        texture_resolution: str,
        pbr: bool,
        bake_lighting: bool,
        seed: int,
        image_left: Input.Image | None = None,
        image_right: Input.Image | None = None,
        image_back: Input.Image | None = None,
    ) -> IO.NodeOutput:
        _ = seed
        if model_3d is None:
            raise ValueError("model_3d is empty; choose a model file in the linked loader.")
        if image is None:
            raise ValueError("image is empty; the linked node did not return an image.")
        file_format = model_3d.format.lower()
        if file_format not in cls.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: '{file_format}'. "
                f"Supported formats: {', '.join(sorted(cls.SUPPORTED_FORMATS))}."
            )
        images = {
            view_type: downscale_image_tensor_by_max_side(img, max_side=4096)
            for view_type, img in (("front", image), ("left", image_left), ("right", image_right), ("back", image_back))
            if img is not None
        }
        for img in images.values():
            validate_image_dimensions(img, min_width=129, min_height=129)
        model_url = await upload_3d_model_to_comfyapi(cls, model_3d, file_format)
        urls = {
            view_type: await upload_image_to_comfyapi(cls, img, mime_type="image/webp", total_pixels=4096 * 4096)
            for view_type, img in images.items()
        }
        single = len(urls) == 1
        result = await router_op(
            cls,
            "tencent/hy-3d-texture-3.6",
            response_model=Hunyuan3D36Result,
            data=Hunyuan3DTextureRequest(
                file_3d=Hunyuan3DTextureUrl(url=model_url),
                image=Hunyuan3DTextureUrl(url=urls["front"]) if single else None,
                multi_view_images=None
                if single
                else [Hunyuan3D36ViewImage(view_type=view_type, view_image_url=url) for view_type, url in urls.items()],
                texture_resolution=texture_resolution,
                enable_pbr=pbr,
                bake_lighting=bake_lighting,
            ),
        )
        files = {f.type: f.url for f in result.data}
        if not ("glb" in files and "obj" in files):
            raise ValueError("Tencent did not return both model files.")
        maps = [
            await download_url_to_image_tensor(files[name]) if name in files else torch.zeros(1, 1, 1, 3)
            for name in ("texture_image", "pbr_metallic", "pbr_normal", "pbr_roughness")
        ]
        return IO.NodeOutput(
            await download_url_to_file_3d(files["glb"], "glb"),
            await download_url_to_file_3d(files["obj"], "obj"),
            *maps,
        )


class Tencent3DPartNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Tencent3DPartNode",
            display_name="Hy3D: 3D Part",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            description="Detect the parts of a 3D model and split it into separate objects. "
            "The GLB has one object per part, each in its own color. Original textures and rigging are not kept.",
            inputs=[
                IO.MultiType.Input(
                    "model_3d",
                    types=[IO.File3DGLB, IO.File3DFBX, IO.File3DAny],
                    tooltip="3D model in GLB or FBX format. Model should have less than 30000 faces.",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="GLB"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":0.6}'),
        )

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        file_format = model_3d.format.lower()
        if file_format not in ("glb", "fbx"):
            raise ValueError(f"Unsupported file format: '{file_format}'. Only GLB and FBX formats are supported.")
        model_url = await upload_3d_model_to_comfyapi(cls, model_3d, file_format)
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-part", method="POST"),
            response_model=To3DProTaskCreateResponse,
            data=To3DPartTaskRequest(
                File=TaskFile3DInput(Type=file_format.upper(), Url=model_url),
                EnableStagedGeneration=True,
            ),
            is_rate_limited=_is_tencent_rate_limited,
        )
        if response.Error:
            raise ValueError(f"Task creation failed with code {response.Error.Code}: {response.Error.Message}")
        result = await poll_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-part/query", method="POST"),
            data=To3DProTaskQueryRequest(JobId=response.JobId),
            response_model=To3DPartTaskResultResponse,
            status_extractor=lambda r: r.Status,
        )
        if not result.PartSegmentationInfoUrl:
            raise ValueError("Tencent returned no part data for this 3D model.")
        glb = await download_url_to_file_3d(get_file_from_response(result.ResultFile3Ds, "glb").Url, "glb")
        part_info = await download_url_as_bytesio(result.PartSegmentationInfoUrl)
        return IO.NodeOutput(
            Types.File3D(source=split_glb_into_parts(glb.get_bytes(), part_info.getvalue()), file_format="glb")
        )


class TencentSmartTopologyNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentSmartTopologyNode",
            display_name="Hy3D: Smart Topology",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D"],
            description="Perform smart retopology on a 3D model. "
            "Supports GLB/OBJ formats; max 200MB; recommended for high-poly models.",
            inputs=[
                IO.MultiType.Input(
                    "model_3d",
                    types=[IO.File3DGLB, IO.File3DOBJ, IO.File3DAny],
                    tooltip="Input 3D model (GLB or OBJ)",
                ),
                IO.Combo.Input(
                    "polygon_type",
                    options=["triangle", "quadrilateral"],
                    tooltip="Surface composition type.",
                ),
                IO.Combo.Input(
                    "face_level",
                    options=["medium", "high", "low"],
                    tooltip="Polygon reduction level.",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DOBJ.Output(display_name="OBJ"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":1.0}'),
        )

    SUPPORTED_FORMATS = {"glb", "obj"}

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        polygon_type: str,
        face_level: str,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        file_format = model_3d.format.lower()
        if file_format not in cls.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: '{file_format}'. " f"Supported: {', '.join(sorted(cls.SUPPORTED_FORMATS))}."
            )
        model_url = await upload_3d_model_to_comfyapi(cls, model_3d, file_format)
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-smart-topology", method="POST"),
            response_model=To3DProTaskCreateResponse,
            data=SmartTopologyRequest(
                File3D=TaskFile3DInput(Type=file_format.upper(), Url=model_url),
                PolygonType=polygon_type,
                FaceLevel=face_level,
            ),
            is_rate_limited=_is_tencent_rate_limited,
        )
        if response.Error:
            raise ValueError(f"Task creation failed: [{response.Error.Code}] {response.Error.Message}")
        result = await poll_op(
            cls,
            ApiEndpoint(path="/proxy/tencent/hunyuan/3d-smart-topology/query", method="POST"),
            data=To3DProTaskQueryRequest(JobId=response.JobId),
            response_model=To3DProTaskResultResponse,
            status_extractor=lambda r: r.Status,
        )
        return IO.NodeOutput(
            await download_url_to_file_3d(get_file_from_response(result.ResultFile3Ds, "obj").Url, "obj"),
        )


class TencentHunyuan3DPolygenMesh30Node(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentHunyuan3DPolygenMesh30Node",
            display_name="Hy3D Polygen Mesh 3.0",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D", "smart topology", "retopology", "remesh", "low poly"],
            description="Rebuild a 3D model with clean topology and a chosen polygon count. "
            "Textures, UVs and rigging are not kept. "
            "Input up to 2,000,000 faces and 150 MB.",
            inputs=[
                IO.MultiType.Input(
                    "model_3d",
                    types=[IO.File3DGLB, IO.File3DOBJ, IO.File3DFBX, IO.File3DAny],
                    tooltip="3D model in GLB, OBJ or FBX format.",
                ),
                IO.Combo.Input(
                    "polygon_type",
                    options=["triangle", "quadrilateral"],
                    tooltip="Only the OBJ and FBX outputs contain quads, with some triangles between them. "
                    "The GLB output always has triangles.",
                ),
                IO.Int.Input(
                    "face_count",
                    default=20000,
                    min=100,
                    max=60000,
                    tooltip="Approximate target, counted in triangles. A quad counts as two. "
                    "Very low values drop small parts of a complex model.",
                ),
                IO.Boolean.Input(
                    "keep_size",
                    default=True,
                    tooltip="Keep the size and position of the input model. "
                    "Off scales it to about 1 unit and puts it on the ground. "
                    "When on, the unit of an FBX file is ignored: a model in centimeters comes out 100 times larger.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="GLB"),
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.File3DFBX.Output(display_name="FBX"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":0.286}'),
        )

    SUPPORTED_FORMATS = {"glb", "obj", "fbx"}

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        polygon_type: str,
        face_count: int,
        keep_size: bool,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        if model_3d is None:
            raise ValueError("model_3d is empty; choose a model file in the linked loader.")
        file_format = model_3d.format.lower()
        if file_format not in cls.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: '{file_format}'. "
                f"Supported formats: {', '.join(sorted(cls.SUPPORTED_FORMATS))}."
            )
        model_url = await upload_3d_model_to_comfyapi(cls, model_3d, file_format)
        result = await router_op(
            cls,
            "tencent/hy-3d-polygen-mesh-3.0",
            response_model=Hunyuan3DPolygenMeshResult,
            data=Hunyuan3DPolygenMeshRequest(
                **{f"{file_format}_url": model_url},
                polygon_type=polygon_type,
                num_of_faces=face_count,
                disable_normalization=keep_size,
            ),
        )
        files = result.data[0]
        if not (files.glb_url and files.obj_url and files.fbx_url):
            raise ValueError("Tencent did not return all three model files.")
        return IO.NodeOutput(
            await download_url_to_file_3d(files.glb_url, "glb"),
            await download_url_to_file_3d(files.obj_url, "obj"),
            await download_url_to_file_3d(files.fbx_url, "fbx"),
        )


class TencentHunyuan3DUV40Node(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TencentHunyuan3DUV40Node",
            display_name="Hy3D UV 4.0",
            category="partner/3d/Tencent",
            search_aliases=["Hunyuan3D", "uv unwrap", "unwrap", "uv map", "uv layout"],
            description="Unwrap a 3D model into a new UV layout. "
            "Textures, materials, vertex colors and rigging are not kept. "
            "Input up to 30,000 triangles, fewer than 100 separate parts and 60 MB.",
            inputs=[
                IO.MultiType.Input(
                    "model_3d",
                    types=[IO.File3DGLB, IO.File3DOBJ, IO.File3DFBX, IO.File3DAny],
                    tooltip="3D model in GLB, OBJ or FBX format.",
                ),
                IO.Boolean.Input(
                    "auto_smoothing",
                    default=False,
                    tooltip="On: edges sharper than 30 degrees are shaded hard. "
                    "Off: the whole model is shaded smooth.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
            ],
            outputs=[
                IO.File3DOBJ.Output(display_name="OBJ"),
                IO.File3DFBX.Output(display_name="FBX"),
                IO.Image.Output(display_name="uv_image"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":0.429}'),
        )

    SUPPORTED_FORMATS = {"glb", "obj", "fbx"}

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        auto_smoothing: bool,
        seed: int,
    ) -> IO.NodeOutput:
        _ = seed
        if model_3d is None:
            raise ValueError("model_3d is empty; choose a model file in the linked loader.")
        file_format = model_3d.format.lower()
        if file_format not in cls.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: '{file_format}'. "
                f"Supported formats: {', '.join(sorted(cls.SUPPORTED_FORMATS))}."
            )
        if file_format == "glb":
            model_3d = Types.File3D(BytesIO(remove_glb_animations(model_3d.get_data().getvalue())), "glb")
        result = await router_op(
            cls,
            "tencent/hy-3d-uv-4.0",
            response_model=Hunyuan3DUVResult,
            data=Hunyuan3DUVRequest(
                file=Hunyuan3DUVFile(
                    type=file_format.upper(),
                    url=await upload_3d_model_to_comfyapi(cls, model_3d, file_format),
                ),
                enable_auto_smoothing=auto_smoothing,
            ),
        )
        files = result.data
        if not (files.obj_url and files.fbx_url):
            raise ValueError("Tencent did not return both model files.")
        return IO.NodeOutput(
            await download_url_to_file_3d(files.obj_url, "obj"),
            await download_url_to_file_3d(files.fbx_url, "fbx"),
            await download_url_to_image_tensor(files.uv_image_url) if files.uv_image_url else torch.zeros(1, 1, 1, 3),
        )


class TencentHunyuan3DExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            TencentTextToModelNode,
            TencentImageToModelNode,
            TencentHunyuan3D36TextToModelNode,
            TencentHunyuan3D36ImageToModelNode,
            TencentModelTo3DUVNode,
            Tencent3DTextureEditNode,
            TencentHunyuan3DTexture36Node,
            Tencent3DPartNode,
            TencentSmartTopologyNode,
            TencentHunyuan3DPolygenMesh30Node,
            TencentHunyuan3DUV40Node,
        ]


async def comfy_entrypoint() -> TencentHunyuan3DExtension:
    return TencentHunyuan3DExtension()
