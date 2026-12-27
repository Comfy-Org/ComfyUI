from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input, Types
from comfy_api_nodes.apis.hi3d import (
    Hi3DGenerateRequest,
    Hi3DMulticolorRequest,
    Hi3DReliefRequest,
    Hi3DSplitRequest,
    Hi3DTaskResult,
)
from comfy_api_nodes.util import (
    download_url_to_file_3d,
    router_op,
    upload_3d_model_to_comfyapi,
    upload_image_to_comfyapi,
)

SEED_TOOLTIP = "Seed controls whether the node should re-run; results are non-deterministic regardless of seed."
RESOLUTIONS = {"Flash": "2048flash", "Quality": "2048quality", "Master": "2048master"}
TEXTURE_OPTIONS = ["geometry only", "texture", "texture + PBR"]
FORMATS = {"GLB": "2", "STL": "3"}
GENERATION_PRICES = """
(
  $prices := {"flash": [0.143, 0.286, 0.429], "quality": [0.858, 1.144, 1.287], "master": [3.718, 4.004, 4.147]};
  $t := $lookup(widgets, "model.texture");
  $i := $t = "geometry only" ? 0 : ($t = "texture" ? 1 : 2);
  {"type":"usd","usd": $lookup($prices, widgets.model)[$i]}
)
"""
SPLIT_TEMPLATES = {
    "2 parts: head, body": "f",
    "3 parts: head, torso with arms, legs": "e",
    "4 parts: head, torso with arms, 2 legs": "d",
    "4 parts: head with torso, 2 arms, legs": "c",
    "5 parts: head with torso, 2 arms, 2 legs": "b",
    "6 parts: head, torso, 2 arms, 2 legs": "a",
}


def _seed_input() -> IO.Int.Input:
    return IO.Int.Input(
        "seed",
        default=42,
        min=0,
        max=2147483647,
        display_mode=IO.NumberDisplay.number,
        control_after_generate=True,
        tooltip=SEED_TOOLTIP,
    )


def _tier_option(tier: str, face_max: int | None) -> IO.DynamicCombo.Option:
    inputs = [
        IO.Combo.Input(
            "texture",
            options=TEXTURE_OPTIONS,
            default="texture + PBR",
            tooltip="PBR adds a metallic-roughness map.",
        ),
    ]
    if face_max is not None:
        inputs.append(
            IO.Int.Input(
                "face_count",
                default=face_max,
                min=100000,
                max=face_max,
                step=10000,
                display_mode=IO.NumberDisplay.number,
            )
        )
    inputs += [
        IO.Boolean.Input(
            "remove_background",
            default=True,
            tooltip="Turn off to build the whole scene, background included.",
        ),
        IO.Combo.Input("format", options=list(FORMATS), tooltip="STL has no texture."),
        _seed_input(),
    ]
    return IO.DynamicCombo.Option(tier, inputs)


def _model_3d_input(tooltip: str, types: list) -> IO.MultiType.Input:
    return IO.MultiType.Input(IO.File3DGLB.Input("model_3d", tooltip=tooltip), types=types)


async def _glb_url(cls: type[IO.ComfyNode], model_3d: Types.File3D) -> str:
    if model_3d.format not in ("", "glb"):
        raise ValueError(f"model_3d must be a GLB file, got {model_3d.format}")
    return await upload_3d_model_to_comfyapi(cls, model_3d, "glb")


async def _generate(cls: type[IO.ComfyNode], model: dict, **images) -> IO.NodeOutput:
    texture = model["texture"]
    result = await router_op(
        cls,
        "hi3d/hi3dv3.0",
        response_model=Hi3DTaskResult,
        data=Hi3DGenerateRequest(
            request_type="1" if texture == "geometry only" else "3",
            resolution=RESOLUTIONS[model["model"]],
            pbr=None if texture == "geometry only" else ("1" if texture == "texture + PBR" else "0"),
            rmbg="1" if model["remove_background"] else "0",
            face=model.get("face_count"),
            format=FORMATS[model["format"]],
            **images,
        ),
    )
    return IO.NodeOutput(await _download(result, model["format"].lower()))


async def _download(result: Hi3DTaskResult, file_format: str) -> Types.File3D:
    if not result.data or not result.data.url:
        raise ValueError(f"Hi3D returned no result file: {result.model_dump_json(exclude_none=True)}")
    return await download_url_to_file_3d(result.data.url, file_format)


async def _upload_views(cls: type[IO.ComfyNode], views: list[Input.Image | None]) -> tuple[list[str], str]:
    urls = []
    for i, view in enumerate(views):
        if view is not None:
            urls.append(await upload_image_to_comfyapi(cls, view, wait_label=f"Uploading view {i + 1}"))
    return urls, "".join("0" if v is None else "1" for v in views)


class Hi3DImageToModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hi3DImageToModelNode",
            display_name="Hi3D: Image to Model",
            category="partner/3d/Hi3D",
            description="Generate a 3D model from one image with Hi3D v3.0.",
            inputs=[
                IO.Image.Input("image"),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        _tier_option("Flash", None),
                        _tier_option("Quality", 2000000),
                        _tier_option("Master", 5000000),
                    ],
                    tooltip="Flash is fastest and picks its own face count.",
                ),
            ],
            outputs=[IO.File3DAny.Output(display_name="model_3d")],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.texture"]),
                expr=GENERATION_PRICES,
            ),
        )

    @classmethod
    async def execute(cls, image: Input.Image, model: dict) -> IO.NodeOutput:
        return await _generate(cls, model, images=await upload_image_to_comfyapi(cls, image))


class Hi3DMultiViewToModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hi3DMultiViewToModelNode",
            display_name="Hi3D: Multi-View to Model",
            category="partner/3d/Hi3D",
            description="Generate a 3D model from a front view plus optional back, left and right views "
            "with Hi3D v3.0.",
            inputs=[
                IO.Image.Input("front"),
                IO.Image.Input("back", optional=True),
                IO.Image.Input("left", optional=True),
                IO.Image.Input("right", optional=True),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        _tier_option("Quality", 2000000),
                        _tier_option("Master", 5000000),
                    ],
                ),
            ],
            outputs=[IO.File3DAny.Output(display_name="model_3d")],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.texture"]),
                expr=GENERATION_PRICES,
            ),
        )

    @classmethod
    async def execute(
        cls,
        front: Input.Image,
        model: dict,
        back: Input.Image | None = None,
        left: Input.Image | None = None,
        right: Input.Image | None = None,
    ) -> IO.NodeOutput:
        urls, bits = await _upload_views(cls, [front, back, left, right])
        return await _generate(cls, model, multi_images=urls, multi_images_bit=bits)


class Hi3DTextureModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hi3DTextureModelNode",
            display_name="Hi3D: Texture Model",
            category="partner/3d/Hi3D",
            description="Paint an existing GLB model from one reference image with Hi3D. The geometry is kept.",
            inputs=[
                _model_3d_input("Any GLB model, textured or not.", [IO.File3DAny]),
                IO.Image.Input("image"),
                IO.Combo.Input(
                    "model",
                    options=["Flash", "Quality"],
                    default="Quality",
                    tooltip="Flash makes a 4096 px texture, Quality 8192 px.",
                ),
                IO.Boolean.Input("pbr", default=True, tooltip="Add a metallic-roughness map."),
                _seed_input(),
            ],
            outputs=[IO.File3DGLB.Output(display_name="GLB")],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model", "pbr"]),
                expr="""
                widgets.model = "flash"
                  ? {"type":"usd","usd": widgets.pbr ? 0.286 : 0.143}
                  : {"type":"usd","usd": widgets.pbr ? 0.429 : 0.286}
                """,
            ),
        )

    @classmethod
    async def execute(
        cls, model_3d: Types.File3D, image: Input.Image, model: str, pbr: bool, seed: int
    ) -> IO.NodeOutput:
        result = await router_op(
            cls,
            "hi3d/hi3dv3.0",
            response_model=Hi3DTaskResult,
            data=Hi3DGenerateRequest(
                request_type="2",
                resolution=RESOLUTIONS[model],
                pbr="1" if pbr else "0",
                format="2",
                images=await upload_image_to_comfyapi(cls, image),
                mesh_url=await _glb_url(cls, model_3d),
            ),
        )
        return IO.NodeOutput(await _download(result, "glb"))


class Hi3DTextureModelMultiViewNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hi3DTextureModelMultiViewNode",
            display_name="Hi3D: Texture Model (Multi-View)",
            category="partner/3d/Hi3D",
            description="Paint an existing GLB model from a front view plus optional back, left and right views "
            "with Hi3D. The geometry is kept.",
            inputs=[
                _model_3d_input("Any GLB model, textured or not.", [IO.File3DAny]),
                IO.Image.Input("front"),
                IO.Image.Input("back", optional=True),
                IO.Image.Input("left", optional=True),
                IO.Image.Input("right", optional=True),
                IO.Boolean.Input("pbr", default=True, tooltip="Add a metallic-roughness map."),
                _seed_input(),
            ],
            outputs=[IO.File3DGLB.Output(display_name="GLB")],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["pbr"]),
                expr='{"type":"usd","usd": widgets.pbr ? 0.429 : 0.286}',
            ),
        )

    @classmethod
    async def execute(
        cls,
        model_3d: Types.File3D,
        front: Input.Image,
        pbr: bool,
        seed: int,
        back: Input.Image | None = None,
        left: Input.Image | None = None,
        right: Input.Image | None = None,
    ) -> IO.NodeOutput:
        mesh_url = await _glb_url(cls, model_3d)
        urls, bits = await _upload_views(cls, [front, back, left, right])
        result = await router_op(
            cls,
            "hi3d/hi3dv3.0",
            response_model=Hi3DTaskResult,
            data=Hi3DGenerateRequest(
                request_type="2",
                resolution="2048quality",
                pbr="1" if pbr else "0",
                format="2",
                multi_images=urls,
                multi_images_bit=bits,
                mesh_url=mesh_url,
            ),
        )
        return IO.NodeOutput(await _download(result, "glb"))


class Hi3DImageToReliefNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hi3DImageToReliefNode",
            display_name="Hi3D: Image to Relief",
            category="partner/3d/Hi3D",
            description="Turn an image into a printable relief mesh with Hi3D. Sizes are in millimetres.",
            inputs=[
                IO.Image.Input("image"),
                IO.Combo.Input("model", options=["base", "pro"], default="pro"),
                IO.Int.Input(
                    "width_mm",
                    default=40,
                    min=20,
                    max=600,
                    tooltip="Width of the whole image, transparent margins included.",
                ),
                IO.Float.Input("height_mm", default=1.3, min=0.1, max=50.0, step=0.1, tooltip="Relief height."),
                IO.Combo.Input("style", options=["emboss", "engrave"]),
                IO.DynamicCombo.Input(
                    "background",
                    options=[
                        IO.DynamicCombo.Option(
                            "remove",
                            [
                                IO.Float.Input(
                                    "strength",
                                    default=0.02,
                                    min=0.0,
                                    max=1.0,
                                    step=0.01,
                                    tooltip="Higher values cut away more of the image around the subject.",
                                ),
                            ],
                        ),
                        IO.DynamicCombo.Option(
                            "keep",
                            [
                                IO.Combo.Input("base_shape", options=["square", "circle"]),
                                IO.Float.Input("base_thickness_mm", default=1.0, min=0.1, max=20.0, step=0.1),
                            ],
                        ),
                    ],
                    tooltip="Remove cuts the relief to the subject's outline; keep builds it on a base plate.",
                ),
                IO.Combo.Input("format", options=list(FORMATS)),
                _seed_input(),
            ],
            outputs=[IO.File3DAny.Output(display_name="model_3d")],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":0.286}'),
        )

    @classmethod
    async def execute(
        cls,
        image: Input.Image,
        model: str,
        width_mm: int,
        height_mm: float,
        style: str,
        background: dict,
        format: str,
        seed: int,
    ) -> IO.NodeOutput:
        keep = background["background"] == "keep"
        result = await router_op(
            cls,
            "hi3d/relief",
            response_model=Hi3DTaskResult,
            data=Hi3DReliefRequest(
                image=await upload_image_to_comfyapi(cls, image),
                model_type=model,
                width=width_mm,
                height_relief=height_mm,
                sculpmode="1" if style == "engrave" else "0",
                rmbg="0" if keep else "1",
                degree_rmbg=None if keep else background["strength"],
                shape_base=("1" if background["base_shape"] == "circle" else "0") if keep else None,
                thickness_base=background["base_thickness_mm"] if keep else None,
                format={"GLB": "4", "STL": "3"}[format],
            ),
        )
        return IO.NodeOutput(await _download(result, format.lower()))


class Hi3DSplitModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hi3DSplitModelNode",
            display_name="Hi3D: Split Model",
            category="partner/3d/Hi3D",
            description="Cut a model into printable parts with Hi3D. Each part is a separate mesh in the GLB.",
            inputs=[
                _model_3d_input(
                    "GLB, STL or OBJ model up to 200 MB.", [IO.File3DSTL, IO.File3DOBJ, IO.File3DAny]
                ),
                IO.DynamicCombo.Input(
                    "mode",
                    options=[
                        IO.DynamicCombo.Option(
                            "character",
                            [
                                IO.Combo.Input(
                                    "template",
                                    options=list(SPLIT_TEMPLATES),
                                    default="6 parts: head, torso, 2 arms, 2 legs",
                                ),
                                IO.Combo.Input("joint", options=["none", "ball", "dovetail", "pin"], default="ball"),
                                IO.Boolean.Input(
                                    "merge_joints",
                                    default=True,
                                    tooltip="Attach the joints to the parts instead of making them separate pieces. "
                                    "Ignored when joint is none.",
                                ),
                            ],
                        ),
                        IO.DynamicCombo.Option(
                            "general",
                            [IO.Combo.Input("detail", options=["low", "medium", "high"], default="medium")],
                        ),
                    ],
                ),
                _seed_input(),
            ],
            outputs=[IO.File3DGLB.Output(display_name="GLB")],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":0.572}'),
        )

    @classmethod
    async def execute(cls, model_3d: Types.File3D, mode: dict, seed: int) -> IO.NodeOutput:
        file_format = model_3d.format or "glb"
        if file_format not in ("glb", "stl", "obj"):
            raise ValueError(f"model_3d must be a GLB, STL or OBJ file, got {file_format}")
        character = mode["mode"] == "character"
        joint = mode["joint"] if character else None
        result = await router_op(
            cls,
            "hi3d/split",
            response_model=Hi3DTaskResult,
            data=Hi3DSplitRequest(
                mesh_url=await upload_3d_model_to_comfyapi(cls, model_3d, file_format),
                model=mode["mode"],
                part=SPLIT_TEMPLATES[mode["template"]] if character else None,
                joint=joint,
                merge=("yes" if mode["merge_joints"] else "no") if joint not in (None, "none") else None,
                level=None if character else mode["detail"],
                format="2",
            ),
        )
        return IO.NodeOutput(await _download(result, "glb"))


class Hi3DMulticolorModelNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hi3DMulticolorModelNode",
            display_name="Hi3D: Multicolor Model",
            category="partner/3d/Hi3D",
            description="Reduce a textured model to a few flat colours for multi-material 3D printing with Hi3D.",
            inputs=[
                _model_3d_input("A textured GLB model.", [IO.File3DAny]),
                IO.Int.Input("colors", default=4, min=0, max=8, tooltip="0 uses as many colours as needed."),
                IO.Combo.Input("format", options=["GLB", "3MF"], tooltip="3MF opens in slicers; it has no preview."),
                _seed_input(),
            ],
            outputs=[IO.File3DAny.Output(display_name="model_3d")],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(expr='{"type":"usd","usd":0.572}'),
        )

    @classmethod
    async def execute(cls, model_3d: Types.File3D, colors: int, format: str, seed: int) -> IO.NodeOutput:
        result = await router_op(
            cls,
            "hi3d/multicolor",
            response_model=Hi3DTaskResult,
            data=Hi3DMulticolorRequest(
                mesh_url=await _glb_url(cls, model_3d),
                number_color=colors,
                format={"GLB": "2", "3MF": "6"}[format],
            ),
        )
        return IO.NodeOutput(await _download(result, format.lower()))


class Hi3DExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            Hi3DImageToModelNode,
            Hi3DMultiViewToModelNode,
            Hi3DTextureModelNode,
            Hi3DTextureModelMultiViewNode,
            Hi3DImageToReliefNode,
            Hi3DSplitModelNode,
            Hi3DMulticolorModelNode,
        ]


async def comfy_entrypoint() -> Hi3DExtension:
    return Hi3DExtension()
