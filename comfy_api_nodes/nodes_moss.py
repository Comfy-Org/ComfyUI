import json
import math

from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension
from comfy_api_nodes.apis.moss import MossImageRequest, MossImageResponse, MossImageWatermark
from comfy_api_nodes.util import download_url_to_image_tensor, router_op, validate_string

_MODELS = {
    "MOSS-Image-SFT-1.0": "moss-image-sft-1.0",
    "MOSS-Image-Base-1.0": "moss-image-base-1.0",
}
_SIZES = {
    "1K": {
        "21:9": (1552, 672),
        "2:1": (1440, 720),
        "16:9": (1360, 768),
        "3:2": (1248, 832),
        "4:3": (1184, 880),
        "1:1": (1024, 1024),
        "3:4": (880, 1184),
        "2:3": (832, 1248),
        "9:16": (768, 1360),
        "1:2": (720, 1440),
        "9:21": (672, 1552),
    },
    "2K": {
        "21:9": (2048, 880),
        "2:1": (2048, 1024),
        "16:9": (1920, 1088),
        "3:2": (1760, 1184),
        "4:3": (1664, 1248),
        "1:1": (1440, 1440),
        "3:4": (1248, 1664),
        "2:3": (1184, 1760),
        "9:16": (1088, 1920),
        "1:2": (1024, 2048),
        "9:21": (880, 2048),
    },
}
_MAX_PROMPT_LENGTH = 32000


def _layout_prompt(prompt: str, elements: list, width: int, height: int) -> str:
    items = []
    for element in elements:
        is_text = element.get("type") == "text"
        item = {"label": "text" if is_text else "object", "caption": element.get("desc", "")}
        if is_text:
            item["text"] = element.get("text", "")
        if element.get("color_palette"):
            item["palette"] = element["color_palette"]
        top, left, bottom, right = element["bbox"]
        item["bbox"] = [
            top * height // 1000 - height // 2,
            left * width // 1000 - width // 2,
            math.ceil(bottom * height / 1000) - height // 2,
            math.ceil(right * width / 1000) - width // 2,
        ]
        items.append(item)
    layout = {
        "summary": {"caption": prompt},
        "items": items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


class MossImageNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="MossImageNode",
            display_name="MOSS Image",
            category="partner/image/MOSS",
            description="Generates an image with MOSS Image from a prompt, with optional bounding boxes that place "
            "objects and text.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What to generate. With bounding boxes, describe the overall scene and style here. "
                    "Prompt and boxes together work best below 10,000 characters.",
                ),
                IO.Array.Input(
                    "bounding_boxes",
                    optional=True,
                    tooltip="Optional boxes from Create Bounding Boxes that place objects or text in the image. "
                    "Positions are relative to the canvas, so give it the image's aspect ratio.",
                ),
                IO.Combo.Input(
                    "model",
                    options=list(_MODELS),
                    default="MOSS-Image-SFT-1.0",
                    tooltip="SFT renders text more reliably. Base is the model before fine-tuning, with a different "
                    "look.",
                ),
                IO.Combo.Input("aspect_ratio", options=list(_SIZES["1K"]), default="1:1"),
                IO.Combo.Input("resolution", options=list(_SIZES), default="1K"),
                IO.String.Input(
                    "negative_prompt",
                    multiline=True,
                    default="",
                    tooltip="What to show less of. Has no effect at guidance scale 1.",
                ),
                IO.Boolean.Input(
                    "prompt_enhance",
                    default=False,
                    tooltip="Let MOSS rewrite the prompt with more detail, which helps short prompts most. Results "
                    "then vary even with the same seed. Not used or charged when bounding boxes are connected.",
                ),
                IO.Int.Input("seed", default=42, min=0, max=2147483647, control_after_generate=True),
                IO.Float.Input(
                    "guidance_scale",
                    default=3.0,
                    min=1.0,
                    max=10.0,
                    step=0.1,
                    advanced=True,
                    tooltip="How closely to follow the prompt. MOSS recommends 3 to 6, higher for short prompts.",
                ),
                IO.Int.Input(
                    "steps",
                    default=50,
                    min=1,
                    max=100,
                    advanced=True,
                    tooltip="Fewer steps are faster but less detailed. MOSS recommends at least 50.",
                ),
                IO.Boolean.Input(
                    "watermark",
                    default=False,
                    advanced=True,
                    tooltip='Whether to add an "AI generated" watermark to the image.',
                ),
            ],
            outputs=[IO.Image.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["resolution", "prompt_enhance"], inputs=["bounding_boxes"]),
                expr="""
                (
                  $enhanced := widgets.prompt_enhance = true and inputs.bounding_boxes.connected != true;
                  $prices := $enhanced ? {"1k": 0.06578, "2k": 0.09152} : {"1k": 0.05148, "2k": 0.07722};
                  {"type": "usd", "usd": $lookup($prices, widgets.resolution)}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: str,
        aspect_ratio: str,
        resolution: str,
        negative_prompt: str,
        prompt_enhance: bool,
        seed: int,
        guidance_scale: float,
        steps: int,
        watermark: bool,
        bounding_boxes: list | None = None,
    ) -> IO.NodeOutput:
        width, height = _SIZES[resolution][aspect_ratio]
        if bounding_boxes:
            prompt = _layout_prompt(prompt, bounding_boxes, width, height)
        validate_string(prompt, min_length=1, max_length=_MAX_PROMPT_LENGTH)
        validate_string(negative_prompt, field_name="negative_prompt", max_length=_MAX_PROMPT_LENGTH)
        response = await router_op(
            cls,
            f"moss/{_MODELS[model]}",
            response_model=MossImageResponse,
            data=MossImageRequest(
                model=_MODELS[model],
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                prompt_enhance=prompt_enhance and bounding_boxes is None,
                size=f"{width}x{height}",
                seed=seed,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                output_watermark=MossImageWatermark(enabled=watermark),
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.data[0].url))


class MossExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [MossImageNode]


async def comfy_entrypoint() -> MossExtension:
    return MossExtension()
