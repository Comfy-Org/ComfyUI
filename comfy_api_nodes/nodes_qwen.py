import math
import re

import torch
from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension
from comfy_api_nodes.apis.qwen import (
    QwenImageContentItem,
    QwenImageGenerationRequest,
    QwenImageGenerationResponse,
    QwenImageInputField,
    QwenImageMessage,
    QwenImageParametersField,
)
from comfy_api_nodes.util import (
    download_url_to_image_tensor,
    pad_images_to_common_channels,
    router_op,
    tensor_to_base64_string,
    tensor_to_bytesio,
    upload_file_to_comfyapi,
    validate_string,
)

QWEN_IMAGE_30_MODELS = ["qwen-image-3.0-pro", "qwen-image-3.0"]
MIN_AREA = 262144  # 512*512
MAX_AREA = 6553600  # 2560*2560
EDIT_MAX_AREA = 5992704
MAX_ASPECT = 8  # the API allows aspect ratios from 1:8 to 8:1
MAX_INPUT_BYTES = 10 * 1024 * 1024  # the API rejects decoded input images over 10MB
TRANSPARENT_PROMPT = "\nTransparent background."  # force_rgba alone often returns an opaque alpha channel

_IMAGE_REF_RE = re.compile(r"@image(?P<idx>\d*)(?!\w)", re.IGNORECASE | re.ASCII)


def _resolve_image_refs(prompt: str, total_images: int) -> str:
    """Rewrite @Image1-style references (shared partner-node syntax, 1-based; an unnumbered
    @image means the first image) into the plain 'Image N' wording the model resolves
    natively. A tag counts only at a word boundary or right after a previous tag, so
    adjacent tags like '@Image1@Image2' all resolve while addresses like user@image1.com
    pass through untouched."""
    parts = []
    pos = 0
    prev_end = -1
    for match in _IMAGE_REF_RE.finditer(prompt):
        start = match.start()
        if start > 0 and start != prev_end and (prompt[start - 1].isalnum() or prompt[start - 1] == "_"):
            continue
        idx = int(match.group("idx") or 1)
        if not 1 <= idx <= total_images:
            raise ValueError(
                f"The prompt references @Image{idx}, but only {total_images} reference images "
                f"are connected (a batched input counts once per image)."
            )
        parts.append(prompt[pos:start])
        parts.append(f"Image {idx}")
        pos = match.end()
        prev_end = match.end()
    parts.append(prompt[pos:])
    return "".join(parts)


def _validate_size(width: int, height: int, max_area: int) -> None:
    if not MIN_AREA <= width * height <= max_area:
        side = math.isqrt(max_area)
        raise ValueError(
            f"Image area must be between {MIN_AREA} (512x512) and {max_area} ({side}x{side}) pixels; "
            f"got {width}x{height} = {width * height}."
        )
    if width > MAX_ASPECT * height or height > MAX_ASPECT * width:
        raise ValueError(f"Aspect ratio must be between 1:8 and 8:1; got {width}x{height}.")


def _fit_to_size(width: int, height: int) -> tuple[int, int]:
    """Scale dimensions into the supported pixel area and 1:8..8:1 aspect range, preserving
    the aspect ratio where possible."""
    if width > MAX_ASPECT * height:
        height = math.ceil(width / MAX_ASPECT)
    elif height > MAX_ASPECT * width:
        width = math.ceil(height / MAX_ASPECT)
    area = width * height
    if area < MIN_AREA:
        scale = math.sqrt(MIN_AREA / area)
        width, height = math.ceil(width * scale), math.ceil(height * scale)
    elif math.ceil(width / 16) * math.ceil(height / 16) * 256 > EDIT_MAX_AREA:
        scale = math.sqrt(EDIT_MAX_AREA / area)
        width, height = math.floor(width * scale / 16) * 16, math.floor(height * scale / 16) * 16
    # rounding can push the ratio a hair past the limit; trimming only ever shrinks the area
    return min(width, MAX_ASPECT * height), min(height, MAX_ASPECT * width)


def _image_data_uri(image: torch.Tensor) -> str:
    """PNG data URI of an RGB view of the image, downscaled to <=2048x2048; falls back to
    JPEG when the PNG exceeds the API's decoded-size cap (e.g. noisy, incompressible images)."""
    image = image[..., :3]
    b64 = tensor_to_base64_string(image, total_pixels=2048 * 2048)
    if len(b64) * 3 > MAX_INPUT_BYTES * 4:
        return "data:image/jpeg;base64," + tensor_to_base64_string(
            image, total_pixels=2048 * 2048, mime_type="image/jpeg"
        )
    return "data:image/png;base64," + b64


def _flatten_on_white(image: torch.Tensor) -> torch.Tensor:
    alpha = image[..., 3:4]
    return image[..., :3] * alpha + (1 - alpha)


async def _upload_reference_image(cls: type[IO.ComfyNode], image: torch.Tensor, wait_label: str) -> str:
    """Uploads the image with its alpha channel, in the first of these forms that fits the API's size cap."""
    for total_pixels, mime_type in (
        (EDIT_MAX_AREA, "image/png"),
        (2048 * 2048, "image/png"),
        (2048 * 2048, "image/webp"),
    ):
        data = tensor_to_bytesio(image, total_pixels=total_pixels, mime_type=mime_type)
        if data.getbuffer().nbytes <= MAX_INPUT_BYTES:
            break
    return await upload_file_to_comfyapi(cls, data, data.name, mime_type, wait_label)


async def _download_result_images(response: QwenImageGenerationResponse) -> torch.Tensor:
    if not response.output:
        raise Exception(f"An unknown error occurred: {response.code} - {response.message}")
    urls = [
        item.image
        for choice in response.output.choices
        if choice.message
        for item in choice.message.content
        if item.image
    ]
    if not urls:
        raise Exception(f"The response contains no images: {response.code} - {response.message}")
    return torch.cat(pad_images_to_common_channels([await download_url_to_image_tensor(url) for url in urls]))


def _size_inputs(max_area: int) -> list[IO.Int.Input]:
    side = math.isqrt(max_area)
    return [
        IO.Int.Input(
            "width",
            default=1024,
            min=256,
            max=2560,
            step=16,
            tooltip=f"The total pixel area must be between 512x512 and {side}x{side}; "
            "any aspect ratio within that area works.",
        ),
        IO.Int.Input(
            "height",
            default=1024,
            min=256,
            max=2560,
            step=16,
            tooltip=f"The total pixel area must be between 512x512 and {side}x{side}; "
            "any aspect ratio within that area works.",
        ),
    ]


def _t2i_model_option(model_id: str) -> IO.DynamicCombo.Option:
    return IO.DynamicCombo.Option(
        model_id,
        [
            IO.String.Input(
                "prompt",
                multiline=True,
                default="",
                tooltip="Prompt describing the image. Supports English and Chinese.",
            ),
            IO.String.Input(
                "negative_prompt",
                multiline=True,
                default="",
                tooltip="Negative prompt describing what to avoid.",
            ),
            *_size_inputs(MAX_AREA),
        ],
    )


def _t2i_35_model_option() -> IO.DynamicCombo.Option:
    return IO.DynamicCombo.Option(
        "qwen-image-3.5",
        [
            IO.String.Input("prompt", multiline=True, default=""),
            IO.Combo.Input(
                "background",
                options=["auto", "transparent"],
                default="auto",
                tooltip="'transparent' returns images with an alpha channel and works best when the prompt "
                "describes an isolated subject. 'auto' follows the prompt.",
            ),
            *_size_inputs(MAX_AREA),
        ],
    )


def _edit_model_option(model_id: str) -> IO.DynamicCombo.Option:
    return IO.DynamicCombo.Option(
        model_id,
        [
            IO.Autogrow.Input(
                "images",
                template=IO.Autogrow.TemplateNames(
                    IO.Image.Input("image"),
                    names=["image_1", "image_2", "image_3"],
                    min=1,
                ),
                tooltip="1-3 reference images. Refer to them in the prompt as @Image1, @Image2, "
                "@Image3, numbered in input order; a batched input counts once per image.",
            ),
            IO.String.Input(
                "prompt",
                multiline=True,
                default="",
                tooltip="Editing instructions. Supports English and Chinese, "
                "and @Image1-style references to the input images.",
            ),
            IO.String.Input(
                "negative_prompt",
                multiline=True,
                default="",
                tooltip="Negative prompt describing what to avoid.",
            ),
        ],
    )


def _edit_35_model_option() -> IO.DynamicCombo.Option:
    return IO.DynamicCombo.Option(
        "qwen-image-3.5",
        [
            IO.Autogrow.Input(
                "images",
                template=IO.Autogrow.TemplateNames(
                    IO.Image.Input("image"),
                    names=[f"image_{i}" for i in range(1, 11)],
                    min=1,
                ),
                tooltip="1-10 reference images. Refer to them in the prompt as @Image1, @Image2 and so on, "
                "numbered in input order; a batched input counts once per image.",
            ),
            IO.String.Input(
                "prompt",
                multiline=True,
                default="",
                tooltip="Editing instructions. Supports @Image1-style references to the input images.",
            ),
            IO.Combo.Input(
                "mode",
                options=["standard", "consistent", "transparent"],
                default="standard",
                tooltip="'consistent' tries to keep everything outside the requested edit unchanged and can't remove "
                "the background. With several images, the prompt decides which one is edited; with 'prompt_extend' "
                "off, it is always the first. 'transparent' returns images with an alpha channel.",
            ),
        ],
    )


class QwenImageTextToImageApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QwenImageTextToImageApi",
            display_name="Qwen Image 3 Text to Image",
            category="partner/image/Qwen",
            description="Generates images from a text prompt using the Qwen-Image 3.5 and 3.0 models.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        _t2i_35_model_option(),
                        *(_t2i_model_option(model_id) for model_id in QWEN_IMAGE_30_MODELS),
                    ],
                    tooltip="Model to use.",
                ),
                IO.Int.Input(
                    "n",
                    default=1,
                    min=1,
                    max=6,
                    display_mode=IO.NumberDisplay.number,
                    tooltip="Number of images to generate, returned as a batch.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    step=1,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed to use for generation.",
                ),
                IO.Boolean.Input(
                    "prompt_extend",
                    default=True,
                    tooltip="Whether to enhance the prompt with AI assistance.",
                    advanced=True,
                ),
                IO.Boolean.Input(
                    "watermark",
                    default=False,
                    tooltip="Whether to add an AI-generated watermark to the result.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.Image.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.width", "model.height", "n"]),
                expr="""
                (
                  $rates := $lookup({
                    "qwen-image-3.5": {"1k": 0.01716, "2k": 0.03432},
                    "qwen-image-3.0-pro": {"1k": 0.0572, "2k": 0.10725},
                    "qwen-image-3.0": {"1k": 0.0429, "2k": 0.0429}
                  }, widgets.model);
                  $area := $lookup(widgets, "model.width") * $lookup(widgets, "model.height");
                  {"type":"usd","usd": ($area > 2250000 ? $rates."2k" : $rates."1k") * widgets.n}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        model: dict,
        n: int = 1,
        seed: int = 42,
        prompt_extend: bool = True,
        watermark: bool = False,
    ):
        validate_string(model["prompt"], strip_whitespace=False, min_length=1)
        width, height = model["width"], model["height"]
        _validate_size(width, height, MAX_AREA)
        transparent = model.get("background") == "transparent"
        prompt = model["prompt"] + TRANSPARENT_PROMPT if transparent else model["prompt"]
        response = await router_op(
            cls,
            f"qwen/{model['model']}",
            response_model=QwenImageGenerationResponse,
            data=QwenImageGenerationRequest(
                model=model["model"],
                input=QwenImageInputField(
                    messages=[QwenImageMessage(content=[QwenImageContentItem(text=prompt)])],
                ),
                parameters=QwenImageParametersField(
                    size=f"{width}*{height}",
                    n=n,
                    seed=seed,
                    prompt_extend=prompt_extend,
                    watermark=watermark,
                    negative_prompt=model.get("negative_prompt") or None,
                    force_rgba=transparent or None,
                ),
            ),
        )
        return IO.NodeOutput(await _download_result_images(response))


class QwenImageEditApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="QwenImageEditApi",
            display_name="Qwen Image 3 Edit",
            category="partner/image/Qwen",
            description="Edits or combines reference images guided by a text prompt "
            "using the Qwen-Image 3.5 and 3.0 models.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        _edit_35_model_option(),
                        *(_edit_model_option(model_id) for model_id in QWEN_IMAGE_30_MODELS),
                    ],
                    tooltip="Model to use.",
                ),
                IO.DynamicCombo.Input(
                    "size",
                    options=[
                        IO.DynamicCombo.Option("match input", []),
                        IO.DynamicCombo.Option("auto", []),
                        IO.DynamicCombo.Option("custom", _size_inputs(EDIT_MAX_AREA)),
                    ],
                    tooltip="Output resolution. 'match input' reuses the first reference image's size, "
                    "'auto' lets the model pick a size with the same aspect ratio, "
                    "'custom' sets an explicit width and height.",
                ),
                IO.Int.Input(
                    "n",
                    default=1,
                    min=1,
                    max=6,
                    display_mode=IO.NumberDisplay.number,
                    tooltip="Number of images to generate, returned as a batch.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    step=1,
                    display_mode=IO.NumberDisplay.number,
                    control_after_generate=True,
                    tooltip="Seed to use for generation.",
                ),
                IO.Boolean.Input(
                    "prompt_extend",
                    default=True,
                    tooltip="Whether to enhance the prompt with AI assistance.",
                    advanced=True,
                ),
                IO.Boolean.Input(
                    "watermark",
                    default=False,
                    tooltip="Whether to add an AI-generated watermark to the result.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.Image.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(
                    widgets=["model", "size", "size.width", "size.height", "n"],
                    input_groups=["model.images"],
                ),
                expr="""
                (
                  $rates := $lookup({
                    "qwen-image-3.5": {"input": 0.01144, "1k": 0.01716, "2k": 0.03432},
                    "qwen-image-3.0-pro": {"input": 0.00429, "1k": 0.0572, "2k": 0.10725},
                    "qwen-image-3.0": {"input": 0.00429, "1k": 0.0429, "2k": 0.0429}
                  }, widgets.model);
                  $custom := widgets.size = "custom";
                  $inputCost := $rates.input * $max([$lookup(inputGroups, "model.images"), 1]);
                  $area := $custom ? $lookup(widgets, "size.width") * $lookup(widgets, "size.height") : 0;
                  $custom or $rates."1k" = $rates."2k"
                    ? {"type":"usd",
                       "usd": ($area > 2250000 ? $rates."2k" : $rates."1k") * widgets.n + $inputCost}
                    : {"type":"range_usd",
                       "min_usd": $rates."1k" * widgets.n + $inputCost,
                       "max_usd": $rates."2k" * widgets.n + $inputCost}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        model: dict,
        size: dict,
        n: int = 1,
        seed: int = 42,
        prompt_extend: bool = True,
        watermark: bool = False,
    ):
        validate_string(model["prompt"], strip_whitespace=False, min_length=1)
        reference_images = [image for key in model["images"] for image in model["images"][key]]
        is_35 = model["model"] == "qwen-image-3.5"
        max_images = 10 if is_35 else 3
        if len(reference_images) > max_images:
            raise ValueError(
                f"A maximum of {max_images} reference images is supported; got {len(reference_images)} "
                f"(a batched input counts once per image)."
            )
        prompt = _resolve_image_refs(model["prompt"], len(reference_images))
        mode = model.get("mode")
        if mode == "transparent":
            prompt += TRANSPARENT_PROMPT
        if size["size"] == "custom":
            _validate_size(size["width"], size["height"], EDIT_MAX_AREA)
            size_str = f"{size['width']}*{size['height']}"
        elif size["size"] == "match input":
            height, width = reference_images[0].shape[0], reference_images[0].shape[1]
            width, height = _fit_to_size(width, height)
            size_str = f"{width}*{height}"
        else:  # auto: the API picks a size preserving the input aspect ratio (1.9-4.2 MP)
            size_str = None
        if is_35:
            if mode == "consistent":  # the API refuses consistent edits that involve transparency
                reference_images = [
                    _flatten_on_white(image) if image.shape[-1] == 4 else image for image in reference_images
                ]
            total = len(reference_images)
            content = [
                QwenImageContentItem(image=await _upload_reference_image(cls, image, f"Uploading ({i}/{total})"))
                for i, image in enumerate(reference_images, 1)
            ]
        else:
            content = [QwenImageContentItem(image=_image_data_uri(image)) for image in reference_images]
        content.append(QwenImageContentItem(text=prompt))
        response = await router_op(
            cls,
            f"qwen/{model['model']}",
            response_model=QwenImageGenerationResponse,
            data=QwenImageGenerationRequest(
                model=model["model"],
                input=QwenImageInputField(messages=[QwenImageMessage(content=content)]),
                parameters=QwenImageParametersField(
                    size=size_str,
                    n=n,
                    seed=seed,
                    prompt_extend=prompt_extend,
                    watermark=watermark,
                    negative_prompt=model.get("negative_prompt") or None,
                    consistent_edit=mode == "consistent" or None,
                    force_rgba=mode == "transparent" or None,
                ),
            ),
        )
        return IO.NodeOutput(await _download_result_images(response))


class QwenApiExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            QwenImageTextToImageApi,
            QwenImageEditApi,
        ]


async def comfy_entrypoint() -> QwenApiExtension:
    return QwenApiExtension()
