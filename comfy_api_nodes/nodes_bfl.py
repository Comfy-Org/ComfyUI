import json
import math
import re

import torch
from pydantic import BaseModel
from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input
from comfy_api_nodes.apis.bfl import (
    BFLFluxEraseRequest,
    BFLFluxExpandImageRequest,
    BFLFluxFillImageRequest,
    BFLFluxKontextProGenerateRequest,
    BFLFluxProUltraGenerateRequest,
    BFLFluxStatusResponse,
    BFLFluxVideoEditRequest,
    BFLFluxVideoUpscaleRequest,
    BFLFluxVTORequest,
    Flux2ProGenerateRequest,
    Flux31ImageRequest,
    Flux31ImageToVideoRequest,
    Flux31ReferenceToVideoRequest,
    Flux31VideoReference,
    Flux31VideoRequest,
    Flux3ImageRequest,
    Flux3ImageToVideoRequest,
    Flux3MaxKeyframe,
    Flux3MaxResult,
    Flux3MaxVideoRequest,
    Flux3TextToVideoRequest,
    Flux3VideoContinuationRequest,
)
from comfy_api_nodes.util import (
    bake_video_rotation,
    convert_mask_to_image,
    download_url_to_image_tensor,
    downscale_video_to_max_pixels,
    download_url_to_video_output,
    get_number_of_images,
    resize_mask_to_image,
    router_op,
    tensor_to_base64_string,
    tensor_to_bytesio,
    upload_audio_to_comfyapi,
    upload_file_to_comfyapi,
    upload_image_to_comfyapi,
    upload_images_to_comfyapi,
    upload_video_to_comfyapi,
    validate_aspect_ratio_string,
    validate_audio_duration,
    validate_image_dimensions,
    validate_string,
    validate_video_dimensions,
    validate_video_duration,
)


class FluxProUltraImageNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxProUltraImageNode",
            display_name="Flux 1.1 [pro] Ultra Image",
            category="partner/image/BFL",
            description="Generates images using Flux Pro 1.1 Ultra via api based on prompt and resolution.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the image generation",
                ),
                IO.Boolean.Input(
                    "prompt_upsampling",
                    default=False,
                    tooltip="Whether to perform upsampling on the prompt. "
                    "If active, automatically modifies the prompt for more creative generation, "
                    "but results are nondeterministic (same seed will not produce exactly the same result).",
                    advanced=True,
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
                ),
                IO.String.Input(
                    "aspect_ratio",
                    default="16:9",
                    tooltip="Aspect ratio of image; must be between 1:4 and 4:1.",
                ),
                IO.Boolean.Input(
                    "raw",
                    default=False,
                    tooltip="When True, generate less processed, more natural-looking images.",
                ),
                IO.Image.Input(
                    "image_prompt",
                    optional=True,
                ),
                IO.Float.Input(
                    "image_prompt_strength",
                    default=0.1,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Blend between the prompt and the image prompt.",
                    optional=True,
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
                expr="""{"type":"usd","usd":0.06}""",
            ),
        )

    @classmethod
    def validate_inputs(cls, aspect_ratio: str):
        validate_aspect_ratio_string(aspect_ratio, (1, 4), (4, 1))
        return True

    @classmethod
    async def execute(
        cls,
        prompt: str,
        aspect_ratio: str,
        prompt_upsampling: bool = False,
        raw: bool = False,
        seed: int = 0,
        image_prompt: Input.Image | None = None,
        image_prompt_strength: float = 0.1,
    ) -> IO.NodeOutput:
        if image_prompt is None:
            validate_string(prompt, strip_whitespace=False)
        else:
            validate_image_dimensions(image_prompt, min_width=256, min_height=256)
        response = await router_op(
            cls,
            "bfl/flux-pro-1.1-ultra",
            response_model=BFLFluxStatusResponse,
            data=BFLFluxProUltraGenerateRequest(
                prompt=prompt,
                prompt_upsampling=prompt_upsampling,
                seed=seed,
                aspect_ratio=aspect_ratio,
                raw=raw,
                image_prompt=(image_prompt if image_prompt is None else tensor_to_base64_string(image_prompt)),
                image_prompt_strength=(None if image_prompt is None else round(image_prompt_strength, 2)),
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


class FluxKontextProImageNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id=cls.NODE_ID,
            display_name=cls.DISPLAY_NAME,
            category="partner/image/BFL",
            description="Edits images using Flux.1 Kontext [pro] via api based on prompt and aspect ratio.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the image generation - specify what and how to edit.",
                ),
                IO.String.Input(
                    "aspect_ratio",
                    default="16:9",
                    tooltip="Aspect ratio of image; must be between 1:4 and 4:1.",
                ),
                IO.Float.Input(
                    "guidance",
                    default=3.0,
                    min=0.1,
                    max=99.0,
                    step=0.1,
                    tooltip="Guidance strength for the image generation process",
                ),
                IO.Int.Input(
                    "steps",
                    default=50,
                    min=1,
                    max=150,
                    tooltip="Number of steps for the image generation process",
                ),
                IO.Int.Input(
                    "seed",
                    default=1234,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
                ),
                IO.Boolean.Input(
                    "prompt_upsampling",
                    default=False,
                    tooltip="Whether to perform upsampling on the prompt. If active, automatically modifies the prompt for more creative generation, but results are nondeterministic (same seed will not produce exactly the same result).",
                    advanced=True,
                ),
                IO.Image.Input(
                    "input_image",
                    optional=True,
                ),
            ],
            outputs=[IO.Image.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
        )

    MODEL = "bfl/flux-kontext-pro"
    NODE_ID = "FluxKontextProImageNode"
    DISPLAY_NAME = "Flux.1 Kontext [pro] Image"

    @classmethod
    async def execute(
        cls,
        prompt: str,
        aspect_ratio: str,
        guidance: float,
        steps: int,
        input_image: Input.Image | None = None,
        seed=0,
        prompt_upsampling=False,
    ) -> IO.NodeOutput:
        validate_aspect_ratio_string(aspect_ratio, (1, 4), (4, 1))
        if input_image is None:
            validate_string(prompt, strip_whitespace=False)
        response = await router_op(
            cls,
            cls.MODEL,
            response_model=BFLFluxStatusResponse,
            data=BFLFluxKontextProGenerateRequest(
                prompt=prompt,
                prompt_upsampling=prompt_upsampling,
                guidance=round(guidance, 1),
                steps=steps,
                seed=seed,
                aspect_ratio=aspect_ratio,
                input_image=(input_image if input_image is None else tensor_to_base64_string(input_image)),
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


class FluxKontextMaxImageNode(FluxKontextProImageNode):

    DESCRIPTION = "Edits images using Flux.1 Kontext [max] via api based on prompt and aspect ratio."
    MODEL = "bfl/flux-kontext-max"
    NODE_ID = "FluxKontextMaxImageNode"
    DISPLAY_NAME = "Flux.1 Kontext [max] Image"


class FluxProExpandNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxProExpandNode",
            display_name="Flux.1 Expand Image",
            category="partner/image/BFL",
            description="Outpaints image based on prompt.",
            inputs=[
                IO.Image.Input("image"),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the image generation",
                ),
                IO.Boolean.Input(
                    "prompt_upsampling",
                    default=False,
                    tooltip="Whether to perform upsampling on the prompt. "
                    "If active, automatically modifies the prompt for more creative generation, "
                    "but results are nondeterministic (same seed will not produce exactly the same result).",
                    advanced=True,
                ),
                IO.Int.Input(
                    "top",
                    default=0,
                    min=0,
                    max=2048,
                    tooltip="Number of pixels to expand at the top of the image",
                ),
                IO.Int.Input(
                    "bottom",
                    default=0,
                    min=0,
                    max=2048,
                    tooltip="Number of pixels to expand at the bottom of the image",
                ),
                IO.Int.Input(
                    "left",
                    default=0,
                    min=0,
                    max=2048,
                    tooltip="Number of pixels to expand at the left of the image",
                ),
                IO.Int.Input(
                    "right",
                    default=0,
                    min=0,
                    max=2048,
                    tooltip="Number of pixels to expand at the right of the image",
                ),
                IO.Float.Input(
                    "guidance",
                    default=60,
                    min=1.5,
                    max=100,
                    tooltip="Guidance strength for the image generation process",
                ),
                IO.Int.Input(
                    "steps",
                    default=50,
                    min=15,
                    max=50,
                    tooltip="Number of steps for the image generation process",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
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
                expr="""{"type":"usd","usd":0.05}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        image: Input.Image,
        prompt: str,
        prompt_upsampling: bool,
        top: int,
        bottom: int,
        left: int,
        right: int,
        steps: int,
        guidance: float,
        seed=0,
    ) -> IO.NodeOutput:
        validate_image_dimensions(image, min_width=256, min_height=256)
        response = await router_op(
            cls,
            "bfl/flux-pro-1.0-expand",
            response_model=BFLFluxStatusResponse,
            data=BFLFluxExpandImageRequest(
                prompt=prompt,
                prompt_upsampling=prompt_upsampling,
                top=top,
                bottom=bottom,
                left=left,
                right=right,
                steps=steps,
                guidance=guidance,
                seed=seed,
                image=tensor_to_base64_string(image),
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


class FluxProFillNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxProFillNode",
            display_name="Flux.1 Fill Image",
            category="partner/image/BFL",
            description="Inpaints image based on mask and prompt.",
            inputs=[
                IO.Image.Input("image"),
                IO.Mask.Input("mask"),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the image generation",
                ),
                IO.Boolean.Input(
                    "prompt_upsampling",
                    default=False,
                    tooltip="Whether to perform upsampling on the prompt. "
                    "If active, automatically modifies the prompt for more creative generation, "
                    "but results are nondeterministic (same seed will not produce exactly the same result).",
                    advanced=True,
                ),
                IO.Float.Input(
                    "guidance",
                    default=60,
                    min=1.5,
                    max=100,
                    tooltip="Guidance strength for the image generation process",
                ),
                IO.Int.Input(
                    "steps",
                    default=50,
                    min=15,
                    max=50,
                    tooltip="Number of steps for the image generation process",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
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
                expr="""{"type":"usd","usd":0.05}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        image: Input.Image,
        mask: Input.Image,
        prompt: str,
        prompt_upsampling: bool,
        steps: int,
        guidance: float,
        seed=0,
    ) -> IO.NodeOutput:
        validate_image_dimensions(image, min_width=256, min_height=256)
        # prepare mask
        mask = resize_mask_to_image(mask, image)
        mask = tensor_to_base64_string(convert_mask_to_image(mask))
        response = await router_op(
            cls,
            "bfl/flux-pro-1.0-fill",
            response_model=BFLFluxStatusResponse,
            data=BFLFluxFillImageRequest(
                prompt=prompt,
                prompt_upsampling=prompt_upsampling,
                steps=steps,
                guidance=guidance,
                seed=seed,
                image=tensor_to_base64_string(image[:, :, :, :3]),  # make sure image will have alpha channel removed
                mask=mask,
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


class FluxEraseNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxEraseNode",
            display_name="Flux Erase Image",
            category="partner/image/BFL",
            description="Removes the masked object from an image and reconstructs the background. "
            "Paint the mask over what you want to erase.",
            inputs=[
                IO.Image.Input("image"),
                IO.Mask.Input("mask", tooltip="White areas are removed; black areas are preserved."),
                IO.Int.Input(
                    "dilate_pixels",
                    default=10,
                    min=0,
                    max=25,
                    tooltip="Expands the mask boundaries to ensure clean coverage of the object's edges.",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
                    optional=True,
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
                expr="""{"type":"range_usd","min_usd":0.03,"max_usd":0.06,"format":{"approximate":true}}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        image: Input.Image,
        mask: Input.Image,
        dilate_pixels: int = 10,
        seed: int = 0,
    ) -> IO.NodeOutput:
        validate_image_dimensions(image, min_width=256, min_height=256)
        mask = resize_mask_to_image(mask, image)
        mask = tensor_to_base64_string(convert_mask_to_image(mask))
        response = await router_op(
            cls,
            "bfl/erase-v1",
            response_model=BFLFluxStatusResponse,
            data=BFLFluxEraseRequest(
                image=tensor_to_base64_string(image[:, :, :, :3]),  # make sure image will have alpha channel removed
                mask=mask,
                dilate_pixels=dilate_pixels,
                seed=seed,
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


class FluxVTONode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxVTONode",
            display_name="Flux Virtual Try-On",
            category="partner/image/BFL",
            description="Virtual try-on: dresses the person in the provided garment.",
            inputs=[
                IO.Image.Input("person", tooltip="Image of the person to dress."),
                IO.Image.Input("garment", tooltip="Image of the garment to apply."),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Optional natural-language styling instruction (e.g. how the garment should fit).",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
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
                expr="""{"type":"range_usd","min_usd":0.0375,"max_usd":0.075,"format":{"approximate":true}}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        person: Input.Image,
        garment: Input.Image,
        prompt: str = "",
        seed: int = 0,
    ) -> IO.NodeOutput:
        response = await router_op(
            cls,
            "bfl/vto-v1",
            response_model=BFLFluxStatusResponse,
            data=BFLFluxVTORequest(
                prompt=prompt,
                person=tensor_to_base64_string(person[:, :, :, :3]),
                garment=tensor_to_base64_string(garment[:, :, :, :3]),
                seed=seed,
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


class Flux2ProImageNode(IO.ComfyNode):

    NODE_ID = "Flux2ProImageNode"
    DISPLAY_NAME = "Flux.2 [pro] Image"
    MODEL = "bfl/flux-2-pro"
    PRICE_BADGE_EXPR = """
    (
      $MP := 1024 * 1024;
      $outMP := $max([1, $floor(((widgets.width * widgets.height) + $MP - 1) / $MP)]);
      $outputCost := 0.03 + 0.015 * ($outMP - 1);
      inputs.images.connected
        ? {
            "type":"range_usd",
            "min_usd": $outputCost + 0.015,
            "max_usd": $outputCost + 0.12,
            "format": { "approximate": true }
          }
        : {"type":"usd","usd": $outputCost}
    )
    """

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id=cls.NODE_ID,
            display_name=cls.DISPLAY_NAME,
            category="partner/image/BFL",
            description="Generates images synchronously based on prompt and resolution.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the image generation or edit",
                ),
                IO.Int.Input(
                    "width",
                    default=1024,
                    min=256,
                    max=2048,
                    step=32,
                ),
                IO.Int.Input(
                    "height",
                    default=768,
                    min=256,
                    max=2048,
                    step=32,
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
                ),
                IO.Boolean.Input(
                    "prompt_upsampling",
                    default=True,
                    tooltip="Whether to perform upsampling on the prompt. "
                    "If active, automatically modifies the prompt for more creative generation.",
                    advanced=True,
                ),
                IO.Image.Input("images", optional=True, tooltip="Up to 9 images to be used as references."),
            ],
            outputs=[IO.Image.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["width", "height"], inputs=["images"]),
                expr=cls.PRICE_BADGE_EXPR,
            ),
            is_deprecated=True,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        prompt_upsampling: bool,
        images: Input.Image | None = None,
    ) -> IO.NodeOutput:
        reference_images = {}
        if images is not None:
            if get_number_of_images(images) > 9:
                raise ValueError("The current maximum number of supported images is 9.")
            for image_index in range(images.shape[0]):
                key_name = f"input_image_{image_index + 1}" if image_index else "input_image"
                reference_images[key_name] = tensor_to_base64_string(images[image_index], total_pixels=2048 * 2048)
        response = await router_op(
            cls,
            cls.MODEL,
            response_model=BFLFluxStatusResponse,
            data=Flux2ProGenerateRequest(
                prompt=prompt,
                width=width,
                height=height,
                seed=seed,
                prompt_upsampling=prompt_upsampling,
                **reference_images,
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


class Flux2MaxImageNode(Flux2ProImageNode):

    NODE_ID = "Flux2MaxImageNode"
    DISPLAY_NAME = "Flux.2 [max] Image"
    MODEL = "bfl/flux-2-max"
    PRICE_BADGE_EXPR = """
    (
      $MP := 1024 * 1024;
      $outMP := $max([1, $floor(((widgets.width * widgets.height) + $MP - 1) / $MP)]);
      $outputCost := 0.07 + 0.03 * ($outMP - 1);

      inputs.images.connected
        ? {
            "type":"range_usd",
            "min_usd": $outputCost + 0.03,
            "max_usd": $outputCost + 0.24,
            "format": { "approximate": true }
          }
        : {"type":"usd","usd": $outputCost}
    )
    """


_FLUX2_MODELS = {
    "Flux.2 [pro]": "bfl/flux-2-pro",
    "Flux.2 [max]": "bfl/flux-2-max",
}


def _flux2_model_inputs():
    return [
        IO.Int.Input(
            "width",
            default=1024,
            min=256,
            max=2048,
            step=32,
        ),
        IO.Int.Input(
            "height",
            default=768,
            min=256,
            max=2048,
            step=32,
        ),
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, 9)],
                min=0,
            ),
            tooltip="Optional reference image(s) for image-to-image generation. Up to 8 images.",
        ),
    ]


class Flux2ImageNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux2ImageNode",
            display_name="Flux.2 Image",
            category="partner/image/BFL",
            description="Generate images via Flux.2 [pro] or Flux.2 [max] from a prompt and optional reference images.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the image generation or edit",
                ),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option("Flux.2 [pro]", _flux2_model_inputs()),
                        IO.DynamicCombo.Option("Flux.2 [max]", _flux2_model_inputs()),
                    ],
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The random seed used for creating the noise.",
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
                depends_on=IO.PriceBadgeDepends(
                    widgets=["model", "model.width", "model.height"],
                    input_groups=["model.images"],
                ),
                expr="""
                (
                  $isMax := widgets.model = "flux.2 [max]";
                  $MP := 1024 * 1024;
                  $w := $lookup(widgets, "model.width");
                  $h := $lookup(widgets, "model.height");
                  $outMP := $max([1, $floor((($w * $h) + $MP - 1) / $MP)]);
                  $outputCost := $isMax
                    ? (0.07 + 0.03 * ($outMP - 1))
                    : (0.03 + 0.015 * ($outMP - 1));
                  $refMin := $isMax ? 0.03 : 0.015;
                  $refMax := $isMax ? 0.24 : 0.12;
                  $hasRefs := $lookup(inputGroups, "model.images") > 0;
                  $hasRefs
                    ? {
                        "type": "range_usd",
                        "min_usd": $outputCost + $refMin,
                        "max_usd": $outputCost + $refMax,
                        "format": { "approximate": true }
                      }
                    : {"type": "usd", "usd": $outputCost}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: dict,
        seed: int,
    ) -> IO.NodeOutput:
        model_choice = model["model"]
        model_id = _FLUX2_MODELS[model_choice]
        width = model["width"]
        height = model["height"]
        images_dict = model.get("images") or {}

        image_tensors: list[Input.Image] = [t for t in images_dict.values() if t is not None]
        n_images = sum(get_number_of_images(t) for t in image_tensors)
        if n_images > 8:
            raise ValueError("The current maximum number of supported images is 8.")

        flat_tensors: list[torch.Tensor] = []
        for tensor in image_tensors:
            if len(tensor.shape) == 4:
                flat_tensors.extend(tensor[i] for i in range(tensor.shape[0]))
            else:
                flat_tensors.append(tensor)

        reference_images: dict[str, str] = {}
        for idx, tensor in enumerate(flat_tensors):
            key_name = f"input_image_{idx + 1}" if idx else "input_image"
            reference_images[key_name] = tensor_to_base64_string(tensor, total_pixels=2048 * 2048)

        response = await router_op(
            cls,
            model_id,
            response_model=BFLFluxStatusResponse,
            data=Flux2ProGenerateRequest(
                prompt=prompt,
                width=width,
                height=height,
                seed=seed,
                **reference_images,
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


_FLUX3_ASPECT_RATIOS = ["auto", "21:9", "2:1", "16:9", "4:3", "1:1", "3:4", "9:16"]
_FLUX3_MIN_DURATION = 5
_FLUX3_MAX_DURATION = 20
_FLUX3_MAX_CONTINUATION_DURATION = 15
_FLUX3_DURATIONS = ["auto"] + [str(i) for i in range(_FLUX3_MIN_DURATION, _FLUX3_MAX_DURATION + 1)]
_FLUX3_RESOLUTIONS = {"720p": "hd", "1080p": "fhd", "1440p": "qhd", "2160p": "uhd"}
_FLUX3_MAX_IMAGES = 10
_FLUX3_MIN_IMAGE_SIDE = 256
_FLUX3_MAX_IMAGE_ASPECT = 64
_FLUX3_MAX_START_VIDEO_PIXELS = 3840 * 2160


def _flux3_validate_image(image: torch.Tensor) -> None:
    validate_image_dimensions(image, min_width=_FLUX3_MIN_IMAGE_SIDE, min_height=_FLUX3_MIN_IMAGE_SIDE)
    height, width = image.shape[-3], image.shape[-2]
    if max(width, height) > _FLUX3_MAX_IMAGE_ASPECT * min(width, height):
        raise ValueError(
            f"Image aspect ratio is too extreme ({width}x{height}); "
            f"FLUX 3 accepts at most {_FLUX3_MAX_IMAGE_ASPECT}:1."
        )


def _flux3_collect_images(images: dict | None, field_name: str) -> list[torch.Tensor]:
    """Flatten Autogrow slots (each possibly batched) into single images and validate them."""
    flat: list[torch.Tensor] = []
    for tensor in (images or {}).values():
        if tensor is None:
            continue
        if tensor.ndim == 4:
            flat.extend(tensor[i] for i in range(tensor.shape[0]))
        else:
            flat.append(tensor)
    if len(flat) > _FLUX3_MAX_IMAGES:
        raise ValueError(f"FLUX 3 supports at most {_FLUX3_MAX_IMAGES} {field_name}, got {len(flat)}.")
    for tensor in flat:
        _flux3_validate_image(tensor)
    return flat


def _flux3_parse_times(value: str, image_count: int, duration: int | str) -> list[float]:
    """Parse one keyframe time in seconds per image: increasing, inside the clip."""
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != image_count:
        raise ValueError(
            f"Give one time per keyframe image: got {len(parts)} time(s) for {image_count} image(s)."
        )
    try:
        times = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"Keyframe times must be numbers in seconds, comma-separated; got '{value}'.") from exc
    if not all(math.isfinite(time) for time in times):
        raise ValueError(f"Keyframe times must be finite numbers in seconds; got '{value}'.")
    if any(later - earlier < 1 / 24 - 1e-9 for earlier, later in zip(times, times[1:])):
        raise ValueError(f"Keyframe times must increase by at least 1/24 s (one frame); got {times}.")
    if times[0] < 0:
        raise ValueError(f"Keyframe times cannot be negative; got {times[0]}.")
    cap = _FLUX3_MAX_DURATION if duration == "auto" else int(duration)
    if times[-1] > cap:
        raise ValueError(f"Keyframe time {times[-1]}s is past the end of a {cap}s clip.")
    return times


class Flux3VideoNodeBase(IO.ComfyNode):
    """Shared widgets, request plumbing and polling for the FLUX 3 generation modes."""

    RATES: dict[str, float]
    DURATIONS = _FLUX3_DURATIONS

    @classmethod
    def common_inputs(cls) -> list:
        return [
            IO.Combo.Input(
                "aspect_ratio",
                options=_FLUX3_ASPECT_RATIOS,
                default="auto",
                tooltip="Output aspect ratio. 'auto' picks one from the prompt and inputs.",
            ),
            IO.Combo.Input(
                "duration",
                options=cls.DURATIONS,
                default="auto",
                tooltip="Clip length in seconds. 'auto' fits the length to the content.",
            ),
            IO.Combo.Input(
                "resolution",
                options=list(_FLUX3_RESOLUTIONS),
                default="720p",
                tooltip="Output resolution.",
            ),
            IO.Boolean.Input(
                "generate_audio",
                default=True,
                tooltip="Generate synchronized audio (ambient, speech, effects). "
                "Off produces a video with no audio track.",
            ),
            IO.Int.Input(
                "safety_tolerance",
                default=2,
                min=0,
                max=4,
                advanced=True,
                tooltip="Moderation tolerance, 0 is the strictest. Requests that send images or "
                "video are capped at 2 whatever you set here.",
            ),
            IO.Int.Input(
                "seed",
                default=42,
                min=0,
                max=0xFFFFFFFF,
                control_after_generate=True,
                tooltip="Seed to determine if node should re-run; FLUX 3 picks its own seed, so "
                "actual results are nondeterministic regardless of this value.",
            ),
        ]

    @classmethod
    def common_fields(
        cls,
        prompt: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        generate_audio: bool,
        safety_tolerance: int,
    ) -> dict:
        validate_string(prompt, field_name="prompt", min_length=1)
        return {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "duration": duration if duration == "auto" else int(duration),
            "resolution": _FLUX3_RESOLUTIONS[resolution],
            "generate_audio": generate_audio,
            "safety_tolerance": safety_tolerance,
        }

    @classmethod
    def price_badge(cls) -> IO.PriceBadge:
        return IO.PriceBadge(
            depends_on=IO.PriceBadgeDepends(widgets=["resolution", "duration"]),
            expr=f"""
                (
                  $rate := $lookup({json.dumps(cls.RATES)}, widgets.resolution);
                  $type(widgets.duration) = "string" and widgets.duration != "auto"
                    ? {{"type":"usd","usd": $rate * $number(widgets.duration)}}
                    : {{"type":"usd","usd": $rate, "format": {{"suffix": "/second"}}}}
                )
                """,
        )


async def _bfl_video_execute(cls: type[IO.ComfyNode], model: str, request: BaseModel) -> IO.NodeOutput:
    response = await router_op(cls, model, response_model=BFLFluxStatusResponse, data=request)
    return IO.NodeOutput(await download_url_to_video_output(response.result["sample"]))


class Flux3TextToVideoNode(Flux3VideoNodeBase):
    RATES = {"720p": 0.2431, "1080p": 0.4147, "1440p": 0.572, "2160p": 1.144}

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux3TextToVideoNode",
            display_name="Flux 3 Text to Video",
            category="partner/video/BFL",
            description="Generates a video with synchronized audio from a text prompt via FLUX 3.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What you want, in plain language; the prompt is interpreted and expanded "
                    "before generation. Describe ambient sound, music and speech separately for layered audio.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        generate_audio: bool,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        request = Flux3TextToVideoRequest(
            **cls.common_fields(prompt, aspect_ratio, duration, resolution, generate_audio, safety_tolerance)
        )
        return await _bfl_video_execute(cls, "bfl/flux-3-video", request)


class Flux3ImageToVideoNode(Flux3VideoNodeBase):
    RATES = {"720p": 0.2431, "1080p": 0.4147, "1440p": 0.572, "2160p": 1.144}

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux3ImageToVideoNode",
            display_name="Flux 3 Image to Video",
            category="partner/video/BFL",
            description="Animates 1 to 10 images with FLUX 3. Each image becomes a frame of the clip: "
            "one image opens it, two morph from the first to the second, and more are spread across it "
            "or pinned to times you choose.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="How the scene should move and sound; the prompt is interpreted and "
                    "expanded before generation.",
                ),
                IO.Autogrow.Input(
                    "keyframes",
                    template=IO.Autogrow.TemplatePrefix(
                        IO.Image.Input("image", tooltip="Keyframe image."),
                        prefix="image_",
                        min=1,
                        max=_FLUX3_MAX_IMAGES,
                    ),
                    tooltip="1 to 10 images, in playback order. Minimum 256x256 pixels each.",
                ),
                IO.DynamicCombo.Input(
                    "placement",
                    options=[
                        IO.DynamicCombo.Option("spread across the clip", []),
                        IO.DynamicCombo.Option(
                            "at times",
                            [
                                IO.String.Input(
                                    "times",
                                    default="0",
                                    tooltip="One time in seconds per image, comma-separated and "
                                    "increasing, e.g. '0, 2.5, 5'.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="'spread across the clip' lets FLUX 3 place the images (one opens the clip, "
                    "two become its start and end); 'at times' pins every image to a second you choose.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        keyframes: IO.Autogrow.Type,
        placement: dict,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        generate_audio: bool,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        fields = cls.common_fields(prompt, aspect_ratio, duration, resolution, generate_audio, safety_tolerance)
        images = _flux3_collect_images(keyframes, "keyframes")
        if not images:
            raise ValueError("Connect at least one keyframe image.")
        times = None
        if placement["placement"] == "at times":
            times = _flux3_parse_times(placement["times"], len(images), fields["duration"])
        elif len(images) >= 3 and fields["duration"] == "auto":
            # spread images land evenly between the first and last, which needs a known length
            raise ValueError(
                f"Spreading {len(images)} images across the clip needs an explicit duration: "
                "set duration, or place the images yourself with 'at times'."
            )
        urls = await upload_images_to_comfyapi(
            cls, images, max_images=_FLUX3_MAX_IMAGES, wait_label="Uploading keyframes"
        )
        request = Flux3ImageToVideoRequest(
            keyframes=list(zip(times, urls)) if times is not None else urls,
            **fields,
        )
        return await _bfl_video_execute(cls, "bfl/flux-3-video", request)


class Flux3VideoContinuationNode(Flux3VideoNodeBase):
    RATES = {"720p": 0.5863, "1080p": 0.7579, "1440p": 0.9295, "2160p": 1.3585}
    DURATIONS = ["auto"] + [str(i) for i in range(_FLUX3_MIN_DURATION, _FLUX3_MAX_CONTINUATION_DURATION + 1)]

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux3VideoContinuationNode",
            display_name="Flux 3 Video Continuation",
            category="partner/video/BFL",
            description="Continues a video with FLUX 3: the new clip carries on from the final frames "
            "of the one you provide.",
            inputs=[
                IO.Video.Input(
                    "video",
                    tooltip="The clip to continue. Clips over 3840x2160 pixels in area are downscaled to fit.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What the continuation should show; the prompt is interpreted and expanded "
                    "before generation.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        video: Input.Video,
        prompt: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        generate_audio: bool,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        fields = cls.common_fields(prompt, aspect_ratio, duration, resolution, generate_audio, safety_tolerance)
        video = downscale_video_to_max_pixels(video, _FLUX3_MAX_START_VIDEO_PIXELS)
        url = await upload_video_to_comfyapi(cls, video, wait_label="Uploading source video")
        request = Flux3VideoContinuationRequest(start_video=url, **fields)
        return await _bfl_video_execute(cls, "bfl/flux-3-video", request)


_FLUX31_VIDEO_MODEL = "bfl/flux-3.1-video"
_FLUX31_VIDEO_ASPECT_RATIOS = _FLUX3_ASPECT_RATIOS + ["9:21"]
_FLUX31_VIDEO_DURATIONS = [str(i) for i in range(5, 21)]
_FLUX31_VIDEO_MAX_PROMPT_LENGTH = 32768
_FLUX31_VIDEO_MAX_REFERENCES = 8
_FLUX31_VIDEO_MAX_AUDIO_DURATION = 60
_FLUX31_VIDEO_PROMO_25_FROM = "2026-12-23T00:00:00.000Z"
_FLUX31_VIDEO_LIST_FROM = "2027-01-06T00:00:00.000Z"
_FLUX31_VIDEO_RATES = {
    "promo50": {
        "fast": {"720p": 0.0715, "1080p": 0.143, "1440p": 0.1859, "2160p": 0.27885},
        "quality": {"720p": 0.0858, "1080p": 0.1573, "1440p": 0.2002, "2160p": 0.29315},
    },
    "promo25": {
        "fast": {"720p": 0.10725, "1080p": 0.2145, "1440p": 0.27885, "2160p": 0.418275},
        "quality": {"720p": 0.1287, "1080p": 0.23595, "1440p": 0.3003, "2160p": 0.439725},
    },
    "list": {
        "fast": {"720p": 0.143, "1080p": 0.286, "1440p": 0.3718, "2160p": 0.5577},
        "quality": {"720p": 0.1716, "1080p": 0.3146, "1440p": 0.4004, "2160p": 0.5863},
    },
}
_FLUX31_VIDEO_REFERENCE_RATES = {
    "promo50": {
        "fast": {"720p": 0.07865, "1080p": 0.15015, "1440p": 0.2002, "2160p": 0.3003},
        "quality": {"720p": 0.09295, "1080p": 0.16445, "1440p": 0.2145, "2160p": 0.3146},
    },
    "promo25": {
        "fast": {"720p": 0.117975, "1080p": 0.225225, "1440p": 0.3003, "2160p": 0.45045},
        "quality": {"720p": 0.139425, "1080p": 0.246675, "1440p": 0.32175, "2160p": 0.4719},
    },
    "list": {
        "fast": {"720p": 0.1573, "1080p": 0.3003, "1440p": 0.4004, "2160p": 0.6006},
        "quality": {"720p": 0.1859, "1080p": 0.3289, "1440p": 0.429, "2160p": 0.6292},
    },
}
_FLUX31_VIDEO_REF_RE = re.compile(r"@(?P<kind>image|video|audio)(?P<idx>\d*)(?!\w)", re.IGNORECASE | re.ASCII)


def _flux31_video_slots(group: dict | None) -> list:
    numbered = [(int(name.rsplit("_", 1)[1]), value) for name, value in (group or {}).items() if value is not None]
    return [value for _, value in sorted(numbered)]


def _flux31_video_resolve_refs(prompt: str, counts: dict[str, int]) -> str:
    parts: list[str] = []
    pos = 0
    prev_end = -1
    for match in _FLUX31_VIDEO_REF_RE.finditer(prompt):
        start = match.start()
        previous = prompt[start - 1] if start else ""
        if start and start != prev_end and previous.isascii() and (previous.isalnum() or previous == "_"):
            continue
        kind = match.group("kind").lower()
        index = int(match.group("idx") or 1)
        if not 1 <= index <= counts[kind]:
            raise ValueError(
                f"The prompt references @{kind.capitalize()}{index}, but {kind}_{index} is not connected."
            )
        parts.append(prompt[pos:start])
        parts.append(f"{kind} {index}")
        pos = match.end()
        prev_end = match.end()
    parts.append(prompt[pos:])
    return "".join(parts)


class Flux31VideoNodeBase(IO.ComfyNode):
    RATES: dict[str, dict[str, float]]

    @classmethod
    def common_inputs(cls) -> list:
        return [
            IO.Combo.Input(
                "mode",
                options=["fast", "quality"],
                default="quality",
                tooltip="'quality' gives the best result, especially with references; 'fast' returns "
                "sooner and costs less per second.",
            ),
            IO.Combo.Input(
                "aspect_ratio",
                options=_FLUX31_VIDEO_ASPECT_RATIOS,
                default="auto",
                tooltip="Output aspect ratio. 'auto' is chosen from the prompt and any inputs.",
            ),
            IO.Combo.Input(
                "duration",
                options=_FLUX31_VIDEO_DURATIONS,
                default="5",
                tooltip="Clip length in seconds.",
            ),
            IO.Combo.Input(
                "resolution",
                options=list(_FLUX3_RESOLUTIONS),
                default="720p",
                tooltip="Output resolution. Sizes are multiples of 32, so 720p at 16:9 is 1280x704.",
            ),
            IO.Int.Input(
                "safety_tolerance",
                default=4,
                min=0,
                max=4,
                advanced=True,
                tooltip="Moderation tolerance, 0 is the strictest.",
            ),
            IO.Int.Input(
                "seed",
                default=42,
                min=0,
                max=0xFFFFFFFF,
                control_after_generate=True,
                tooltip="Seed to determine if node should re-run; FLUX picks its own seed, so "
                "actual results are nondeterministic regardless of this value.",
            ),
        ]

    @classmethod
    def common_fields(
        cls,
        prompt: str,
        mode: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        safety_tolerance: int,
    ) -> dict:
        validate_string(prompt, field_name="prompt", min_length=1, max_length=_FLUX31_VIDEO_MAX_PROMPT_LENGTH)
        return {
            "prompt": prompt,
            "mode": mode,
            "aspect_ratio": aspect_ratio,
            "duration": int(duration),
            "resolution": _FLUX3_RESOLUTIONS[resolution],
            "safety_tolerance": safety_tolerance,
        }

    @classmethod
    def price_badge(cls) -> IO.PriceBadge:
        return IO.PriceBadge(
            depends_on=IO.PriceBadgeDepends(widgets=["mode", "resolution", "duration"]),
            expr=f"""
                (
                  $phase := $now() < "{_FLUX31_VIDEO_PROMO_25_FROM}" ? "promo50"
                    : $now() < "{_FLUX31_VIDEO_LIST_FROM}" ? "promo25" : "list";
                  $tier := $lookup({json.dumps(cls.RATES)}, $phase);
                  $rate := $lookup($lookup($tier, widgets.mode), widgets.resolution);
                  {{"type":"usd","usd": $rate * $number(widgets.duration)}}
                )
                """,
        )


class Flux31TextToVideoNode(Flux31VideoNodeBase):
    RATES = _FLUX31_VIDEO_RATES

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux31TextToVideoNode",
            display_name="Flux 3.1 Text to Video",
            category="partner/video/BFL",
            description="Generates a video with synchronized audio from a text prompt via FLUX 3.1.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What you want, in plain language; the prompt is interpreted and expanded "
                    "before generation. Describe ambient sound, music and speech separately for layered audio.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        mode: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        request = Flux31VideoRequest(
            **cls.common_fields(prompt, mode, aspect_ratio, duration, resolution, safety_tolerance)
        )
        return await _bfl_video_execute(cls, _FLUX31_VIDEO_MODEL, request)


class Flux31ImageToVideoNode(Flux31VideoNodeBase):
    RATES = _FLUX31_VIDEO_RATES

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux31ImageToVideoNode",
            display_name="Flux 3.1 Image to Video",
            category="partner/video/BFL",
            description="Animates an image with FLUX 3.1: it becomes the opening frame of a clip with "
            "synchronized audio.",
            inputs=[
                IO.Image.Input("start_frame", tooltip="The opening frame of the clip."),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="How the scene should move and sound; the prompt is interpreted and "
                    "expanded before generation.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        start_frame: torch.Tensor,
        prompt: str,
        mode: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        fields = cls.common_fields(prompt, mode, aspect_ratio, duration, resolution, safety_tolerance)
        url = await upload_image_to_comfyapi(cls, start_frame, wait_label="Uploading start frame")
        request = Flux31ImageToVideoRequest(start_frame=url, **fields)
        return await _bfl_video_execute(cls, _FLUX31_VIDEO_MODEL, request)


class Flux31ReferenceToVideoNode(Flux31VideoNodeBase):
    RATES = _FLUX31_VIDEO_REFERENCE_RATES

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux31ReferenceToVideoNode",
            display_name="Flux 3.1 Reference to Video",
            category="partner/video/BFL",
            description="Generates a video with synchronized audio from 1 to 8 references via FLUX 3.1: "
            "images carry subjects and settings, a clip lends its motion or is edited in place, and "
            "audio becomes the score or the voice. Refer to them in the prompt as @Image1, @Video1 "
            "and @Audio1.",
            inputs=[
                IO.Autogrow.Input(
                    "images",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, _FLUX31_VIDEO_MAX_REFERENCES + 1)],
                        min=0,
                    ),
                    tooltip="Reference images, addressed in the prompt as @Image1, @Image2 and so on.",
                ),
                IO.Autogrow.Input(
                    "videos",
                    template=IO.Autogrow.TemplateNames(
                        IO.Video.Input("video"),
                        names=[f"video_{i}" for i in range(1, _FLUX31_VIDEO_MAX_REFERENCES + 1)],
                        min=0,
                    ),
                    tooltip="Reference clips, addressed as @Video1, @Video2 and so on. Only the first "
                    "20 seconds of each are used.",
                ),
                IO.Autogrow.Input(
                    "audios",
                    template=IO.Autogrow.TemplateNames(
                        IO.Audio.Input("audio"),
                        names=[f"audio_{i}" for i in range(1, _FLUX31_VIDEO_MAX_REFERENCES + 1)],
                        min=0,
                    ),
                    tooltip="Reference audio of up to 60 seconds each, addressed as @Audio1, @Audio2 "
                    "and so on.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What the clip should show and sound like, and what each reference is for; "
                    "address them as @Image1, @Video1 and @Audio1. To edit a clip, connect it as a "
                    "video and say what changes and what stays.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        images: IO.Autogrow.Type,
        videos: IO.Autogrow.Type,
        audios: IO.Autogrow.Type,
        prompt: str,
        mode: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        fields = cls.common_fields(prompt, mode, aspect_ratio, duration, resolution, safety_tolerance)
        image_tensors: list[torch.Tensor] = []
        for tensor in _flux31_video_slots(images):
            if tensor.ndim == 4:
                image_tensors.extend(tensor[i] for i in range(tensor.shape[0]))
            else:
                image_tensors.append(tensor)
        video_inputs = _flux31_video_slots(videos)
        audio_inputs = _flux31_video_slots(audios)
        total = len(image_tensors) + len(video_inputs) + len(audio_inputs)
        if not 1 <= total <= _FLUX31_VIDEO_MAX_REFERENCES:
            raise ValueError(
                f"Connect 1 to {_FLUX31_VIDEO_MAX_REFERENCES} references in total across images, videos "
                f"and audio; got {total}."
            )
        for audio in audio_inputs:
            validate_audio_duration(audio, max_duration=_FLUX31_VIDEO_MAX_AUDIO_DURATION)
        fields["prompt"] = _flux31_video_resolve_refs(
            fields["prompt"],
            {"image": len(image_tensors), "video": len(video_inputs), "audio": len(audio_inputs)},
        )
        references: list[Flux31VideoReference] = []
        if image_tensors:
            urls = await upload_images_to_comfyapi(
                cls, image_tensors, max_images=_FLUX31_VIDEO_MAX_REFERENCES, wait_label="Uploading images"
            )
            references.extend(Flux31VideoReference(type="image", url=url) for url in urls)
        for index, video in enumerate(video_inputs, start=1):
            url = await upload_video_to_comfyapi(cls, video, wait_label=f"Uploading video {index}")
            references.append(Flux31VideoReference(type="video", url=url))
        for index, audio in enumerate(audio_inputs, start=1):
            url = await upload_audio_to_comfyapi(
                cls, audio, container_format="mp3", codec_name="libmp3lame", mime_type="audio/mpeg"
            )
            references.append(Flux31VideoReference(type="audio", url=url))
        request = Flux31ReferenceToVideoRequest(references=references, **fields)
        return await _bfl_video_execute(cls, _FLUX31_VIDEO_MODEL, request)


_FLUX_VIDEO_UPSCALE_MODES = {"creative": 1, "precise": 0}
_FLUX_VIDEO_UPSCALE_MAX_FACTORS = {"creative": 5.0, "precise": 3.0}
_FLUX_VIDEO_UPSCALE_MAX_DURATION = 61.0
_FLUX_VIDEO_UPSCALE_MAX_INPUT_PIXELS = 2560 * 1440
_FLUX_VIDEO_UPSCALE_MAX_ASPECT_RATIO = 4.0
_FLUX_VIDEO_UPSCALE_MIN_OUTPUT_SIDE = 130
_FLUX_VIDEO_UPSCALE_TARGETS = {"2K": (2560, 1440), "4K": (3840, 2160), "1080p": (1920, 1080)}


async def _flux_video_upscale(
    cls: type[IO.ComfyNode],
    video: Input.Video,
    target_resolution: dict,
    mode: str,
    prompt: str,
    auto_downscale: bool,
    safety_tolerance: int,
) -> IO.NodeOutput:
    validate_video_duration(video, max_duration=_FLUX_VIDEO_UPSCALE_MAX_DURATION)
    width, height = video.get_dimensions()
    if max(width, height) > _FLUX_VIDEO_UPSCALE_MAX_ASPECT_RATIO * min(width, height):
        raise ValueError(f"Video aspect ratio must be between 1:4 and 4:1, got {width}x{height}.")
    max_pixels = _FLUX_VIDEO_UPSCALE_MAX_INPUT_PIXELS
    box = _FLUX_VIDEO_UPSCALE_TARGETS.get(target_resolution["target_resolution"])
    if box is not None:
        fit = min(box[0] / max(width, height), box[1] / min(width, height))
        if fit < 1:
            max_pixels = min(max_pixels, int(width * height * fit**2))
    if width * height > max_pixels:
        if not auto_downscale:
            raise ValueError(
                f"A {width}x{height} video is too large: this upscale takes at most {max_pixels / 1e6:.2f} "
                "megapixels per frame. Enable auto_downscale or use a smaller video."
            )
        video = downscale_video_to_max_pixels(video, max_pixels)
    else:
        video = bake_video_rotation(video)
    width, height = (side // 2 * 2 for side in video.get_dimensions())
    if box is None:
        upscale_factor = round(target_resolution["upscale_factor"], 1)
    else:
        upscale_factor = max(min(box[0] / max(width, height), box[1] / min(width, height)), 1.0)
    upscale_factor = min(upscale_factor, _FLUX_VIDEO_UPSCALE_MAX_FACTORS[mode])
    if min(width, height) * upscale_factor < _FLUX_VIDEO_UPSCALE_MIN_OUTPUT_SIDE:
        raise ValueError(
            f"Each side of the output must be at least {_FLUX_VIDEO_UPSCALE_MIN_OUTPUT_SIDE} pixels; "
            f"a {width}x{height} video upscaled {upscale_factor:g}x is too small."
        )
    url = await upload_video_to_comfyapi(cls, video, wait_label="Uploading source video")
    request = BFLFluxVideoUpscaleRequest(
        input_video=url,
        upscale_factor=upscale_factor,
        creativity=_FLUX_VIDEO_UPSCALE_MODES[mode],
        prompt=prompt.strip() or None,
        safety_tolerance=safety_tolerance,
    )
    return await _bfl_video_execute(cls, "bfl/video-upscale-v2", request)


class FluxVideoUpscaleNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxVideoUpscaleNode",
            display_name="Flux Video Upscale (Legacy)",
            category="partner/video/BFL",
            description="Upscales a video 1.5 to 3 times with FLUX super-resolution, either preserving "
            "the source precisely or creatively enhancing its detail.",
            inputs=[
                IO.Video.Input(
                    "video",
                    tooltip="Source clip of up to 60 seconds with an aspect ratio between 1:4 and 4:1; clips of "
                    "up to 61 seconds are cut to 60. The output keeps the source frame rate up to 30 fps (60 fps "
                    "becomes 30 fps) and is capped at about 14.4 megapixels per frame.",
                ),
                IO.Float.Input(
                    "upscale_factor",
                    default=2.0,
                    min=1.5,
                    max=3.0,
                    step=0.1,
                    tooltip="Output size relative to the source. Very large sources are upscaled by "
                    "less than the requested factor because of the per-frame cap.",
                ),
                IO.Combo.Input(
                    "mode",
                    options=list(_FLUX_VIDEO_UPSCALE_MODES),
                    default="creative",
                    tooltip="'creative' restores and invents fine detail, best for generated footage, "
                    "textures and scenery. 'precise' sharpens the source without changing it, "
                    "for faces, products and real footage.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Optional description of the clip in full sentences that steers the enhanced detail; "
                    "creative mode ignores phrases of three words or fewer. Leave empty for a neutral upscale.",
                ),
                IO.Boolean.Input(
                    "auto_downscale",
                    default=True,
                    tooltip="Automatically downscale sources larger than 2560x1440 pixels in area to fit "
                    "the input limit. Aspect ratio is preserved; smaller videos are untouched.",
                ),
                IO.Int.Input(
                    "safety_tolerance",
                    default=2,
                    min=0,
                    max=4,
                    advanced=True,
                    tooltip="Moderation tolerance, 0 is the strictest.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Seed to determine if node should re-run; FLUX picks its own seed, so "
                    "actual results are nondeterministic regardless of this value.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["mode"]),
                expr="""
                    (
                      $precise := widgets.mode = "precise";
                      {"type":"range_usd",
                       "min_usd": $precise ? 0.09897583 : 0.14139404,
                       "max_usd": $precise ? 0.6863424 : 0.98048914,
                       "format": {"approximate": true, "suffix": "/s", "note": "(1080p-5K output)"}}
                    )
                """,
            ),
            is_deprecated=True,
        )

    @classmethod
    async def execute(
        cls,
        video: Input.Video,
        upscale_factor: float,
        mode: str,
        prompt: str,
        auto_downscale: bool,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        return await _flux_video_upscale(
            cls,
            video,
            {"target_resolution": "by factor", "upscale_factor": upscale_factor},
            mode,
            prompt,
            auto_downscale,
            safety_tolerance,
        )


class FluxVideoUpscaleNodeV2(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxVideoUpscaleNodeV2",
            display_name="Flux Video Upscale V2",
            category="partner/video/BFL",
            description="Upscales a video to 1080p, 2K or 4K, or 1 to 5 times, with FLUX Video Upscaler V2, "
            "either preserving the source precisely or creatively enhancing its detail.",
            inputs=[
                IO.Video.Input(
                    "video",
                    tooltip="Source clip of up to 60 seconds with an aspect ratio between 1:4 and 4:1; clips of "
                    "up to 61 seconds are cut to 60. The output keeps the source frame rate up to 30 fps (60 fps "
                    "becomes 30 fps) and is capped at about 14.4 megapixels per frame.",
                ),
                IO.DynamicCombo.Input(
                    "target_resolution",
                    options=[
                        *[IO.DynamicCombo.Option(target, []) for target in _FLUX_VIDEO_UPSCALE_TARGETS],
                        IO.DynamicCombo.Option(
                            "by factor",
                            [
                                IO.Float.Input(
                                    "upscale_factor",
                                    default=2.0,
                                    min=1.0,
                                    max=5.0,
                                    step=0.1,
                                    tooltip="Output size relative to the source: up to 5x in creative and 3x in "
                                    "precise mode; 1x refines the clip without enlarging it. The per-frame cap of "
                                    "about 14.4 megapixels limits the factor: a 720p source reaches about 3.9x.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="2K, 4K and 1080p fit the output inside 2560x1440, 3840x2160 or 1920x1080 "
                    "(turned for portrait clips). A source too small to fill it at the maximum factor (5x in "
                    "creative, 3x in precise mode) comes out smaller.",
                ),
                IO.Combo.Input(
                    "mode",
                    options=list(_FLUX_VIDEO_UPSCALE_MODES),
                    default="creative",
                    tooltip="'creative' restores and invents fine detail, best for generated footage, "
                    "textures and scenery. 'precise' sharpens the source without changing it, "
                    "for faces, products and real footage.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Optional description of the clip in full sentences that steers the enhanced detail; "
                    "creative mode ignores phrases of three words or fewer. Leave empty for a neutral upscale.",
                ),
                IO.Boolean.Input(
                    "auto_downscale",
                    default=True,
                    tooltip="Downscale sources that are too large instead of rejecting them: above 2560x1440 "
                    "pixels in area, or above the target resolution. Aspect ratio is preserved.",
                ),
                IO.Int.Input(
                    "safety_tolerance",
                    default=2,
                    min=0,
                    max=4,
                    advanced=True,
                    tooltip="Moderation tolerance, 0 is the strictest.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Seed to determine if node should re-run; FLUX picks its own seed, so "
                    "actual results are nondeterministic regardless of this value.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["target_resolution", "mode"]),
                expr="""
                    (
                      $rates := widgets.mode = "precise"
                        ? {"1080p": 0.09897583, "2k": 0.17595703, "4k": 0.39590332}
                        : {"1080p": 0.14139404, "2k": 0.25136719, "4k": 0.56557617};
                      $rate := $lookup($rates, $string(widgets.target_resolution));
                      $rate
                        ? {"type":"usd","usd": $rate, "format": {"approximate": true, "suffix": "/s"}}
                        : {"type":"range_usd",
                           "min_usd": $lookup($rates, "1080p"),
                           "max_usd": widgets.mode = "precise" ? 0.6863424 : 0.98048914,
                           "format": {"approximate": true, "suffix": "/s", "note": "(1080p-5K output)"}}
                    )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        video: Input.Video,
        target_resolution: dict,
        mode: str,
        prompt: str,
        auto_downscale: bool,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        return await _flux_video_upscale(
            cls, video, target_resolution, mode, prompt, auto_downscale, safety_tolerance
        )


_FLUX_VIDEO_EDIT_FPS = 24
_FLUX_VIDEO_EDIT_MIN_FRAMES = 17
_FLUX_VIDEO_EDIT_MAX_FRAMES = 361
_FLUX_VIDEO_EDIT_MIN_DURATION = (_FLUX_VIDEO_EDIT_MIN_FRAMES - 0.5) / _FLUX_VIDEO_EDIT_FPS
_FLUX_VIDEO_EDIT_MAX_DURATION = _FLUX_VIDEO_EDIT_MAX_FRAMES / _FLUX_VIDEO_EDIT_FPS
_FLUX_VIDEO_EDIT_MIN_SIDE = 160
_FLUX_VIDEO_EDIT_MAX_PROMPT_LENGTH = 4096
_FLUX_VIDEO_EDIT_MAX_PIXELS = 1280 * 704


class FluxVideoEditNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="FluxVideoEditNode",
            display_name="Flux Video Edit",
            category="partner/video/BFL",
            description="Edits a clip from a written instruction: remove, add or replace objects, change "
            "the setting, restyle the footage, change on-screen text, or replace the spoken dialogue. "
            "Length, framing, camera motion and audio come from the source clip.",
            inputs=[
                IO.Video.Input(
                    "video",
                    tooltip="Source clip of 0.7 to 15 seconds, at least 160x160 pixels. The output is "
                    "rendered at 24 fps and capped at about 0.9 megapixels per frame, so a larger source "
                    "comes back smaller.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What to change, in plain language, up to 4096 characters. Anything you do "
                    "not mention is meant to stay as it was. Replacement dialogue has to fit the time the "
                    "original speech takes, and a silent clip stays silent.",
                ),
                IO.Boolean.Input(
                    "auto_downscale",
                    default=True,
                    tooltip="Automatically downscale sources larger than 1280x704 pixels in area before "
                    "upload. Aspect ratio is preserved; smaller videos are untouched.",
                ),
                IO.Int.Input(
                    "safety_tolerance",
                    default=4,
                    min=0,
                    max=4,
                    advanced=True,
                    tooltip="Moderation tolerance, 0 is the strictest.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Seed to determine if node should re-run; FLUX picks its own seed, so "
                    "actual results are nondeterministic regardless of this value.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                expr="""{"type":"usd","usd":0.0429,"format":{"suffix":"/second"}}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        video: Input.Video,
        prompt: str,
        auto_downscale: bool,
        safety_tolerance: int,
        seed: int,
    ) -> IO.NodeOutput:
        validate_string(
            prompt, field_name="prompt", min_length=1, max_length=_FLUX_VIDEO_EDIT_MAX_PROMPT_LENGTH
        )
        validate_video_duration(
            video,
            min_duration=_FLUX_VIDEO_EDIT_MIN_DURATION,
            max_duration=_FLUX_VIDEO_EDIT_MAX_DURATION,
        )
        validate_video_dimensions(
            video, min_width=_FLUX_VIDEO_EDIT_MIN_SIDE, min_height=_FLUX_VIDEO_EDIT_MIN_SIDE
        )
        if auto_downscale:
            width, height = video.get_dimensions()
            scale = math.sqrt(_FLUX_VIDEO_EDIT_MAX_PIXELS / (width * height))
            if min(width, height) * scale >= _FLUX_VIDEO_EDIT_MIN_SIDE:
                video = downscale_video_to_max_pixels(video, _FLUX_VIDEO_EDIT_MAX_PIXELS)
        url = await upload_video_to_comfyapi(cls, video, wait_label="Uploading source video")
        request = BFLFluxVideoEditRequest(
            video=url,
            prompt=prompt.strip(),
            safety_tolerance=safety_tolerance,
        )
        return await _bfl_video_execute(cls, "bfl/video-edit-v1", request)


_FLUX3_IMAGE_ASPECT_RATIOS = [
    "auto", "21:9", "2:1", "16:9", "3:2", "7:5", "4:3", "5:4", "1:1", "4:5", "3:4", "5:7", "2:3", "9:16", "1:2", "9:21"
]
_FLUX3_IMAGE_RESOLUTIONS = {"0.75K": "768sq", "1K": "1k", "1.5K": "1.5k", "2K": "2k", "4K": "4k"}
_FLUX3_IMAGE_MAX_PROMPT_LENGTH = 15000


def _flux3_box_rows(elements: list) -> list[dict]:
    rows = []
    for index, element in enumerate(elements, start=1):
        parts = []
        if element.get("type") == "text":
            parts.append(f'the text "{element.get("text", "")}"')
        if element.get("desc"):
            parts.append(element["desc"])
        if element.get("color_palette"):
            parts.append("colors " + ", ".join(element["color_palette"]))
        row = {"id": f"box_{index}", "bbox": element["bbox"]}
        if parts:
            row["desc"] = ", ".join(parts)
        rows.append(row)
    return rows


class Flux3ImageNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux3ImageNode",
            display_name="FLUX 3 Image",
            category="partner/image/BFL",
            description="Generates an image with FLUX 3 Image from a prompt, or edits and combines up to 10 "
            "reference images. Refer to the references in the prompt as image 1, image 2, and so on.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What to generate, or the edit to make. The prompt is interpreted and "
                    "expanded before generation.",
                ),
                IO.Autogrow.Input(
                    "images",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, _FLUX3_MAX_IMAGES + 1)],
                        min=0,
                    ),
                    tooltip="Optional reference images, up to 10 in total, at least 256x256 pixels each.",
                ),
                IO.Array.Input(
                    "bounding_boxes",
                    optional=True,
                    tooltip="Optional boxes from Create Bounding Boxes that place objects or text in the "
                    "output. Positions are relative to the canvas, so give it the output's aspect ratio.",
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=_FLUX3_IMAGE_ASPECT_RATIOS,
                    default="auto",
                    tooltip="'auto' follows the first reference image, or picks a ratio from the prompt.",
                ),
                IO.Combo.Input(
                    "resolution",
                    options=list(_FLUX3_IMAGE_RESOLUTIONS),
                    default="2K",
                    tooltip="Output size at the chosen aspect ratio: 0.75K is about 0.6 megapixels, "
                    "1K 1 MP, 1.5K 2.4 MP, 2K 4.2 MP, 4K 16.8 MP.",
                ),
                IO.Boolean.Input(
                    "grounding",
                    default=True,
                    tooltip="Let the model research the prompt with web and image search before generating.",
                ),
                IO.Int.Input(
                    "safety_tolerance",
                    default=4,
                    min=0,
                    max=4,
                    advanced=True,
                    tooltip="Moderation tolerance, 0 is the strictest.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Seed to determine if node should re-run; FLUX 3 picks its own seed, so "
                    "actual results are nondeterministic regardless of this value.",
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
                depends_on=IO.PriceBadgeDepends(widgets=["resolution"]),
                expr="""
                (
                  $prices := {"0.75k": 0.05863, "1k": 0.06864, "1.5k": 0.1001, "2k": 0.143, "4k": 0.86801};
                  {"type": "usd", "usd": $lookup($prices, widgets.resolution)}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        images: IO.Autogrow.Type,
        aspect_ratio: str,
        resolution: str,
        grounding: bool,
        safety_tolerance: int,
        seed: int,
        bounding_boxes: list | None = None,
    ) -> IO.NodeOutput:
        validate_string(prompt, field_name="prompt", min_length=1, max_length=_FLUX3_IMAGE_MAX_PROMPT_LENGTH)
        if bounding_boxes:
            prompt = f"{prompt} {json.dumps(_flux3_box_rows(bounding_boxes), ensure_ascii=False)}"
            if len(prompt) > _FLUX3_IMAGE_MAX_PROMPT_LENGTH:
                raise ValueError(
                    f"The prompt together with the bounding boxes is {len(prompt)} characters long, "
                    f"the limit is {_FLUX3_IMAGE_MAX_PROMPT_LENGTH}. Shorten the prompt or the box descriptions."
                )
        reference_images = _flux3_collect_images(images, "reference images")
        image_urls = None
        if reference_images:
            image_urls = await upload_images_to_comfyapi(
                cls, reference_images, max_images=_FLUX3_MAX_IMAGES, wait_label="Uploading references"
            )
        response = await router_op(
            cls,
            "bfl/flux-3-image",
            response_model=BFLFluxStatusResponse,
            data=Flux3ImageRequest(
                prompt=prompt,
                images=image_urls,
                aspect_ratio=aspect_ratio,
                resolution=_FLUX3_IMAGE_RESOLUTIONS[resolution],
                grounding=grounding,
                safety_tolerance=safety_tolerance,
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


_FLUX31_MATCH_IMAGE = "match image 1"
_FLUX31_IMAGE_RESOLUTIONS = {
    "1K": "1MP",
    "1.5K": "2MP",
    "2K": "4MP",
    "2.5K": "8MP",
    "3.5K": "12MP",
    "4K": "16MP",
}
_FLUX31_MAX_IMAGES = 10
_FLUX31_MAX_BOXES = 32
_FLUX31_MAX_PROMPT_LENGTH = 32768
_FLUX31_FIRST_IMAGE_PIXELS = 4096 * 4096
_FLUX31_MAX_IMAGE_BYTES = 20_000_000
_FLUX31_CLICK_BOX_SIZE = 0.1


def _flux31_box_span(start: float, end: float) -> list[float]:
    if end > start:
        return [start, end]
    start = min(max(start - _FLUX31_CLICK_BOX_SIZE / 2, 0.0), 1.0 - _FLUX31_CLICK_BOX_SIZE)
    return [start, start + _FLUX31_CLICK_BOX_SIZE]


def _flux31_box_rows(elements: list) -> list[dict]:
    rows = _flux3_box_rows(elements)
    for row in rows:
        ymin, xmin, ymax, xmax = (float(v) / 1000.0 for v in row["bbox"])
        top, bottom = _flux31_box_span(ymin, ymax)
        left, right = _flux31_box_span(xmin, xmax)
        row["bbox"] = [top, left, bottom, right]
    return rows


def _flux31_validate_inputs(
    images: list[torch.Tensor], mask: torch.Tensor | None, aspect_ratio: str, resolution: str, box_count: int
) -> None:
    if len(images) > _FLUX31_MAX_IMAGES:
        raise ValueError(f"FLUX 3.1 Image supports at most {_FLUX31_MAX_IMAGES} images, got {len(images)}.")
    if box_count > _FLUX31_MAX_BOXES:
        raise ValueError(f"FLUX 3.1 Image supports at most {_FLUX31_MAX_BOXES} bounding boxes, got {box_count}.")
    match_image = _FLUX31_MATCH_IMAGE in (aspect_ratio, resolution)
    if not images:
        if match_image or mask is not None:
            raise ValueError("Connect image_1: 'match image 1' and the mask apply to it.")
        return
    height, width = images[0].shape[0], images[0].shape[1]
    if match_image and max(width, height) > 8 * min(width, height):
        raise ValueError(f"'match image 1' supports image_1 up to 8:1, got {width}x{height}.")
    if resolution == _FLUX31_MATCH_IMAGE and width * height < 250000:
        raise ValueError(f"resolution 'match image 1' needs image_1 of at least 0.25 megapixels, got {width}x{height}.")
    if mask is None:
        return
    if len(images) > _FLUX31_MAX_IMAGES - 1:
        raise ValueError(f"With a mask, connect at most {_FLUX31_MAX_IMAGES - 1} images.")
    if aspect_ratio not in ("auto", _FLUX31_MATCH_IMAGE):
        raise ValueError(f"With a mask, set aspect_ratio to auto or {_FLUX31_MATCH_IMAGE}.")
    mask_height, mask_width = mask.shape[-2], mask.shape[-1]
    if abs(mask_width * height - width * mask_height) > 0.03 * width * mask_height:
        raise ValueError(
            f"The mask must have the aspect ratio of image_1 ({width}x{height}), got {mask_width}x{mask_height}."
        )
    target = _FLUX31_IMAGE_RESOLUTIONS.get(resolution)
    if target and int(target[:-2]) * 1_000_000 > 9 * min(width * height, _FLUX31_FIRST_IMAGE_PIXELS):
        raise ValueError(
            f"With a mask, the result can be at most 3x the size of image_1 ({width}x{height}). "
            f"Pick a lower resolution or '{_FLUX31_MATCH_IMAGE}'."
        )


def _flux31_match_size(image: torch.Tensor, aspect_ratio: str) -> tuple[int, int]:
    height, width = image.shape[0], image.shape[1]
    pixels = min(width * height, _FLUX31_FIRST_IMAGE_PIXELS)
    if aspect_ratio in ("auto", _FLUX31_MATCH_IMAGE):
        if pixels == width * height:
            return width, height
        ratio = width / height
    else:
        ratio_width, ratio_height = aspect_ratio.split(":")
        ratio = int(ratio_width) / int(ratio_height)
    if ratio >= 1:
        height = math.ceil(math.sqrt(pixels / ratio))
        return math.ceil(height * ratio), height
    width = math.ceil(math.sqrt(pixels * ratio))
    return width, math.ceil(width / ratio)


async def _flux31_upload_full_size(cls: type[IO.ComfyNode], image: torch.Tensor, wait_label: str) -> str:
    pixels = min(image.shape[0] * image.shape[1], _FLUX31_FIRST_IMAGE_PIXELS)
    data = tensor_to_bytesio(image, total_pixels=pixels)
    while data.getbuffer().nbytes > _FLUX31_MAX_IMAGE_BYTES:
        pixels = int(pixels * 0.9 * _FLUX31_MAX_IMAGE_BYTES / data.getbuffer().nbytes)
        data = tensor_to_bytesio(image, total_pixels=pixels)
    return await upload_file_to_comfyapi(cls, data, data.name, "image/png", wait_label)


class Flux31ImageNode(IO.ComfyNode):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux31ImageNode",
            display_name="FLUX 3.1 Image",
            category="partner/image/BFL",
            description="Generates an image with FLUX 3.1 Image from a prompt, or edits and combines up to 10 "
            "reference images. Refer to the references in the prompt as image 1, image 2, and so on.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What to generate, or the edit to make. Refer to references as image 1, image 2, "
                    "and to boxes as <box_1>, <box_2>.",
                ),
                IO.Autogrow.Input(
                    "images",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, _FLUX31_MAX_IMAGES + 1)],
                        min=0,
                    ),
                    tooltip="Optional reference images, up to 10 (9 with a mask). "
                    "The mask and 'match image 1' apply to image 1.",
                ),
                IO.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="White areas of image 1 may change, black areas stay as they are. "
                    "Must have image 1's aspect ratio.",
                ),
                IO.Array.Input(
                    "bounding_boxes",
                    optional=True,
                    tooltip="Optional boxes from Create Bounding Boxes that place objects or text. Positions are "
                    "relative to the output frame. A click places an object at that point, about 10% of the frame.",
                ),
                IO.Combo.Input(
                    "mode",
                    options=["fast", "quality"],
                    default="quality",
                    tooltip="quality is better at text, many references and fine detail; fast costs less.",
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=["auto", _FLUX31_MATCH_IMAGE, *_FLUX3_IMAGE_ASPECT_RATIOS[1:]],
                    default="auto",
                    tooltip="'auto' picks from the prompt or follows a single reference; "
                    "'match image 1' keeps image 1's framing.",
                ),
                IO.Combo.Input(
                    "resolution",
                    options=[*_FLUX31_IMAGE_RESOLUTIONS, _FLUX31_MATCH_IMAGE],
                    default="2K",
                    tooltip="'match image 1' keeps image 1's size, up to 4K.",
                ),
                IO.Combo.Input(
                    "grounding",
                    options=["off", "auto", "force"],
                    default="auto",
                    tooltip="Let the model search the web for facts and reference images. "
                    "'auto' searches when the prompt needs it; 'force' always does.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
                ),
                IO.Int.Input(
                    "safety_tolerance",
                    default=4,
                    min=0,
                    max=4,
                    advanced=True,
                    tooltip="Moderation tolerance, 0 is the strictest.",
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
                depends_on=IO.PriceBadgeDepends(widgets=["mode", "resolution"]),
                expr="""
                (
                  $prices := {
                    "fast": {"1k": 0.02145, "1.5k": 0.03432, "2k": 0.0572, "2.5k": 0.09438, "3.5k": 0.12727, "4k": 0.1573},
                    "quality": {"1k": 0.0429, "1.5k": 0.06006, "2k": 0.0858, "2.5k": 0.1859, "3.5k": 0.29029, "4k": 0.4004}
                  };
                  $mode := $lookup($prices, widgets.mode);
                  $usd := $lookup($mode, widgets.resolution);
                  $usd ? {"type": "usd", "usd": $usd}
                       : {"type": "range_usd", "min_usd": $lookup($mode, "1k"), "max_usd": $lookup($mode, "4k")}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        images: IO.Autogrow.Type,
        mode: str,
        aspect_ratio: str,
        resolution: str,
        grounding: str,
        seed: int,
        safety_tolerance: int,
        mask: Input.Mask | None = None,
        bounding_boxes: list | None = None,
    ) -> IO.NodeOutput:
        validate_string(prompt, field_name="prompt", min_length=1, max_length=_FLUX31_MAX_PROMPT_LENGTH)
        reference_images = [image for tensor in (images or {}).values() if tensor is not None for image in tensor]
        _flux31_validate_inputs(
            reference_images, mask, aspect_ratio, resolution, len(bounding_boxes) if bounding_boxes else 0
        )
        image_urls = None
        if reference_images:
            image_urls = [await _flux31_upload_full_size(cls, reference_images[0], "Uploading image 1")]
            if len(reference_images) > 1:
                image_urls += await upload_images_to_comfyapi(
                    cls, reference_images[1:], max_images=_FLUX31_MAX_IMAGES - 1, wait_label="Uploading references"
                )
        mask_url = None
        if mask is not None:
            mask_url = await _flux31_upload_full_size(cls, convert_mask_to_image(mask[:1])[0], "Uploading mask")
        width = height = None
        if resolution == _FLUX31_MATCH_IMAGE:
            width, height = _flux31_match_size(reference_images[0], aspect_ratio)
        response = await router_op(
            cls,
            "bfl/flux-3.1-image",
            response_model=BFLFluxStatusResponse,
            data=Flux31ImageRequest(
                prompt=prompt,
                images=image_urls,
                mask=mask_url,
                bounding_boxes=_flux31_box_rows(bounding_boxes) if bounding_boxes else None,
                mode=mode,
                aspect_ratio="match_first_image" if aspect_ratio == _FLUX31_MATCH_IMAGE else aspect_ratio,
                resolution=_FLUX31_IMAGE_RESOLUTIONS.get(resolution),
                width=width,
                height=height,
                grounding=grounding,
                safety_tolerance=safety_tolerance,
                output_format="png",
            ),
        )
        return IO.NodeOutput(await download_url_to_image_tensor(response.result["sample"]))


_FLUX3MAX_FPS = 24
_FLUX3MAX_MAX_PROMPT_LENGTH = 50000


class Flux3MaxVideoNodeBase(IO.ComfyNode):

    @classmethod
    def common_inputs(cls) -> list:
        return [
            IO.Combo.Input(
                "aspect_ratio",
                options=_FLUX3_ASPECT_RATIOS,
                default="auto",
                tooltip="Output aspect ratio. 'auto' is 16:9 for text prompts and follows the first image otherwise.",
            ),
            IO.Combo.Input(
                "duration",
                options=[str(i) for i in range(_FLUX3_MIN_DURATION, _FLUX3_MAX_DURATION + 1)],
                default="5",
                tooltip="Clip length in seconds.",
            ),
            IO.Combo.Input(
                "resolution",
                options=["720p", "1080p"],
                default="720p",
                tooltip="Output resolution.",
            ),
            IO.Combo.Input(
                "reasoning_level",
                options=["low", "high"],
                default="high",
                tooltip="How much the model reasons about and expands the prompt before generating. "
                "'high' takes longer; the price is the same.",
            ),
            IO.Boolean.Input(
                "generate_audio",
                default=True,
                tooltip="Generate synchronized audio. Off produces a video with no audio track.",
            ),
            IO.Int.Input(
                "seed",
                default=42,
                min=0,
                max=2147483646,
                control_after_generate=True,
                tooltip="Seed controls whether the node should re-run; "
                "results are non-deterministic regardless of seed.",
            ),
        ]

    @classmethod
    def common_fields(
        cls,
        prompt: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        reasoning_level: str,
        generate_audio: bool,
        seed: int,
    ) -> dict:
        validate_string(prompt, field_name="prompt", min_length=1, max_length=_FLUX3MAX_MAX_PROMPT_LENGTH)
        return {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "duration": int(duration),
            "resolution": resolution,
            "reasoning_level": reasoning_level,
            "generate_audio": generate_audio,
            "seed": seed,
        }

    @classmethod
    def price_badge(cls) -> IO.PriceBadge:
        return IO.PriceBadge(
            depends_on=IO.PriceBadgeDepends(widgets=["resolution", "duration"]),
            expr="""
                (
                  $promo := $now() < "2026-11-07T00:00:00.000Z";
                  $rate := widgets.resolution = "1080p"
                    ? ($promo ? 0.103675 : 0.4147)
                    : ($promo ? 0.060775 : 0.2431);
                  {"type":"usd","usd": $rate * $number(widgets.duration)}
                )
                """,
        )


async def _flux3max_execute(cls: type[IO.ComfyNode], model: str, request: Flux3MaxVideoRequest) -> IO.NodeOutput:
    result = await router_op(cls, model, response_model=Flux3MaxResult, data=request)
    return IO.NodeOutput(await download_url_to_video_output(result.video.url))


class Flux3MaxTextToVideoNode(Flux3MaxVideoNodeBase):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux3MaxTextToVideoNode",
            display_name="FLUX 3 Max Text to Video",
            category="partner/video/BFL",
            description="Generates a video with synchronized audio from a text prompt via FLUX 3 Max.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="What you want, in plain language. Describe ambient sound, music and speech "
                    "separately for layered audio.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        reasoning_level: str,
        generate_audio: bool,
        seed: int,
    ) -> IO.NodeOutput:
        request = Flux3MaxVideoRequest(
            **cls.common_fields(prompt, aspect_ratio, duration, resolution, reasoning_level, generate_audio, seed)
        )
        return await _flux3max_execute(cls, "fal/flux-3-max", request)


class Flux3MaxImageToVideoNode(Flux3MaxVideoNodeBase):

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="Flux3MaxImageToVideoNode",
            display_name="FLUX 3 Max Image to Video",
            category="partner/video/BFL",
            description="Animates 1 to 10 images with FLUX 3 Max. Each image becomes a frame of the clip: "
            "one image opens it, two become its first and last frame, and more are spread across it "
            "or pinned to times you choose.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="How the scene should move and sound.",
                ),
                IO.Autogrow.Input(
                    "keyframes",
                    template=IO.Autogrow.TemplatePrefix(
                        IO.Image.Input("image", tooltip="Keyframe image."),
                        prefix="image_",
                        min=1,
                        max=_FLUX3_MAX_IMAGES,
                    ),
                    tooltip="1 to 10 images, in playback order.",
                ),
                IO.DynamicCombo.Input(
                    "placement",
                    options=[
                        IO.DynamicCombo.Option("spread across the clip", []),
                        IO.DynamicCombo.Option(
                            "at times",
                            [
                                IO.String.Input(
                                    "times",
                                    default="0",
                                    tooltip="One time in seconds per image, comma-separated and "
                                    "increasing, e.g. '0, 2.5, 5'.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="'spread across the clip' puts the first image at the start, the last at the end "
                    "and the rest evenly between; 'at times' pins every image to a second you choose.",
                ),
                *cls.common_inputs(),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=cls.price_badge(),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        keyframes: IO.Autogrow.Type,
        placement: dict,
        aspect_ratio: str,
        duration: str,
        resolution: str,
        reasoning_level: str,
        generate_audio: bool,
        seed: int,
    ) -> IO.NodeOutput:
        fields = cls.common_fields(prompt, aspect_ratio, duration, resolution, reasoning_level, generate_audio, seed)
        images = [
            image
            for batch in keyframes.values()
            if batch is not None
            for image in (batch if batch.ndim == 4 else [batch])
        ]
        if len(images) > _FLUX3_MAX_IMAGES:
            raise ValueError(f"FLUX 3 Max supports at most {_FLUX3_MAX_IMAGES} keyframe images, got {len(images)}.")
        if not images:
            raise ValueError("Connect at least one keyframe image.")
        times = None
        if placement["placement"] == "at times":
            times = _flux3_parse_times(placement["times"], len(images), fields["duration"])
        urls = await upload_images_to_comfyapi(
            cls, images, max_images=_FLUX3_MAX_IMAGES, wait_label="Uploading keyframes"
        )
        if times is None and len(urls) <= 2:
            request = Flux3MaxVideoRequest(
                image_url=urls[0], end_image_url=urls[1] if len(urls) == 2 else None, **fields
            )
            return await _flux3max_execute(cls, "fal/flux-3-max-i2v", request)
        if times is None:
            last_frame = fields["duration"] * _FLUX3MAX_FPS
            frames = [round(i * last_frame / (len(urls) - 1)) for i in range(len(urls))]
        else:
            frames = [round(time * _FLUX3MAX_FPS) for time in times]
        request = Flux3MaxVideoRequest(
            keyframes=[Flux3MaxKeyframe(image_url=url, frame_index=frame) for url, frame in zip(urls, frames)],
            **fields,
        )
        return await _flux3max_execute(cls, "fal/flux-3-max-keyframes", request)


class BFLExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            FluxProUltraImageNode,
            FluxKontextProImageNode,
            FluxKontextMaxImageNode,
            FluxProExpandNode,
            FluxProFillNode,
            FluxEraseNode,
            FluxVTONode,
            Flux2ProImageNode,
            Flux2MaxImageNode,
            Flux2ImageNode,
            Flux3TextToVideoNode,
            Flux3ImageToVideoNode,
            Flux3VideoContinuationNode,
            Flux31TextToVideoNode,
            Flux31ImageToVideoNode,
            Flux31ReferenceToVideoNode,
            FluxVideoUpscaleNode,
            FluxVideoUpscaleNodeV2,
            FluxVideoEditNode,
            Flux3ImageNode,
            Flux31ImageNode,
            Flux3MaxTextToVideoNode,
            Flux3MaxImageToVideoNode,
        ]


async def comfy_entrypoint() -> BFLExtension:
    return BFLExtension()
