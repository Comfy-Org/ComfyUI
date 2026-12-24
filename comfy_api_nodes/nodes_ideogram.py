import asyncio
import math
import re
from io import BytesIO
from typing_extensions import override
from comfy.utils import common_upscale
from comfy_api.latest import IO, ComfyExtension
from PIL import Image
import numpy as np
import torch
from comfy_api_nodes.apis.ideogram import (
    Ideogram45Request,
    IdeogramGenerateResponse,
    IdeogramLayerizeRequest,
    IdeogramLayerizeResponse,
    IdeogramPImageRequest,
    IdeogramV3Request,
    IdeogramV3EditRequest,
    IdeogramV4Request,
    IdeogramVectorGenerateRequest,
    IdeogramVectorGenerationResponse,
    IdeogramVectorizeRequest,
    IdeogramVectorSubmitResponse,
)
from comfy_api_nodes.util import (
    ApiEndpoint,
    bytesio_to_image_tensor,
    download_url_as_bytesio,
    download_url_to_image_tensor,
    downscale_image_tensor,
    downscale_image_tensor_by_max_side,
    downscale_image_tensor_by_max_sides,
    get_number_of_images,
    pil_to_bytesio,
    poll_op,
    resize_mask_to_image,
    sync_op,
    tensor_to_bytesio,
    tensor_to_pil,
    validate_string,
)
from comfy_extras.nodes_images import SVG


V3_RATIO_MAP = {
    "1:3":"1x3",
    "3:1":"3x1",
    "1:2":"1x2",
    "2:1":"2x1",
    "9:16":"9x16",
    "16:9":"16x9",
    "10:16":"10x16",
    "16:10":"16x10",
    "2:3":"2x3",
    "3:2":"3x2",
    "3:4":"3x4",
    "4:3":"4x3",
    "4:5":"4x5",
    "5:4":"5x4",
    "1:1":"1x1",
}

V3_RESOLUTIONS= [
    "Auto",
    "512x1536",
    "576x1408",
    "576x1472",
    "576x1536",
    "640x1344",
    "640x1408",
    "640x1472",
    "640x1536",
    "704x1152",
    "704x1216",
    "704x1280",
    "704x1344",
    "704x1408",
    "704x1472",
    "736x1312",
    "768x1088",
    "768x1216",
    "768x1280",
    "768x1344",
    "800x1280",
    "832x960",
    "832x1024",
    "832x1088",
    "832x1152",
    "832x1216",
    "832x1248",
    "864x1152",
    "896x960",
    "896x1024",
    "896x1088",
    "896x1120",
    "896x1152",
    "960x832",
    "960x896",
    "960x1024",
    "960x1088",
    "1024x832",
    "1024x896",
    "1024x960",
    "1024x1024",
    "1088x768",
    "1088x832",
    "1088x896",
    "1088x960",
    "1120x896",
    "1152x704",
    "1152x832",
    "1152x864",
    "1152x896",
    "1216x704",
    "1216x768",
    "1216x832",
    "1248x832",
    "1280x704",
    "1280x768",
    "1280x800",
    "1312x736",
    "1344x640",
    "1344x704",
    "1344x768",
    "1408x576",
    "1408x640",
    "1408x704",
    "1472x576",
    "1472x640",
    "1472x704",
    "1536x512",
    "1536x576",
    "1536x640"
]

IDEOGRAM_45_GENERATE_PATH = "/proxy/ideogram/v2/image/generate/ideogram-4-5"
IDEOGRAM_45_PRECISE_EDIT_PATH = "/proxy/ideogram/v2/image/precise-edit/ideogram-4-5"
IDEOGRAM_45_MAX_IMAGES = 5
IDEOGRAM_45_MAX_PIXELS = 4194304
IDEOGRAM_45_MAX_SIDE = 4608
IDEOGRAM_45_MAX_SOURCE_PIXELS = 67108864
IDEOGRAM_45_MAX_UPLOAD_BYTES = 50000000
IDEOGRAM_45_SIZES = [
    "(2K) 2048x2048 (1:1)",
    "(2K) 1440x2880 (1:2)",
    "(2K) 2880x1440 (2:1)",
    "(2K) 1664x2496 (2:3)",
    "(2K) 2496x1664 (3:2)",
    "(2K) 1792x2240 (4:5)",
    "(2K) 2240x1792 (5:4)",
    "(2K) 1440x2560 (9:16)",
    "(2K) 2560x1440 (16:9)",
    "(2K) 1600x2560 (5:8)",
    "(2K) 2560x1600 (8:5)",
    "(2K) 1728x2304 (3:4)",
    "(2K) 2304x1728 (4:3)",
    "(2K) 1296x3168 (9:22)",
    "(2K) 3168x1296 (22:9)",
    "(2K) 1152x2944 (9:23)",
    "(2K) 2944x1152 (23:9)",
    "(2K) 1248x3328 (3:8)",
    "(2K) 3328x1248 (8:3)",
    "(2K) 1280x3072 (5:12)",
    "(2K) 3072x1280 (12:5)",
    "(2K) 1024x3072 (1:3)",
    "(2K) 3072x1024 (3:1)",
    "(1K) 1024x1024 (1:1)",
    "(1K) 896x1120 (4:5)",
    "(1K) 1120x896 (5:4)",
    "(1K) 864x1152 (3:4)",
    "(1K) 1152x864 (4:3)",
    "(1K) 832x1248 (2:3)",
    "(1K) 1248x832 (3:2)",
    "(1K) 800x1280 (5:8)",
    "(1K) 1280x800 (8:5)",
    "(1K) 720x1280 (9:16)",
    "(1K) 1280x720 (16:9)",
    "(1K) 720x1440 (1:2)",
    "(1K) 1440x720 (2:1)",
]
IDEOGRAM_45_EDIT_SIZES = [
    s for s in IDEOGRAM_45_SIZES if all(int(v) % 32 == 0 for v in s.split(" ")[1].split("x"))
]
IDEOGRAM_46_GENERATE_PATH = "/proxy/ideogram/v2/image/generate/ideogram-4-6"
IDEOGRAM_46_PRECISE_EDIT_PATH = "/proxy/ideogram/v2/image/precise-edit/ideogram-4-6"
IDEOGRAM_46_MAX_PIXELS = 16777216
IDEOGRAM_46_MAX_SIDE = 8192
IDEOGRAM_46_VERY_LOW_MAX_PIXELS = 4194304
IDEOGRAM_46_SIZES = [
    "(1K) 1024x1024 (1:1)",
    "(1K) 896x1120 (4:5)",
    "(1K) 1120x896 (5:4)",
    "(1K) 864x1152 (3:4)",
    "(1K) 1152x864 (4:3)",
    "(1K) 832x1248 (2:3)",
    "(1K) 1248x832 (3:2)",
    "(1K) 800x1280 (5:8)",
    "(1K) 1280x800 (8:5)",
    "(2K) 2048x2048 (1:1)",
    "(2K) 1440x2880 (1:2)",
    "(2K) 2880x1440 (2:1)",
    "(2K) 1664x2496 (2:3)",
    "(2K) 2496x1664 (3:2)",
    "(2K) 1792x2240 (4:5)",
    "(2K) 2240x1792 (5:4)",
    "(2K) 1440x2560 (9:16)",
    "(2K) 2560x1440 (16:9)",
    "(2K) 1600x2560 (5:8)",
    "(2K) 2560x1600 (8:5)",
    "(2K) 1728x2304 (3:4)",
    "(2K) 2304x1728 (4:3)",
    "(2K) 1152x2944 (9:23)",
    "(2K) 2944x1152 (23:9)",
    "(2K) 1248x3328 (3:8)",
    "(2K) 3328x1248 (8:3)",
    "(2K) 1280x3072 (5:12)",
    "(2K) 3072x1280 (12:5)",
    "(2K) 1024x3072 (1:3)",
    "(2K) 3072x1024 (3:1)",
    "(4K) 4096x4096 (1:1)",
    "(4K) 2880x5760 (1:2)",
    "(4K) 5760x2880 (2:1)",
    "(4K) 3328x4992 (2:3)",
    "(4K) 4992x3328 (3:2)",
    "(4K) 3584x4480 (4:5)",
    "(4K) 4480x3584 (5:4)",
    "(4K) 2880x5120 (9:16)",
    "(4K) 5120x2880 (16:9)",
    "(4K) 3200x5120 (5:8)",
    "(4K) 5120x3200 (8:5)",
    "(4K) 3456x4608 (3:4)",
    "(4K) 4608x3456 (4:3)",
    "(4K) 2304x5888 (9:23)",
    "(4K) 5888x2304 (23:9)",
    "(4K) 2496x6656 (3:8)",
    "(4K) 6656x2496 (8:3)",
    "(4K) 2560x6144 (5:12)",
    "(4K) 6144x2560 (12:5)",
    "(4K) 2048x6144 (1:3)",
    "(4K) 6144x2048 (3:1)",
]
IDEOGRAM_46_LAYERIZE_PATH = "/proxy/ideogram/v2/design/layerize/ideogram-4-6"
IDEOGRAM_VECTOR_GENERATE_PATH = "/proxy/ideogram/v2/svg/generate/ideogram-vector-1"
IDEOGRAM_VECTOR_VECTORIZE_PATH = "/proxy/ideogram/v2/svg/vectorize/ideogram-vector-1"
IDEOGRAM_VECTOR_MODELS = ["ideogram-vector-1"]
IDEOGRAM_VECTOR_MAX_SIDE = 2048
IDEOGRAM_VECTOR_ASPECT_RATIOS = [
    "auto", "1:3", "1:2", "9:16", "10:16", "2:3", "3:4", "4:5", "1:1", "5:4", "4:3", "3:2", "16:10", "16:9", "2:1", "3:1",
]
_IMAGE_REF_RE = re.compile(r"@image(?P<idx>\d*)(?!\w)", re.IGNORECASE | re.ASCII)


async def download_and_process_images(image_urls):
    """Helper function to download and process multiple images from URLs"""

    # Initialize list to store image tensors
    image_tensors = []

    for image_url in image_urls:
        # Using functions from apinode_utils.py to handle downloading and processing
        image_bytesio = await download_url_as_bytesio(image_url)  # Download image content to BytesIO
        img_tensor = bytesio_to_image_tensor(image_bytesio, mode="RGB")  # Convert to torch.Tensor with RGB mode
        image_tensors.append(img_tensor)

    # Stack tensors to match (N, width, height, channels)
    if image_tensors:
        stacked_tensors = torch.cat(image_tensors, dim=0)
    else:
        raise Exception("No valid images were processed")

    return stacked_tensors


class IdeogramV3(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramV3",
            display_name="Ideogram V3",
            category="partner/image/Ideogram",
            description="Generates images using the Ideogram V3 model. "
                        "Supports both regular image generation from text prompts and image editing with mask.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the image generation or editing",
                ),
                IO.Image.Input(
                    "image",
                    tooltip="Optional reference image for image editing.",
                    optional=True,
                ),
                IO.Mask.Input(
                    "mask",
                    tooltip="Optional mask for inpainting (white areas will be replaced)",
                    optional=True,
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=list(V3_RATIO_MAP.keys()),
                    default="1:1",
                    tooltip="The aspect ratio for image generation. Ignored if resolution is not set to Auto.",
                    optional=True,
                ),
                IO.Combo.Input(
                    "resolution",
                    options=V3_RESOLUTIONS,
                    default="Auto",
                    tooltip="The resolution for image generation. "
                            "If not set to Auto, this overrides the aspect_ratio setting.",
                    optional=True,
                ),
                IO.Combo.Input(
                    "magic_prompt_option",
                    options=["AUTO", "ON", "OFF"],
                    default="AUTO",
                    tooltip="Determine if MagicPrompt should be used in generation",
                    optional=True,
                    advanced=True,
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    step=1,
                    control_after_generate=True,
                    display_mode=IO.NumberDisplay.number,
                    optional=True,
                ),
                IO.Int.Input(
                    "num_images",
                    default=1,
                    min=1,
                    max=8,
                    step=1,
                    display_mode=IO.NumberDisplay.number,
                    optional=True,
                ),
                IO.Combo.Input(
                    "rendering_speed",
                    options=["DEFAULT", "TURBO", "QUALITY"],
                    default="DEFAULT",
                    tooltip="Controls the trade-off between generation speed and quality",
                    optional=True,
                    advanced=True,
                ),
                IO.Image.Input(
                    "character_image",
                    tooltip="Image to use as character reference.",
                    optional=True,
                ),
                IO.Mask.Input(
                    "character_mask",
                    tooltip="Optional mask for character reference image.",
                    optional=True,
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
                depends_on=IO.PriceBadgeDepends(widgets=["rendering_speed", "num_images"], inputs=["character_image"]),
                expr="""
                (
                  $n := widgets.num_images;
                  $speed := widgets.rendering_speed;
                  $hasChar := inputs.character_image.connected;
                  $base :=
                    $contains($speed,"quality") ? ($hasChar ? 0.286 : 0.1287) :
                    $contains($speed,"default") ? ($hasChar ? 0.2145 : 0.0858) :
                    $contains($speed,"turbo") ? ($hasChar ? 0.143 : 0.0429) :
                    0.0858;
                  {"type":"usd","usd": $round($base * $n, 2)}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt,
        image=None,
        mask=None,
        resolution="Auto",
        aspect_ratio="1:1",
        magic_prompt_option="AUTO",
        seed=0,
        num_images=1,
        rendering_speed="DEFAULT",
        character_image=None,
        character_mask=None,
    ):
        if rendering_speed == "BALANCED":  # for backward compatibility
            rendering_speed = "DEFAULT"

        character_img_binary = None
        character_mask_binary = None

        if character_image is not None:
            input_tensor = character_image.squeeze().cpu()
            if character_mask is not None:
                character_mask = resize_mask_to_image(character_mask, character_image, allow_gradient=False)
                character_mask = 1.0 - character_mask
                if character_mask.shape[1:] != character_image.shape[1:-1]:
                    raise Exception("Character mask and image must be the same size")

                mask_np = (character_mask.squeeze().cpu().numpy() * 255).astype(np.uint8)
                mask_img = Image.fromarray(mask_np)
                mask_byte_arr = BytesIO()
                mask_img.save(mask_byte_arr, format="PNG")
                mask_byte_arr.seek(0)
                character_mask_binary = mask_byte_arr
                character_mask_binary.name = "mask.png"

            img_np = (input_tensor.numpy() * 255).astype(np.uint8)
            img = Image.fromarray(img_np)
            img_byte_arr = BytesIO()
            img.save(img_byte_arr, format="PNG")
            img_byte_arr.seek(0)
            character_img_binary = img_byte_arr
            character_img_binary.name = "image.png"
        elif character_mask is not None:
            raise Exception("Character mask requires character image to be present")

        # Check if both image and mask are provided for editing mode
        if image is not None and mask is not None:
            # Process image and mask
            input_tensor = image.squeeze().cpu()
            # Resize mask to match image dimension
            mask = resize_mask_to_image(mask, image, allow_gradient=False)
            # Invert mask, as Ideogram API will edit black areas instead of white areas (opposite of convention).
            mask = 1.0 - mask

            # Validate mask dimensions match image
            if mask.shape[1:] != image.shape[1:-1]:
                raise Exception("Mask and Image must be the same size")

            # Process image
            img_np = (input_tensor.numpy() * 255).astype(np.uint8)
            img = Image.fromarray(img_np)
            img_byte_arr = BytesIO()
            img.save(img_byte_arr, format="PNG")
            img_byte_arr.seek(0)
            img_binary = img_byte_arr
            img_binary.name = "image.png"

            # Process mask - white areas will be replaced
            mask_np = (mask.squeeze().cpu().numpy() * 255).astype(np.uint8)
            mask_img = Image.fromarray(mask_np)
            mask_byte_arr = BytesIO()
            mask_img.save(mask_byte_arr, format="PNG")
            mask_byte_arr.seek(0)
            mask_binary = mask_byte_arr
            mask_binary.name = "mask.png"

            # Create edit request
            edit_request = IdeogramV3EditRequest(
                prompt=prompt,
                rendering_speed=rendering_speed,
            )

            # Add optional parameters
            if magic_prompt_option != "AUTO":
                edit_request.magic_prompt = magic_prompt_option
            if seed != 0:
                edit_request.seed = seed
            if num_images > 1:
                edit_request.num_images = num_images

            files = {
                "image": img_binary,
                "mask": mask_binary,
            }
            if character_img_binary:
                files["character_reference_images"] = character_img_binary
            if character_mask_binary:
                files["character_mask_binary"] = character_mask_binary

            response = await sync_op(
                cls,
                ApiEndpoint(path="/proxy/ideogram/ideogram-v3/edit", method="POST"),
                response_model=IdeogramGenerateResponse,
                data=edit_request,
                files=files,
                content_type="multipart/form-data",
            )

        elif image is not None or mask is not None:
            # If only one of image or mask is provided, raise an error
            raise Exception("Ideogram V3 image editing requires both an image AND a mask")
        else:
            # Create generation request
            gen_request = IdeogramV3Request(
                prompt=prompt,
                rendering_speed=rendering_speed,
            )

            # Handle resolution vs aspect ratio
            if resolution != "Auto":
                gen_request.resolution = resolution
            elif aspect_ratio != "1:1":
                v3_aspect = V3_RATIO_MAP.get(aspect_ratio)
                if v3_aspect:
                    gen_request.aspect_ratio = v3_aspect

            # Add optional parameters
            if magic_prompt_option != "AUTO":
                gen_request.magic_prompt = magic_prompt_option
            if seed != 0:
                gen_request.seed = seed
            if num_images > 1:
                gen_request.num_images = num_images

            files = {}
            if character_img_binary:
                files["character_reference_images"] = character_img_binary
            if character_mask_binary:
                files["character_mask_binary"] = character_mask_binary
            if files:
                gen_request.style_type = "AUTO"

            response = await sync_op(
                cls,
                endpoint=ApiEndpoint(path="/proxy/ideogram/ideogram-v3/generate", method="POST"),
                response_model=IdeogramGenerateResponse,
                data=gen_request,
                files=files if files else None,
                content_type="multipart/form-data",
            )

        if not response.data or len(response.data) == 0:
            raise Exception("No images were generated in the response")

        image_urls = [image_data.url for image_data in response.data if image_data.url]
        if not image_urls:
            raise Exception("No image URLs were generated in the response")
        return IO.NodeOutput(await download_and_process_images(image_urls))


class IdeogramV4(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramV4",
            display_name="Ideogram V4",
            category="partner/image/Ideogram",
            description="Generates images using the Ideogram 4.0 model from a text prompt.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Text prompt for the image generation.",
                ),
                IO.Combo.Input(
                    "resolution",
                    options=[
                        "Auto",
                        "2048x2048 (1:1)",
                        "1440x2880 (1:2)",
                        "2880x1440 (2:1)",
                        "1664x2496 (2:3)",
                        "2496x1664 (3:2)",
                        "1792x2240 (4:5)",
                        "2240x1792 (5:4)",
                        "1440x2560 (9:16)",
                        "2560x1440 (16:9)",
                        "1600x2560 (5:8)",
                        "2560x1600 (8:5)",
                        "1728x2304 (3:4)",
                        "2304x1728 (4:3)",
                        "1296x3168 (9:22)",
                        "3168x1296 (22:9)",
                        "1152x2944 (9:23)",
                        "2944x1152 (23:9)",
                        "1248x3328 (3:8)",
                        "3328x1248 (8:3)",
                        "1280x3072 (5:12)",
                        "3072x1280 (12:5)",
                    ],
                    default="Auto",
                ),
                IO.Combo.Input(
                    "rendering_speed",
                    options=["DEFAULT", "TURBO", "QUALITY"],
                    default="DEFAULT",
                    tooltip="Controls the trade-off between generation speed and quality.",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    step=1,
                    control_after_generate=True,
                    display_mode=IO.NumberDisplay.number,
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
                depends_on=IO.PriceBadgeDepends(widgets=["rendering_speed"]),
                expr="""
                (
                  $speed := widgets.rendering_speed;
                  $price :=
                    $contains($speed,"turbo") ? 0.0429 :
                    $contains($speed,"quality") ? 0.143 :
                    0.0858;
                  {"type":"usd","usd": $price}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        resolution: str,
        rendering_speed: str,
        seed: int,
    ):
        validate_string(prompt, strip_whitespace=True, min_length=1)
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/ideogram/ideogram-v4/generate", method="POST"),
            response_model=IdeogramGenerateResponse,
            data=IdeogramV4Request(
                text_prompt=prompt,
                resolution=resolution.split(" ")[0] if resolution != "Auto" else None,
                rendering_speed=rendering_speed,
            ),
        )

        if not response.data or len(response.data) == 0:
            raise Exception("No images were generated in the response")
        image_urls = [image_data.url for image_data in response.data if image_data.url]
        if not image_urls:
            raise Exception("No image URLs were generated in the response")
        return IO.NodeOutput(await download_and_process_images(image_urls))


class IdeogramPImage(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramPImage",
            display_name="Ideogram & Pruna P-Image",
            category="partner/image/Ideogram",
            description="Generates images using P-Image, Ideogram's fast text-to-image model. "
                        "Strong typography and photorealism; "
                        "supports Ideogram 4.0 structured JSON captions for exact text, "
                        "colors and layout.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Text prompt. Also accepts an Ideogram 4.0 structured JSON caption "
                            "(exact colors as #RRGGBB hexes, exact text strings, bounding-box "
                            "layout) — set prompt_upsampling to OFF to use it verbatim.",
                ),
                IO.Combo.Input(
                    "quality",
                    options=["VERY_LOW", "LOW", "MEDIUM", "HIGH"],
                    default="MEDIUM",
                    tooltip="Speed/price/quality tier. MEDIUM is the everyday default; HIGH for "
                            "complex prompts, fine detail and difficult text; VERY_LOW/LOW for "
                            "drafts at scale. Difficult text renders poorly below MEDIUM.",
                ),
                IO.Combo.Input(
                    "resolution",
                    options=["1K", "2K"],
                    default="1K",
                    tooltip="Output size class (exact pixels follow the aspect ratio, e.g. "
                            "16:9 gives 1280x720 at 1K and 2560x1440 at 2K). "
                            "Prefer HIGH + 2K for crisp typography.",
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=list(V3_RATIO_MAP.keys()),
                    default="1:1",
                    tooltip="The aspect ratio for image generation.",
                ),
                IO.Combo.Input(
                    "prompt_upsampling",
                    options=["AUTO", "ON", "OFF"],
                    default="AUTO",
                    tooltip="Expands short prompts into a detailed structured caption before "
                            "generation (the rewritten prompt is returned as final_prompt). "
                            "Set OFF when supplying your own JSON caption or exact wording.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    step=1,
                    control_after_generate=True,
                    display_mode=IO.NumberDisplay.number,
                    optional=True,
                    tooltip="Seed for reproducible generation. With prompt_upsampling OFF, "
                            "the same seed and settings return the same image; with ON/AUTO "
                            "the prompt rewrite varies per run — reproduce a result by reusing "
                            "its final_prompt output with prompt_upsampling OFF and the same "
                            "seed.",
                ),
            ],
            outputs=[
                IO.Image.Output(),
                IO.String.Output(
                    "final_prompt",
                    tooltip="The prompt the image was actually generated from (the rewritten "
                            "structured caption when prompt_upsampling ran, else your prompt). "
                            "Feed it back with prompt_upsampling OFF and the same seed to "
                            "reproduce this image.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["quality", "resolution"]),
                expr="""
                (
                  $q := widgets.quality;
                  $is2k := $contains(widgets.resolution, "2k");
                  $usd :=
                    $contains($q, "very_low") ? ($is2k ? 0.00858 : 0.00429) :
                    $contains($q, "high")     ? ($is2k ? 0.0429  : 0.02145) :
                    $contains($q, "medium")   ? ($is2k ? 0.0286  : 0.0143)  :
                                                ($is2k ? 0.02145 : 0.010725);
                  {"type": "usd", "usd": $usd}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        quality: str = "MEDIUM",
        resolution: str = "1K",
        aspect_ratio: str = "1:1",
        prompt_upsampling: str = "AUTO",
        seed: int = 42,
    ):
        validate_string(prompt, strip_whitespace=True, min_length=1)
        request = IdeogramPImageRequest(
            prompt=prompt,
            quality=quality,
            resolution=resolution,
            aspect_ratio=V3_RATIO_MAP[aspect_ratio],
            prompt_upsampling=prompt_upsampling,
            seed=seed,
        )
        response = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/ideogram/text-to-image/p-image-ideogram", method="POST"),
            response_model=IdeogramGenerateResponse,
            data=request,
        )
        if not response.data:
            raise Exception("No images were generated in the response")
        image_urls = [image_data.url for image_data in response.data if image_data.url]
        if not image_urls:
            if any(image_data.is_image_safe is False for image_data in response.data):
                raise Exception(
                    "The generation was blocked by Ideogram's content safety filter. "
                    "Adjust the prompt and try again."
                )
            raise Exception("No image URLs were generated in the response")
        return IO.NodeOutput(
            await download_and_process_images(image_urls),
            response.data[0].prompt or prompt,
        )


def _resolve_image_refs(prompt: str, total_images: int) -> str:
    parts = []
    pos = 0
    prev_end = -1
    for match in _IMAGE_REF_RE.finditer(prompt):
        start = match.start()
        if start > 0 and start != prev_end and prompt[start - 1].isascii() and (prompt[start - 1].isalnum() or prompt[start - 1] == "_"):
            continue
        idx = int(match.group("idx") or 1)
        if not 1 <= idx <= total_images:
            raise ValueError(
                f"The prompt references @Image{idx}, but only {total_images} images "
                f"are connected (a batched input counts once per image)."
            )
        parts.append(prompt[pos:start])
        parts.append(f"image {idx}")
        pos = match.end()
        prev_end = match.end()
    parts.append(prompt[pos:])
    return "".join(parts)


def _ideogram_45_images(model: dict, check_first_aspect: bool) -> list[torch.Tensor]:
    images = [image for key in model["images"] for image in model["images"][key]]
    if len(images) > IDEOGRAM_45_MAX_IMAGES:
        raise ValueError(
            f"A maximum of {IDEOGRAM_45_MAX_IMAGES} images is supported; got {len(images)} "
            f"(a batched input counts once per image)."
        )
    for i, image in enumerate(images, start=1):
        if i == 1 and not check_first_aspect:
            continue
        height, width = image.shape[0], image.shape[1]
        if max(width, height) > 6 * min(width, height):
            raise ValueError(f"Image {i} is {width}x{height}; its aspect ratio must be between 1:6 and 6:1.")
    return images


def _ideogram_45_image_file(image: torch.Tensor) -> BytesIO:
    image = image.unsqueeze(0)
    height, width = image.shape[1], image.shape[2]
    scale = min(1.0, IDEOGRAM_45_MAX_SIDE / max(width, height), math.sqrt(IDEOGRAM_45_MAX_PIXELS / (width * height)))
    while True:
        new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
        if math.ceil(new_width / 32) * math.ceil(new_height / 32) * 1024 <= IDEOGRAM_45_MAX_PIXELS:
            break
        scale *= 0.995
    if (new_width, new_height) != (width, height):
        image = common_upscale(image.movedim(-1, 1), new_width, new_height, "lanczos", "disabled").movedim(1, -1)
    return tensor_to_bytesio(image, total_pixels=None, mime_type="image/png")


def _ideogram_46_fit(image: torch.Tensor) -> torch.Tensor:
    image = downscale_image_tensor_by_max_sides(
        image.unsqueeze(0), max_long_side=IDEOGRAM_46_MAX_SIDE, max_short_side=IDEOGRAM_46_MAX_SIDE
    )
    return downscale_image_tensor(image, total_pixels=IDEOGRAM_46_MAX_PIXELS)[0]


def _ideogram_45_full_size_file(image: torch.Tensor, max_bytes: int) -> tuple[str, BytesIO, str]:
    pil_image = tensor_to_pil(image, total_pixels=None)
    file = pil_to_bytesio(pil_image, mime_type="image/png")
    if file.getbuffer().nbytes <= max_bytes:
        return "image_1.png", file, "image/png"
    file = BytesIO()
    pil_image.convert("RGB").save(file, format="JPEG", quality=95)
    if file.getbuffer().nbytes > max_bytes:
        raise ValueError(
            "The images exceed Ideogram's 50 MB upload limit even with image 1 as JPEG; use fewer reference images."
        )
    file.seek(0)
    return "image_1.jpg", file, "image/jpeg"


def _ideogram_45_mask_file(mask: torch.Tensor, image: torch.Tensor) -> BytesIO:
    mask = mask.reshape(-1, mask.shape[-2], mask.shape[-1])[:1]
    keep = (resize_mask_to_image(mask, image.unsqueeze(0))[0] <= 0.5).cpu().numpy()
    if keep.all() or not keep.any():
        raise ValueError("The mask must mark both an area to edit (white) and an area to keep (black).")
    file = BytesIO()
    Image.fromarray(keep.astype(np.uint8) * 255).save(file, format="PNG")
    file.seek(0)
    return file


def _ideogram_45_min_span(start: int, end: int, size: int, min_span: int) -> tuple[int, int]:
    if end - start >= min_span:
        return start, end
    start = min(max(0, (start + end - min_span) // 2), max(0, size - min_span))
    return start, min(size, start + min_span)


def _ideogram_45_region(bboxes, width: int, height: int, max_pixels: int, max_side: int) -> str:
    if isinstance(bboxes, dict):
        boxes = [bboxes]
    elif bboxes and isinstance(bboxes[0], list):
        boxes = bboxes[0]
    else:
        boxes = bboxes
    if not boxes:
        raise ValueError("The context_window_bboxes input contains no bounding box.")
    x0 = max(0, min(round(b["x"]) for b in boxes))
    y0 = max(0, min(round(b["y"]) for b in boxes))
    x1 = min(width, max(round(b["x"] + b["width"]) for b in boxes))
    y1 = min(height, max(round(b["y"] + b["height"]) for b in boxes))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"The bounding boxes lie outside image 1 ({width}x{height}).")
    x0, x1 = _ideogram_45_min_span(x0, x1, width, 256)
    y0, y1 = _ideogram_45_min_span(y0, y1, height, 256)
    x0, x1 = _ideogram_45_min_span(x0, x1, width, math.ceil((y1 - y0) / 6))
    y0, y1 = _ideogram_45_min_span(y0, y1, height, math.ceil((x1 - x0) / 6))
    w, h = x1 - x0, y1 - y0
    if max(w, h) > max_side or math.ceil(w / 32) * math.ceil(h / 32) * 1024 > max_pixels:
        side = math.isqrt(max_pixels)
        raise ValueError(
            f"Region {w}x{h} is too large; each side can be up to {max_side} pixels and the area "
            f"up to that of {side}x{side}."
        )
    if max(w, h) > 6 * min(w, h):
        raise ValueError(f"Region {w}x{h} exceeds the maximum aspect ratio of 6:1.")
    return f"{y0},{x0},{y1},{x1}"


async def _ideogram_45_output(cls: type[IO.ComfyNode], response: IdeogramGenerateResponse) -> torch.Tensor:
    data = response.data or []
    urls = [item.url for item in data if item.url]
    if not urls:
        if any(item.is_image_safe is False for item in data):
            raise Exception(
                "The result was blocked by Ideogram's content safety filter. "
                "Adjust the prompt or images and try again."
            )
        raise Exception("No images were generated in the response")
    return torch.cat([await download_url_to_image_tensor(url, cls=cls) for url in urls])


def _ideogram_45_quality_input(options: list[str]) -> IO.Combo.Input:
    return IO.Combo.Input(
        "quality",
        options=options,
        default="medium",
        tooltip="Quality tier. Higher tiers cost more and take longer.",
    )


def _ideogram_45_seed_input(tooltip: str) -> IO.Int.Input:
    return IO.Int.Input(
        "seed",
        default=42,
        min=0,
        max=2147483647,
        step=1,
        control_after_generate=True,
        display_mode=IO.NumberDisplay.number,
        tooltip=tooltip,
    )


def _ideogram_45_source_inputs() -> list:
    return [
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, IDEOGRAM_45_MAX_IMAGES + 1)],
                min=1,
            ),
            tooltip="Image 1 is the image to edit; images 2-5 are optional references. "
            "Refer to them in the prompt as @Image1, @Image2, ...; a batched input counts once per image.",
        ),
        IO.String.Input(
            "prompt",
            multiline=True,
            default="",
            tooltip="Editing instructions. Supports @Image1-style references to the input images.",
        ),
    ]


def _ideogram_45_edit_inputs(with_size: bool) -> list:
    inputs = _ideogram_45_source_inputs()
    if with_size:
        inputs.extend(
            [
                IO.Combo.Input(
                    "size",
                    options=["auto", "source", *IDEOGRAM_45_EDIT_SIZES, "custom"],
                    default="auto",
                    tooltip="Output size. 'auto' picks a ~2K canvas from the images and prompt, 'source' keeps "
                    "the size of image 1 (images above ~4 MP are scaled down first), and a preset with a different "
                    "aspect ratio recomposes the scene. Select 'custom' to use the width and height below.",
                ),
                IO.Int.Input(
                    "width",
                    default=2048,
                    min=256,
                    max=IDEOGRAM_45_MAX_SIDE,
                    step=32,
                    tooltip="Custom output width. Used only when size is set to 'custom'.",
                ),
                IO.Int.Input(
                    "height",
                    default=2048,
                    min=256,
                    max=IDEOGRAM_45_MAX_SIDE,
                    step=32,
                    tooltip="Custom output height. Used only when size is set to 'custom'.",
                ),
            ]
        )
    inputs.extend(
        [
            _ideogram_45_quality_input(["very_low", "low", "medium", "high"]),
            _ideogram_45_seed_input("Seed for generation. The same images, prompt, settings and seed give the same result."),
        ]
    )
    return inputs


def _ideogram_45_context_window_inputs() -> list:
    return [
        IO.Combo.Input(
            "context_window",
            options=["none", "auto", "custom"],
            default="none",
            optional=True,
            tooltip="Region of image 1 to edit. 'none' edits the whole image. 'auto' edits a region around "
            "context_window_mask, 'custom' the region from context_window_bboxes; both keep image 1 at full size "
            "and leave the rest unchanged.",
        ),
        IO.BoundingBox.Input(
            "context_window_bboxes",
            optional=True,
            force_input=True,
            tooltip="Region of image 1 to edit, e.g. from Create Bounding Boxes. Required when context_window is set "
            "to 'custom'; not used otherwise. Several boxes are merged into one region, which is enlarged to at least "
            "256 pixels per side and an aspect ratio of 6:1. The region can be up to 4608 pixels per side and about "
            "4 MP (e.g. 2048x2048).",
        ),
        IO.Mask.Input(
            "context_window_mask",
            optional=True,
            tooltip="White marks what to edit; the edit region is placed around it. Required when context_window is "
            "set to 'auto'; not used otherwise.",
        ),
    ]


def _ideogram_46_size_inputs(options: list[str], tooltip: str) -> list:
    return [
        IO.Combo.Input("size", options=options, default="auto", tooltip=tooltip),
        IO.Int.Input(
            "width",
            default=2048,
            min=256,
            max=IDEOGRAM_46_MAX_SIDE,
            step=32,
            tooltip="Custom output width. Used only when size is set to 'custom'.",
        ),
        IO.Int.Input(
            "height",
            default=2048,
            min=256,
            max=IDEOGRAM_46_MAX_SIDE,
            step=32,
            tooltip="Custom output height. Used only when size is set to 'custom'.",
        ),
    ]


def _ideogram_46_background_input() -> IO.Combo.Input:
    return IO.Combo.Input(
        "background",
        options=["auto", "opaque", "transparent"],
        default="auto",
        tooltip="'transparent' returns the image with an alpha channel, 'opaque' forces a solid background, "
        "'auto' follows the prompt.",
    )


def _ideogram_46_edit_inputs() -> list:
    return [
        *_ideogram_45_source_inputs(),
        *_ideogram_46_size_inputs(
            ["auto", "source", *IDEOGRAM_46_SIZES, "custom"],
            "Output size. 'auto' picks a ~2K canvas from the images and prompt, 'source' keeps the size of image 1 "
            "(images above 16.7 MP or 8192 pixels per side are scaled down first), and a preset with a different "
            "aspect ratio recomposes the scene. Select 'custom' to use the width and height below.",
        ),
        _ideogram_45_quality_input(["very_low", "low", "medium", "high"]),
        _ideogram_46_background_input(),
        _ideogram_45_seed_input(
            "Seed for generation. The same images, prompt, settings and seed give the same or a very similar result."
        ),
    ]


def _ideogram_46_precise_edit_inputs() -> list:
    return [
        *_ideogram_45_source_inputs(),
        _ideogram_45_quality_input(["very_low", "low", "medium", "high"]),
        _ideogram_45_seed_input(
            "Seed for generation. The same images, prompt, settings and seed give the same or a very similar result."
        ),
        IO.Combo.Input(
            "context_window",
            options=["none", "auto", "custom"],
            default="auto",
            tooltip="Region of image 1 to edit. 'auto' edits around the mask and keeps image 1 at full size, or the "
            "whole image when no mask is connected; 'none' edits the whole image, also with a mask; 'custom' edits "
            "the region from context_window_bboxes and keeps image 1 at full size. Whole-image edits scale images "
            "above 16.7 MP or 8192 pixels per side down first.",
        ),
        IO.BoundingBox.Input(
            "context_window_bboxes",
            optional=True,
            force_input=True,
            tooltip="Region of image 1 to edit, e.g. from Create Bounding Boxes. Required when context_window is set "
            "to 'custom'; not used otherwise. Several boxes are merged into one region, which is enlarged to at least "
            "256 pixels per side and an aspect ratio of 6:1. The region can be up to 8192 pixels per side and about "
            "16.7 MP (e.g. 4096x4096).",
        ),
        IO.Mask.Input(
            "mask",
            optional=True,
            tooltip="White marks the area to edit; everything else stays unchanged.",
        ),
    ]


def _ideogram_46_size(model: dict) -> str | None:
    size = model["size"]
    if size == "auto":
        return None
    if size == "source":
        return size
    if size == "custom":
        width, height = model["width"], model["height"]
        if width * height > IDEOGRAM_46_MAX_PIXELS:
            raise ValueError(
                f"Custom size {width}x{height} exceeds the maximum of {IDEOGRAM_46_MAX_PIXELS} pixels (4096x4096)."
            )
        if max(width, height) > 6 * min(width, height):
            raise ValueError(f"Custom size {width}x{height} exceeds the maximum aspect ratio of 6:1.")
    else:
        width, height = (int(v) for v in size.split(" ")[1].split("x"))
    if model["quality"] == "very_low" and width * height > IDEOGRAM_46_VERY_LOW_MAX_PIXELS:
        raise ValueError(
            f"Quality 'very_low' supports sizes up to {IDEOGRAM_46_VERY_LOW_MAX_PIXELS} pixels (2048x2048); "
            f"choose a smaller size or a higher quality."
        )
    return f"{width}x{height}"


def _ideogram_text_to_image_price_badge() -> IO.PriceBadge:
    return IO.PriceBadge(
        depends_on=IO.PriceBadgeDepends(
            widgets=["model", "model.quality", "model.size", "model.width", "model.height"]
        ),
        expr="""
        (
          $q := $lookup(widgets, "model.quality");
          widgets.model = "ideogram-4.6" ? (
            $s := $lookup(widgets, "model.size");
            $big := $s = "custom"
              ? $lookup(widgets, "model.width") * $lookup(widgets, "model.height") > 4194304
              : $contains($string($s), "(4k)");
            {"type": "usd", "usd": $q = "very_low" ? 0.01144
              : $q = "low" ? ($big ? 0.0858 : 0.0429)
              : $q = "high" ? ($big ? 0.286 : 0.143)
              : ($big ? 0.1716 : 0.0858)}
          ) : {"type": "usd", "usd": $q = "very_low" ? 0.01144 : $q = "low" ? 0.0429 : $q = "high" ? 0.143 : 0.0858}
        )
        """,
    )


def _ideogram_edit_price_badge() -> IO.PriceBadge:
    return IO.PriceBadge(
        depends_on=IO.PriceBadgeDepends(
            widgets=["model", "model.quality", "model.size", "model.width", "model.height"]
        ),
        expr="""
        (
          $q := $lookup(widgets, "model.quality");
          widgets.model = "ideogram-4.6" ? (
            $s := $lookup(widgets, "model.size");
            $p := $q = "very_low" ? [0.01144, 0.01144]
              : $q = "low" ? [0.0429, 0.0858]
              : $q = "high" ? [0.3146, 0.858]
              : [0.0858, 0.286];
            $s = "source" and $q != "very_low"
              ? {"type": "range_usd", "min_usd": $p[0], "max_usd": $p[1]}
              : {"type": "usd", "usd": (
                  $s = "custom"
                    ? $lookup(widgets, "model.width") * $lookup(widgets, "model.height") > 4194304
                    : $contains($string($s), "(4k)")
                ) ? $p[1] : $p[0]}
          ) : {"type": "usd", "usd": $q = "very_low" ? 0.01144 : $q = "low" ? 0.0429 : $q = "high" ? 0.3146 : 0.0858}
        )
        """,
    )


def _ideogram_precise_edit_price_badge() -> IO.PriceBadge:
    return IO.PriceBadge(
        depends_on=IO.PriceBadgeDepends(widgets=["model", "model.quality"]),
        expr="""
        (
          $q := $lookup(widgets, "model.quality");
          widgets.model = "ideogram-4.6" ? (
            $q = "very_low" ? {"type": "usd", "usd": 0.01144} : {
              "type": "range_usd",
              "min_usd": $q = "low" ? 0.0429 : $q = "high" ? 0.3146 : 0.0858,
              "max_usd": $q = "low" ? 0.0858 : $q = "high" ? 0.858 : 0.286
            }
          ) : {"type": "usd", "usd": $q = "very_low" ? 0.01144 : $q = "low" ? 0.0429 : $q = "high" ? 0.3146 : 0.0858}
        )
        """,
    )


def _ideogram_text_to_image_prompt_input() -> IO.String.Input:
    return IO.String.Input(
        "prompt",
        multiline=True,
        default="",
        tooltip="Text prompt. Also accepts an Ideogram structured JSON caption, for example a previous final_prompt.",
    )


def _ideogram_magic_prompt_input() -> IO.Combo.Input:
    return IO.Combo.Input(
        "magic_prompt",
        options=["auto", "on", "off"],
        default="auto",
        tooltip="Rewrites the prompt into a detailed structured caption before generating; 'off' keeps your "
        "wording as literal as possible. The caption is returned as final_prompt.",
        advanced=True,
    )


def _ideogram_text_to_image_seed_input() -> IO.Int.Input:
    return _ideogram_45_seed_input(
        "Seed for generation. Text-to-image is not reproducible from the seed alone because the prompt is "
        "rewritten on every run; to reproduce an image, reuse its final_prompt with magic_prompt set to 'off' "
        "and the same seed."
    )


def _ideogram_45_size(model: dict) -> str | None:
    size = model["size"]
    if size == "custom":
        width, height = model["width"], model["height"]
        if width * height > IDEOGRAM_45_MAX_PIXELS:
            raise ValueError(
                f"Custom size {width}x{height} exceeds the maximum of {IDEOGRAM_45_MAX_PIXELS} pixels (2048x2048)."
            )
        if max(width, height) > 6 * min(width, height):
            raise ValueError(f"Custom size {width}x{height} exceeds the maximum aspect ratio of 6:1.")
        return f"{width}x{height}"
    if size == "auto":
        return None
    if size == "source":
        return size
    return size.split(" ")[1]


class IdeogramTextToImageApi(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramTextToImageApi",
            display_name="Ideogram Text to Image",
            search_aliases=["ideogram 4.6", "ideogram 4.5"],
            category="partner/image/Ideogram",
            description="Generates images from a text prompt using Ideogram 4.6 or 4.5.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "ideogram-4.6",
                            [
                                _ideogram_text_to_image_prompt_input(),
                                *_ideogram_46_size_inputs(
                                    ["auto", *IDEOGRAM_46_SIZES, "custom"],
                                    "Output size. 'auto' lets the model pick a canvas that suits the prompt. "
                                    "Select 'custom' to use the width and height below.",
                                ),
                                _ideogram_45_quality_input(["very_low", "low", "medium", "high"]),
                                _ideogram_46_background_input(),
                                _ideogram_magic_prompt_input(),
                                _ideogram_text_to_image_seed_input(),
                            ],
                        ),
                        IO.DynamicCombo.Option(
                            "ideogram-4.5",
                            [
                                _ideogram_text_to_image_prompt_input(),
                                IO.Combo.Input(
                                    "size",
                                    options=["auto", *IDEOGRAM_45_SIZES],
                                    default="auto",
                                    tooltip="Output size. 'auto' lets the model pick a canvas that suits the prompt.",
                                ),
                                _ideogram_45_quality_input(["low", "medium", "high"]),
                                _ideogram_magic_prompt_input(),
                                _ideogram_text_to_image_seed_input(),
                            ],
                        ),
                    ],
                    tooltip="Model to use.",
                ),
            ],
            outputs=[
                IO.Image.Output(),
                IO.String.Output(
                    "final_prompt",
                    tooltip="The structured caption the image was generated from. Feed it back with "
                    "magic_prompt set to 'off' and the same seed to reproduce the image.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=_ideogram_text_to_image_price_badge(),
        )

    @classmethod
    async def execute(cls, model: dict):
        validate_string(model["prompt"], strip_whitespace=True, min_length=1, max_length=10000)
        if model["model"] == "ideogram-4.6":
            path = IDEOGRAM_46_GENERATE_PATH
            size = _ideogram_46_size(model)
            background = model["background"]
        else:
            path = IDEOGRAM_45_GENERATE_PATH
            size = None if model["size"] == "auto" else model["size"].split(" ")[1]
            background = None
        response = await sync_op(
            cls,
            ApiEndpoint(path=path, method="POST"),
            response_model=IdeogramGenerateResponse,
            data=Ideogram45Request(
                prompt=model["prompt"],
                quality=model["quality"],
                seed=model["seed"],
                size=size,
                magic_prompt=model["magic_prompt"],
                background=background,
            ),
        )
        image = await _ideogram_45_output(cls, response)
        return IO.NodeOutput(image, response.data[0].prompt or model["prompt"])


class IdeogramEditApi(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramEditApi",
            display_name="Ideogram Edit",
            search_aliases=["ideogram 4.6", "ideogram 4.5"],
            category="partner/image/Ideogram",
            description="Edits or combines up to 5 images guided by a text prompt using Ideogram 4.6 or 4.5. "
            "Re-renders the whole image and can change its size or aspect ratio; "
            "use Ideogram Precise Edit to keep untouched pixels unchanged.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option("ideogram-4.6", _ideogram_46_edit_inputs()),
                        IO.DynamicCombo.Option("ideogram-4.5", _ideogram_45_edit_inputs(with_size=True)),
                    ],
                    tooltip="Model to use.",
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
            price_badge=_ideogram_edit_price_badge(),
        )

    @classmethod
    async def execute(cls, model: dict):
        validate_string(model["prompt"], strip_whitespace=True, min_length=1, max_length=10000)
        images = _ideogram_45_images(model, check_first_aspect=True)
        is_46 = model["model"] == "ideogram-4.6"
        size = _ideogram_46_size(model) if is_46 else _ideogram_45_size(model)
        prompt = _resolve_image_refs(model["prompt"], len(images))
        refs = [
            ("images", (f"image_{i}.png", _ideogram_45_image_file(image), "image/png"))
            for i, image in enumerate(images[1:], start=2)
        ]
        if is_46:
            budget = IDEOGRAM_45_MAX_UPLOAD_BYTES - sum(f.getbuffer().nbytes for _, (_, f, _) in refs)
            image_file = _ideogram_45_full_size_file(_ideogram_46_fit(images[0]), budget)
        else:
            image_file = ("image_1.png", _ideogram_45_image_file(images[0]), "image/png")
        response = await sync_op(
            cls,
            ApiEndpoint(path=IDEOGRAM_46_GENERATE_PATH if is_46 else IDEOGRAM_45_GENERATE_PATH, method="POST"),
            response_model=IdeogramGenerateResponse,
            data=Ideogram45Request(
                prompt=prompt,
                quality=model["quality"],
                seed=model["seed"],
                size=size,
                background=model["background"] if is_46 else None,
            ),
            files=[("images", image_file), *refs],
            content_type="multipart/form-data",
        )
        return IO.NodeOutput(await _ideogram_45_output(cls, response))


class IdeogramPreciseEditApi(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramPreciseEditApi",
            display_name="Ideogram Precise Edit",
            search_aliases=["ideogram 4.6", "ideogram 4.5"],
            category="partner/image/Ideogram",
            description="Edits an image guided by a text prompt using Ideogram 4.6 or 4.5 precise editing: only what "
            "the prompt asks for changes, untouched pixels stay identical and the output keeps the size of image 1 "
            "(large images are scaled down first). Can also edit a single region, set by a mask or bounding boxes, "
            "and return the image at full size. Accepts up to 4 reference images (3 with a mask).",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option("ideogram-4.6", _ideogram_46_precise_edit_inputs()),
                        IO.DynamicCombo.Option(
                            "ideogram-4.5", _ideogram_45_edit_inputs(with_size=False) + _ideogram_45_context_window_inputs()
                        ),
                    ],
                    tooltip="Model to use.",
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
            price_badge=_ideogram_precise_edit_price_badge(),
        )

    @classmethod
    async def execute(cls, model: dict):
        validate_string(model["prompt"], strip_whitespace=True, min_length=1, max_length=10000)
        is_46 = model["model"] == "ideogram-4.6"
        context_window = model.get("context_window") or "none"
        if is_46:
            mask = model.get("mask")
            windowed = context_window == "custom" or (context_window == "auto" and mask is not None)
        else:
            mask = model.get("context_window_mask") if context_window == "auto" else None
            windowed = context_window != "none"
        images = _ideogram_45_images(model, check_first_aspect=not windowed)
        prompt = _resolve_image_refs(model["prompt"], len(images))
        image = images[0]
        height, width = image.shape[0], image.shape[1]
        if windowed and width * height > IDEOGRAM_45_MAX_SOURCE_PIXELS:
            raise ValueError(
                f"Image 1 is {width}x{height}; editing a region supports images up to "
                f"{IDEOGRAM_45_MAX_SOURCE_PIXELS} pixels (8192x8192)."
            )
        if context_window == "auto" and mask is None and not is_46:
            raise ValueError("context_window 'auto' requires context_window_mask marking the area to edit.")
        if mask is not None and len(images) > IDEOGRAM_45_MAX_IMAGES - 1:
            raise ValueError(
                f"With a mask, up to {IDEOGRAM_45_MAX_IMAGES - 2} reference images are supported; "
                f"got {len(images) - 1}."
            )
        if context_window == "custom":
            bboxes = model.get("context_window_bboxes")
            if bboxes is None:
                raise ValueError("context_window 'custom' requires a context_window_bboxes input with the region to edit.")
            if is_46:
                context_window = _ideogram_45_region(bboxes, width, height, IDEOGRAM_46_MAX_PIXELS, IDEOGRAM_46_MAX_SIDE)
            else:
                context_window = _ideogram_45_region(bboxes, width, height, IDEOGRAM_45_MAX_PIXELS, IDEOGRAM_45_MAX_SIDE)
        if is_46 and not windowed:
            image = _ideogram_46_fit(image)
        files = []
        if mask is not None:
            files.append(("mask", ("mask.png", _ideogram_45_mask_file(mask, image), "image/png")))
        files.extend(
            ("reference_images", (f"image_{i}.png", _ideogram_45_image_file(ref), "image/png"))
            for i, ref in enumerate(images[1:], start=2)
        )
        if is_46 or windowed:
            budget = IDEOGRAM_45_MAX_UPLOAD_BYTES - sum(f.getbuffer().nbytes for _, (_, f, _) in files)
            image_file = _ideogram_45_full_size_file(image, budget)
        else:
            image_file = ("image_1.png", _ideogram_45_image_file(image), "image/png")
        files.insert(0, ("image", image_file))
        if not is_46 and context_window == "none":
            context_window = None
        response = await sync_op(
            cls,
            ApiEndpoint(path=IDEOGRAM_46_PRECISE_EDIT_PATH if is_46 else IDEOGRAM_45_PRECISE_EDIT_PATH, method="POST"),
            response_model=IdeogramGenerateResponse,
            data=Ideogram45Request(
                prompt=prompt,
                quality=model["quality"],
                seed=model["seed"],
                context_window=context_window,
            ),
            files=files,
            content_type="multipart/form-data",
        )
        return IO.NodeOutput(await _ideogram_45_output(cls, response))


def _ideogram_vector_image_file(image: torch.Tensor) -> BytesIO:
    image = downscale_image_tensor_by_max_side(image.unsqueeze(0), max_side=IDEOGRAM_VECTOR_MAX_SIDE)
    return tensor_to_bytesio(image, total_pixels=None, mime_type="image/png")


async def _ideogram_vector_svgs(cls: type[IO.ComfyNode], generation_id: str) -> list[BytesIO]:
    response = await poll_op(
        cls,
        ApiEndpoint(path=f"/proxy/ideogram/v1/generations/{generation_id}"),
        response_model=IdeogramVectorGenerationResponse,
        status_extractor=lambda r: r.status,
    )
    urls = [item.url for item in response.data or [] if item.url]
    if not urls:
        raise Exception("No SVGs were generated in the response")
    return [await download_url_as_bytesio(url, cls=cls) for url in urls]


class IdeogramVectorGenerateApi(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramVectorGenerateApi",
            display_name="Ideogram Vector Generate SVG",
            category="partner/image/Ideogram",
            description="Generates an editable SVG from a text prompt, optionally guided by up to 5 images, "
            "using Ideogram Vector.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            model_id,
                            [
                                IO.Autogrow.Input(
                                    "images",
                                    template=IO.Autogrow.TemplateNames(
                                        IO.Image.Input("ref_image"),
                                        names=[f"ref_image_{i}" for i in range(1, IDEOGRAM_45_MAX_IMAGES + 1)],
                                        min=0,
                                    ),
                                    tooltip="Optional. Image 1 is the main source; images 2-5 are extra references. "
                                    "Refer to them in the prompt as @Image1, @Image2, ...; "
                                    "a batched input counts once per image.",
                                ),
                                IO.String.Input(
                                    "prompt",
                                    multiline=True,
                                    default="",
                                    tooltip="Description of the SVG. Supports @Image1-style references to the input images.",
                                ),
                                IO.Combo.Input(
                                    "aspect_ratio",
                                    options=IDEOGRAM_VECTOR_ASPECT_RATIOS,
                                    default="auto",
                                    tooltip="auto follows image 1, or the prompt when no image is connected.",
                                ),
                                _ideogram_45_quality_input(["low", "medium", "high"]),
                                _ideogram_45_seed_input(
                                    "Seed for generation. The same prompt, images, settings and seed give the same SVG."
                                ),
                            ],
                        )
                        for model_id in IDEOGRAM_VECTOR_MODELS
                    ],
                    tooltip="Model to use.",
                ),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.quality"], input_groups=["model.images"]),
                expr="""
                (
                  $q := $lookup(widgets, "model.quality");
                  $refs := $lookup(inputGroups, "model.images");
                  {"type": "usd", "usd": $q = "low" ? 0.1859 : $q = "high" ? ($refs > 0 ? 0.4576 : 0.286) : 0.2288}
                )
                """,
            ),
        )

    @classmethod
    async def execute(cls, model: dict):
        validate_string(model["prompt"], strip_whitespace=True, min_length=1, max_length=9500)
        images = _ideogram_45_images(model, check_first_aspect=True)
        prompt = _resolve_image_refs(model["prompt"], len(images))
        aspect_ratio = model["aspect_ratio"]
        response = await sync_op(
            cls,
            ApiEndpoint(path=IDEOGRAM_VECTOR_GENERATE_PATH, method="POST"),
            response_model=IdeogramVectorSubmitResponse,
            data=IdeogramVectorGenerateRequest(
                prompt=prompt,
                quality=model["quality"],
                seed=model["seed"],
                aspect_ratio=None if aspect_ratio == "auto" else aspect_ratio.replace(":", "x"),
            ),
            files=[
                ("images", (f"image_{i}.png", _ideogram_vector_image_file(image), "image/png"))
                for i, image in enumerate(images, start=1)
            ],
            content_type="multipart/form-data",
        )
        return IO.NodeOutput(SVG(await _ideogram_vector_svgs(cls, response.generation_id)))


class IdeogramVectorImageToSVGApi(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramVectorImageToSVGApi",
            display_name="Ideogram Vector Image to SVG",
            category="partner/image/Ideogram",
            description="Converts an image into an editable SVG using Ideogram Vector. "
            "Transparent areas of an image with alpha stay transparent.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            model_id,
                            [
                                IO.Image.Input("image"),
                                IO.Combo.Input(
                                    "mode",
                                    options=["simple", "default"],
                                    default="default",
                                    tooltip="simple traces fewer, larger shapes; "
                                    "default keeps finer detail.",
                                ),
                            ],
                        )
                        for model_id in IDEOGRAM_VECTOR_MODELS
                    ],
                    tooltip="Model to use.",
                ),
            ],
            outputs=[
                IO.SVG.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(),
                expr="""{"type":"usd","usd": 0.143}""",
            ),
        )

    @classmethod
    async def execute(cls, model: dict):
        svgs = []
        for image in model["image"]:
            response = await sync_op(
                cls,
                ApiEndpoint(path=IDEOGRAM_VECTOR_VECTORIZE_PATH, method="POST"),
                response_model=IdeogramVectorSubmitResponse,
                data=IdeogramVectorizeRequest(mode=model["mode"]),
                files=[("image", ("image.png", _ideogram_vector_image_file(image), "image/png"))],
                content_type="multipart/form-data",
            )
            svgs.extend(await _ideogram_vector_svgs(cls, response.generation_id))
        return IO.NodeOutput(SVG(svgs))


async def _ideogram_layer_images(cls: type[IO.ComfyNode], urls: list[str]) -> list[torch.Tensor]:
    semaphore = asyncio.Semaphore(8)

    async def fetch(url: str) -> torch.Tensor:
        async with semaphore:
            return await download_url_to_image_tensor(url, cls=cls)

    tasks = [asyncio.create_task(fetch(url)) for url in urls]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class IdeogramLayerizeApi(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="IdeogramLayerizeApi",
            display_name="Ideogram Layerize",
            search_aliases=["ideogram 4.6", "layer separation", "split layers", "decompose", "cutout"],
            category="partner/image/Ideogram",
            description="Splits a flat image into a background and separate transparent layers using Ideogram Layerize.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "ideogram-4.6",
                            [
                                IO.Image.Input(
                                    "image",
                                    tooltip="The image to split. Transparency is ignored.",
                                ),
                                IO.String.Input(
                                    "prompt",
                                    multiline=True,
                                    default="",
                                    tooltip="What to separate; leave empty to separate everything. "
                                    "Add 'at most 10 layers' to limit the layer count and the price. "
                                    "Asking only for something that is not in the image fails.",
                                ),
                                IO.Combo.Input(
                                    "resolution",
                                    options=["auto", "1K", "2K"],
                                    default="auto",
                                    tooltip="'auto' keeps the input size, but scales small images up to about "
                                    "1 megapixel and large ones down to 2048 pixels on the long side.",
                                ),
                                _ideogram_45_seed_input(
                                    "Seed controls whether the node should re-run; "
                                    "results are non-deterministic regardless of seed."
                                ),
                            ],
                        ),
                    ],
                    tooltip="Model to use.",
                ),
            ],
            outputs=[
                IO.Image.Output(
                    display_name="background",
                    tooltip="The image with all separated objects removed.",
                ),
                IO.Image.Output(
                    display_name="layers",
                    is_output_list=True,
                    tooltip="Transparent layers from bottom to top, each cropped to its own size.",
                ),
                IO.Layers.Output(
                    display_name="layer_stack",
                    tooltip="The background and all layers at their original positions, for Create Layered Image.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(),
                expr="""{"type":"usd","usd": 0.0429,"format":{"suffix":" x layers/Run","approximate":true}}""",
            ),
        )

    @classmethod
    async def execute(cls, model: dict):
        image = model["image"]
        if get_number_of_images(image) != 1:
            raise ValueError("Only a single input image is supported.")
        validate_string(model["prompt"], max_length=2048)
        response = await sync_op(
            cls,
            ApiEndpoint(path=IDEOGRAM_46_LAYERIZE_PATH, method="POST"),
            response_model=IdeogramLayerizeResponse,
            data=IdeogramLayerizeRequest(
                prompt=model["prompt"].strip() or None,
                resolution_tier=model["resolution"].lower(),
            ),
            files=[("image", ("image.png", tensor_to_bytesio(image[..., :3]), "image/png"))],
            content_type="multipart/form-data",
            wait_label="Separating layers",
        )
        if response.error:
            raise Exception(
                f"Ideogram could not separate this image: {response.error}. "
                "Very detailed images can fail; add 'at most 30 layers' to the prompt and try again."
            )
        result = response.data[0] if response.data else None
        if result and result.is_image_safe is False:
            raise Exception(
                "The result was blocked by Ideogram's content safety filter. Adjust the prompt or image and try again."
            )
        if not result or not result.document or len(result.document.layers) < 2:
            raise Exception("Ideogram found nothing to separate. Try a different prompt or image.")
        document = result.document
        background, *layers = await _ideogram_layer_images(cls, [layer.image.url for layer in document.layers])
        stack = [{"image": background, "type": "raster", "x": 0, "y": 0, "z_index": 0, "name": "background"}]
        for i, (layer, layer_image) in enumerate(zip(document.layers[1:], layers), start=1):
            stack.append(
                {
                    "image": layer_image,
                    "type": "raster",
                    "x": round(layer.box.x),
                    "y": round(layer.box.y),
                    "z_index": i,
                    "name": f"layer {i}",
                }
            )
        layer_stack = {"version": 1, "canvas": (document.canvas.width, document.canvas.height), "layers": stack}
        return IO.NodeOutput(background, layers, layer_stack)


class IdeogramExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            IdeogramV3,
            IdeogramV4,
            IdeogramPImage,
            IdeogramTextToImageApi,
            IdeogramEditApi,
            IdeogramPreciseEditApi,
            IdeogramVectorGenerateApi,
            IdeogramVectorImageToSVGApi,
            IdeogramLayerizeApi,
        ]


async def comfy_entrypoint() -> IdeogramExtension:
    return IdeogramExtension()
