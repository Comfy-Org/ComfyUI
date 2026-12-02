import uuid
from io import BytesIO

import av
import torch
from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input, Types
from comfy_api_nodes.apis.viggle import ViggleRenderRequest, ViggleVideo
from comfy_api_nodes.util import (
    download_url_as_bytesio,
    download_url_to_video_output,
    get_number_of_images,
    router_op,
    upload_file_to_comfyapi,
    upload_image_to_comfyapi,
    validate_video_duration,
)

SEED_TOOLTIP = "Seed controls whether the node should re-run; results are non-deterministic regardless of seed."


def _remix_inputs(max_duration: int) -> list[IO.Input]:
    return [
        IO.Image.Input(
            "image",
            tooltip="The character that replaces the main person in the video. One image.",
        ),
        IO.Video.Input(
            "video",
            tooltip="The motion source. Only the main (front, center) person is replaced; others stay. "
            f"0.5-{max_duration} s, up to 100 MB.",
        ),
        IO.Combo.Input(
            "model",
            options=["V3", "V4"],
            default="V4",
            tooltip="V4 keeps the character's proportions and details; "
            "V3 slims the character toward human proportions.",
        ),
    ]


async def _render(
    cls: type[IO.ComfyNode],
    image: Input.Image,
    video: Input.Video,
    model: str,
    max_duration: int,
    background_mode: str,
    bg_color: str | None,
) -> ViggleVideo:
    if get_number_of_images(image) != 1:
        raise ValueError("Exactly one character image is required; got a batch. Pick one image first.")
    validate_video_duration(video, min_duration=0.5, max_duration=max_duration)
    width, height = video.get_dimensions()
    if width % 2 or height % 2:
        video = video.as_cropped(0, 0, width - width % 2, height - height % 2)
    video_file = BytesIO()
    video.save_to(video_file, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    size = video_file.getbuffer().nbytes
    if size > 100 * 1024 * 1024:
        raise ValueError(
            f"The video is {size / 2**20:.0f} MB after conversion to MP4 (H.264); the limit is 100 MB. "
            "Use a shorter or lower-resolution clip."
        )
    return await router_op(
        cls,
        "viggle/video-remix",
        response_model=ViggleVideo,
        data=ViggleRenderRequest(
            image_url=await upload_image_to_comfyapi(cls, image),
            motion_video_url=await upload_file_to_comfyapi(cls, video_file, f"{uuid.uuid4()}.mp4", "video/mp4"),
            model=model,
            background_mode=background_mode,
            bg_color=bg_color,
        ),
    )


class ViggleVideoRemixNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="ViggleVideoRemixNode",
            display_name="Viggle Video Remix",
            category="partner/video/Viggle",
            description="Replace the main person in a video with a character from an image, keeping the "
            "video's motion, using Viggle. Cost scales with output duration.",
            inputs=[
                *_remix_inputs(max_duration=90),
                IO.DynamicCombo.Input(
                    "background",
                    options=[
                        IO.DynamicCombo.Option("original", []),
                        IO.DynamicCombo.Option("solid", [IO.Color.Input("color", default="#00b140")]),
                    ],
                    tooltip="original keeps the video's scene; solid paints a flat color behind the character.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip=SEED_TOOLTIP,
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
                expr="""{"type":"usd","usd":0.0143,"format":{"suffix":"/second"}}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        image: Input.Image,
        video: Input.Video,
        model: str,
        background: dict,
        seed: int,
    ) -> IO.NodeOutput:
        bg_color = None
        if background["background"] == "solid":
            h = background["color"].lstrip("#")
            bg_color = f"{int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)}"
        render = await _render(
            cls, image, video, model, max_duration=90, background_mode=background["background"], bg_color=bg_color
        )
        return IO.NodeOutput(await download_url_to_video_output(render.video_url))


class ViggleVideoRemixTransparentNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="ViggleVideoRemixTransparentNode",
            display_name="Viggle Video Remix (Transparent)",
            category="partner/video/Viggle",
            description="Replace the main person in a video with a character from an image using Viggle, and "
            "return the frames plus a mask of the character. Use Join Image with Alpha and Save WEBM to write "
            "a transparent video. Cost scales with output duration.",
            inputs=[
                *_remix_inputs(max_duration=60),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip=SEED_TOOLTIP,
                ),
            ],
            outputs=[
                IO.Image.Output("images", tooltip="Frames at 25 fps."),
                IO.Mask.Output(
                    "mask",
                    tooltip="1 where the background is. Use Join Image with Alpha and Save WEBM for a "
                    "transparent video; add Invert Mask before Image Composite Masked.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                expr="""{"type":"usd","usd":0.0143,"format":{"suffix":"/second"}}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        image: Input.Image,
        video: Input.Video,
        model: str,
        seed: int,
    ) -> IO.NodeOutput:
        render = await _render(cls, image, video, model, max_duration=60, background_mode="transparent", bg_color=None)
        images = (await download_url_to_video_output(render.video_url)).get_components().images
        with av.open(await download_url_as_bytesio(render.alpha_url)) as container:
            frames = [torch.from_numpy(frame.to_ndarray(format="gray")) for frame in container.decode(video=0)]
        return IO.NodeOutput(images, (255 - torch.stack(frames)).float().div_(255))


class ViggleExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            ViggleVideoRemixNode,
            ViggleVideoRemixTransparentNode,
        ]


async def comfy_entrypoint() -> ViggleExtension:
    return ViggleExtension()
