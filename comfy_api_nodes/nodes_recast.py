import re

from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input
from comfy_api_nodes.apis.recast import RecastProRequest, RecastProResult
from comfy_api_nodes.util import (
    download_url_to_video_output,
    router_op,
    upload_images_to_comfyapi,
    upload_video_to_comfyapi,
    validate_image_aspect_ratio,
    validate_image_dimensions,
    validate_string,
    validate_video_dimensions,
    validate_video_duration,
)


class RecastProNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="RecastProNode",
            display_name="Recast Pro",
            category="partner/video/fal",
            description="Replace one or two people or animals in a video with the ones in your photos, keeping the "
            "motion, camera, cuts and sound of the video.",
            inputs=[
                IO.Video.Input("video", tooltip="Source video, 5 to 45 seconds long, at least 256x256."),
                IO.Autogrow.Input(
                    "reference_images",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("reference_image"),
                        names=[f"image_{i}" for i in range(1, 11)],
                        min=1,
                    ),
                    tooltip="1 to 10 photos of the new person or animal, or of the two new ones, at least 256x256 "
                    "with an aspect ratio from 0.4 to 2.5. Without a prompt, all photos must show the same one.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Optional: who becomes whom. Refer to the photos as @Image1, @Image2, ..., e.g. "
                    "'Replace the man on the left with @Image1, and the woman with @Image2.' Name every photo or "
                    "none. At most two people or animals.",
                ),
                IO.Boolean.Input(
                    "keep_original_outfit",
                    default=False,
                    tooltip="On: the new people always keep the clothes of the people they replace. Off: they keep "
                    "them too unless the prompt asks for the outfit of the photos.",
                ),
                IO.Combo.Input("resolution", options=["480p", "720p", "1080p"], default="720p"),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Seed controls whether the node should re-run; "
                    "results are non-deterministic regardless of seed.",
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
                depends_on=IO.PriceBadgeDepends(widgets=["resolution"]),
                expr="""
                (
                  $rate := {"480p": 0.1716, "720p": 0.3432, "1080p": 0.6864};
                  {"type": "usd", "usd": $lookup($rate, widgets.resolution), "format": {"suffix": "/second"}}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        video: Input.Video,
        reference_images: dict,
        prompt: str,
        keep_original_outfit: bool,
        resolution: str,
        seed: int,
    ) -> IO.NodeOutput:
        validate_video_duration(video, min_duration=5, max_duration=45)
        validate_video_dimensions(video, min_width=256, min_height=256)
        for image in reference_images.values():
            validate_image_dimensions(image, min_width=256, min_height=256)
            validate_image_aspect_ratio(image, (2, 5), (5, 2), strict=False)
        validate_string(prompt, max_length=20000)
        tags = {int(n) for n in re.findall(r"@image ?(\d+)", prompt, re.IGNORECASE | re.ASCII)}
        if tags:
            count = len(reference_images)
            if max(tags) > count:
                raise ValueError(f"The prompt names @Image{max(tags)}, but only {count} photo(s) are connected.")
            missing = [i for i in range(1, count + 1) if i not in tags]
            if missing:
                raise ValueError(f"The prompt names some photos but not @Image{missing[0]}. Name every photo, or none.")
        video_url = await upload_video_to_comfyapi(cls, video, wait_label="Uploading video")
        reference_image_urls = [
            (await upload_images_to_comfyapi(cls, image, max_images=1, wait_label=f"Uploading image {i}"))[0]
            for i, image in enumerate(reference_images.values(), 1)
        ]
        result = await router_op(
            cls,
            "fal/recast-pro",
            response_model=RecastProResult,
            data=RecastProRequest(
                video_url=video_url,
                reference_image_urls=reference_image_urls,
                prompt=prompt.strip() or None,
                keep_original_outfit=keep_original_outfit,
                resolution=resolution,
            ),
        )
        return IO.NodeOutput(await download_url_to_video_output(result.video.url))


class RecastExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [RecastProNode]


async def comfy_entrypoint() -> RecastExtension:
    return RecastExtension()
