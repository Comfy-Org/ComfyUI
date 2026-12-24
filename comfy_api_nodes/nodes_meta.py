import base64
import re
import uuid
from io import BytesIO

import torch
from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input, Types
from comfy_api_nodes.apis.meta import (
    MuseImageEditRequest,
    MuseImageInput,
    MuseImageRequest,
    MuseImageResponse,
    MuseImageToolEnablement,
    MuseVideoAudioReference,
    MuseVideoImageReference,
    MuseVideoRequest,
    MuseVideoResponse,
    MuseVideoVideoReference,
)
from comfy_api_nodes.util import (
    ApiEndpoint,
    bytesio_to_image_tensor,
    download_url_to_image_tensor,
    download_url_to_video_output,
    get_number_of_images,
    pad_images_to_common_channels,
    poll_op,
    sync_op,
    upload_audio_to_comfyapi,
    upload_file_to_comfyapi,
    upload_images_to_comfyapi,
    validate_string,
)

GENERATIONS_PATH = "/proxy/meta/v1/images/generations"
EDITS_PATH = "/proxy/meta/v1/images/edits"
MUSE_IMAGE_V1 = "muse-image-1.0"
MUSE_IMAGE_MODELS = [MUSE_IMAGE_V1, "muse-image-2.0"]
MAX_INPUT_IMAGES = 10
ASPECT_RATIOS = ["auto", "1:1", "3:2", "2:3", "4:3", "3:4", "5:4", "4:5", "16:9", "9:16", "21:9", "9:21", "2:1", "1:2"]
REASONING_STRENGTHS = ["high", "low"]
VIDEO_PATH = "/proxy/meta/v1/videos"
MUSE_VIDEO_MODEL = "muse-video-2.0"
VIDEO_RATIOS = ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"]
MAX_REFERENCE_IMAGES = 20
MAX_REFERENCE_VIDEOS = 5
MAX_REFERENCE_AUDIOS = 5
INPUT_VIDEO_SIZES = [(1280, 720), (720, 1280), (960, 720), (720, 960), (720, 720), (1680, 720)]
MIN_INPUT_VIDEO_SECONDS = 4
MAX_INPUT_VIDEO_SECONDS = 30
MAX_INPUT_VIDEO_BYTES = 50 * 1024 * 1024

_IMAGE_REF_RE = re.compile(r"@image(?P<idx>\d*)(?!\w)", re.IGNORECASE | re.ASCII)


def _resolve_image_refs(prompt: str, total_images: int) -> str:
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
        parts.append(f"image {idx}")
        pos = match.end()
        prev_end = match.end()
    parts.append(prompt[pos:])
    return "".join(parts)


def _size(model_id: str, aspect_ratio: str) -> str | None:
    if aspect_ratio == "auto":
        return None
    if model_id == MUSE_IMAGE_V1:
        return aspect_ratio.replace(":", "x")
    w, h = (int(v) for v in aspect_ratio.split(":"))
    scale = (2_500_000 / (w * h)) ** 0.5
    return f"{round(w * scale / 16) * 16}x{round(h * scale / 16) * 16}"


async def _decode_images(cls: type[IO.ComfyNode], response: MuseImageResponse) -> torch.Tensor:
    images = []
    for item in response.data:
        if item.b64_json:
            images.append(bytesio_to_image_tensor(BytesIO(base64.b64decode(item.b64_json))))
        elif item.url:
            images.append(await download_url_to_image_tensor(item.url, cls=cls))
    if not images:
        raise Exception("The response contains no images.")
    return torch.cat(pad_images_to_common_channels(images))


def _reasoning_strength_input() -> IO.Combo.Input:
    return IO.Combo.Input(
        "reasoning_strength",
        options=REASONING_STRENGTHS,
        tooltip="How much the model thinks, plans and self-refines before rendering.",
    )


def _t2i_model_option(model_id: str) -> IO.DynamicCombo.Option:
    return IO.DynamicCombo.Option(
        model_id,
        [
            IO.String.Input(
                "prompt",
                multiline=True,
                default="",
                tooltip="Prompt describing the image. The model reasons about the prompt, and may use "
                "its built-in web and image search, before rendering.",
            ),
            IO.Combo.Input(
                "aspect_ratio",
                options=ASPECT_RATIOS,
                tooltip="Aspect ratio of the output. Images are rendered at about 2.5 megapixels; "
                "'auto' lets the model choose from the prompt.",
            ),
            _reasoning_strength_input(),
            *(_tool_toggle_inputs() if model_id == MUSE_IMAGE_V1 else []),
            _seed_input(),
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
                    names=[f"image_{i}" for i in range(1, MAX_INPUT_IMAGES + 1)],
                    min=1,
                ),
                tooltip=f"1-{MAX_INPUT_IMAGES} reference images to edit or combine. Refer to them in the prompt "
                "as @Image1, @Image2, ..., numbered in input order; a batched input counts once per image.",
            ),
            IO.String.Input(
                "prompt",
                multiline=True,
                default="",
                tooltip="Editing instructions. Supports @Image1-style references to the input images.",
            ),
            IO.Combo.Input(
                "aspect_ratio",
                options=ASPECT_RATIOS,
                tooltip="Aspect ratio of the output. Images are rendered at about 2.5 megapixels; "
                "'auto' keeps the aspect ratio of the input.",
            ),
            _reasoning_strength_input(),
            *(_tool_toggle_inputs() if model_id == MUSE_IMAGE_V1 else []),
            _seed_input(),
        ],
    )


def _tool_toggle_inputs() -> list[IO.Boolean.Input]:
    return [
        IO.Boolean.Input(
            "enable_web_search",
            default=True,
            advanced=True,
            tooltip="Lets the model search the web for facts and live information while planning the image.",
        ),
        IO.Boolean.Input(
            "enable_image_search",
            default=True,
            advanced=True,
            tooltip="Lets the model search for reference images while planning the image.",
        ),
        IO.Boolean.Input(
            "enable_shell",
            default=True,
            advanced=True,
            tooltip="Lets the model run code while planning, for precise layouts, charts and diagrams; "
            "when off, quantities and alignment are approximated.",
        ),
    ]


def _tool_enablement(model: dict) -> MuseImageToolEnablement | None:
    if model["model"] != MUSE_IMAGE_V1 or (model["enable_web_search"] and model["enable_image_search"] and model["enable_shell"]):
        return None
    return MuseImageToolEnablement(
        enable_image_search=model["enable_image_search"],
        enable_web_search=model["enable_web_search"],
        enable_shell=model["enable_shell"],
    )


def _seed_input() -> IO.Int.Input:
    return IO.Int.Input(
        "seed",
        default=42,
        min=0,
        max=2147483647,
        step=1,
        display_mode=IO.NumberDisplay.number,
        control_after_generate=True,
        tooltip="Seed to determine if node should re-run; the API has no seed, "
        "so actual results are nondeterministic regardless of this value.",
    )


def _price_badge() -> IO.PriceBadge:
    return IO.PriceBadge(expr="""{"type":"usd","usd":0.0143}""")


class MetaMuseImageTextToImageApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MetaMuseImageTextToImageApi",
            display_name="Meta Muse Image Text to Image",
            category="partner/image/Meta",
            description="Generates images from a text prompt using Meta's Muse Image model, "
            "which reasons about the prompt before rendering.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[_t2i_model_option(model_id) for model_id in MUSE_IMAGE_MODELS],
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
            price_badge=_price_badge(),
        )

    @classmethod
    async def execute(cls, model: dict):
        validate_string(model["prompt"], min_length=1)
        response = await sync_op(
            cls,
            ApiEndpoint(path=GENERATIONS_PATH, method="POST"),
            response_model=MuseImageResponse,
            asset_urls=True,
            data=MuseImageRequest(
                model=model["model"],
                prompt=model["prompt"],
                size=_size(model["model"], model["aspect_ratio"]),
                reasoning_strength=model["reasoning_strength"],
                tool_enablement=_tool_enablement(model),
            ),
        )
        return IO.NodeOutput(await _decode_images(cls, response))


class MetaMuseImageEditApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MetaMuseImageEditApi",
            display_name="Meta Muse Image Edit",
            category="partner/image/Meta",
            description=f"Edits or combines up to {MAX_INPUT_IMAGES} reference images guided by a text prompt "
            "using Meta's Muse Image model.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[_edit_model_option(model_id) for model_id in MUSE_IMAGE_MODELS],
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
            price_badge=_price_badge(),
        )

    @classmethod
    async def execute(cls, model: dict):
        validate_string(model["prompt"], min_length=1)
        reference_images = [image for key in model["images"] for image in model["images"][key]]
        if len(reference_images) > MAX_INPUT_IMAGES:
            raise ValueError(
                f"A maximum of {MAX_INPUT_IMAGES} reference images is supported; got {len(reference_images)} "
                f"(a batched input counts once per image)."
            )
        prompt = _resolve_image_refs(model["prompt"], len(reference_images))
        urls = await upload_images_to_comfyapi(
            cls,
            [image[..., :3] for image in reference_images],
            max_images=MAX_INPUT_IMAGES,
            mime_type="image/png",
            wait_label="Uploading reference images",
        )
        response = await sync_op(
            cls,
            ApiEndpoint(path=EDITS_PATH, method="POST"),
            response_model=MuseImageResponse,
            asset_urls=True,
            data=MuseImageEditRequest(
                model=model["model"],
                prompt=prompt,
                size=_size(model["model"], model["aspect_ratio"]),
                reasoning_strength=model["reasoning_strength"],
                tool_enablement=_tool_enablement(model),
                images=[MuseImageInput(image_url=url) for url in urls],
            ),
        )
        return IO.NodeOutput(await _decode_images(cls, response))


def _video_inputs(*, with_videos: bool) -> list:
    inputs = []
    if with_videos:
        inputs.append(
            IO.Autogrow.Input(
                "reference_videos",
                template=IO.Autogrow.TemplateNames(
                    IO.Video.Input("video"),
                    names=[f"video_{i}" for i in range(1, MAX_REFERENCE_VIDEOS + 1)],
                    min=1,
                ),
                tooltip=f"1-{MAX_REFERENCE_VIDEOS} videos to edit or follow. Name the one to act on as @Video1, "
                "@Video2, ...; videos the prompt does not name are all used in order. "
                "Billed per second of input video.",
            )
        )
    inputs += [
        IO.Autogrow.Input(
            "reference_images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, MAX_REFERENCE_IMAGES + 1)],
                min=0,
            ),
            tooltip=f"Up to {MAX_REFERENCE_IMAGES} reference images. A single image is used as the first frame.",
        ),
        IO.Autogrow.Input(
            "reference_audios",
            template=IO.Autogrow.TemplateNames(
                IO.Audio.Input("audio"),
                names=[f"audio_{i}" for i in range(1, MAX_REFERENCE_AUDIOS + 1)],
                min=0,
            ),
            tooltip=f"Up to {MAX_REFERENCE_AUDIOS} reference audio clips.",
        ),
        IO.String.Input(
            "prompt",
            multiline=True,
            default="",
            tooltip="Describes the video. Refer to connected inputs as @Image1, @Video1, @Audio1, ..., "
            "numbered in input order.",
        ),
        IO.Combo.Input("ratio", options=VIDEO_RATIOS),
        IO.Int.Input(
            "duration",
            default=10,
            min=4,
            max=30,
            step=1,
            display_mode=IO.NumberDisplay.number,
            tooltip="Length of the output video in seconds.",
        ),
    ]
    return inputs


def _video_price_badge(*, input_video: bool) -> IO.PriceBadge:
    if input_video:
        return IO.PriceBadge(
            depends_on=IO.PriceBadgeDepends(widgets=["model.duration"]),
            expr="""
            (
              $dur := $lookup(widgets, "model.duration");
              {"type":"usd","usd": 0.1144 * $dur, "format":{"approximate":true,"suffix":" + 0.1144/s of input video"}}
            )
            """,
        )
    return IO.PriceBadge(
        depends_on=IO.PriceBadgeDepends(widgets=["model.duration"]),
        expr="""
        (
          $dur := $lookup(widgets, "model.duration");
          {"type":"usd","usd": 0.1144 * $dur}
        )
        """,
    )


def _encode_input_videos(videos: list[Input.Video]) -> list[BytesIO]:
    encoded = []
    total_duration = 0.0
    for video in videos:
        width, height = video.get_dimensions()
        if (width, height) not in INPUT_VIDEO_SIZES:
            sizes = ", ".join(f"{w}x{h}" for w, h in INPUT_VIDEO_SIZES)
            raise ValueError(f"Input video is {width}x{height}; it must be one of {sizes}.")
        if video.get_frame_rate() != 24:
            raise ValueError(f"Input video runs at {float(video.get_frame_rate()):.3f} fps; it must be exactly 24 fps.")
        duration = video.get_duration()
        if duration < MIN_INPUT_VIDEO_SECONDS:
            raise ValueError(f"Input video is {duration:.1f}s; each must be at least {MIN_INPUT_VIDEO_SECONDS}s.")
        data = BytesIO()
        video.save_to(data, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
        size = data.getbuffer().nbytes
        if size > MAX_INPUT_VIDEO_BYTES:
            raise ValueError(f"Input video is {size / 1024 / 1024:.1f} MB when encoded; each must be at most 50 MB.")
        total_duration += duration
        encoded.append(data)
    if total_duration > MAX_INPUT_VIDEO_SECONDS + 0.0001:
        raise ValueError(f"Input videos total {total_duration:.1f}s; together they must be at most {MAX_INPUT_VIDEO_SECONDS}s.")
    return encoded


async def _upload_input_video(cls: type[IO.ComfyNode], data: BytesIO) -> str:
    data.seek(0)
    return await upload_file_to_comfyapi(cls, data, f"{uuid.uuid4()}.mp4", "video/mp4")


async def _upload_references(cls: type[IO.ComfyNode], model: dict) -> dict:
    images = list(model["reference_images"].values())
    audios = list(model["reference_audios"].values())
    if sum(get_number_of_images(image) for image in images) > MAX_REFERENCE_IMAGES:
        raise ValueError(f"A maximum of {MAX_REFERENCE_IMAGES} reference images is supported (a batched input counts once per image).")
    videos = _encode_input_videos(list(model.get("reference_videos", {}).values()))
    image_urls = (
        await upload_images_to_comfyapi(
            cls,
            images,
            max_images=MAX_REFERENCE_IMAGES,
            mime_type="image/png",
            wait_label="Uploading reference images",
        )
        if images
        else []
    )
    audio_urls = [
        await upload_audio_to_comfyapi(
            cls, audio, container_format="mp3", codec_name="libmp3lame", mime_type="audio/mpeg"
        )
        for audio in audios
    ]
    video_urls = [await _upload_input_video(cls, video) for video in videos]
    return {
        "reference_images": [MuseVideoImageReference(image_url=u) for u in image_urls] or None,
        "reference_audios": [MuseVideoAudioReference(audio_url=u) for u in audio_urls] or None,
        "reference_videos": [MuseVideoVideoReference(video_url=u) for u in video_urls] or None,
    }


async def _run_video(cls: type[IO.ComfyNode], model: dict, **references) -> IO.NodeOutput:
    validate_string(model["prompt"], min_length=1)
    initial = await sync_op(
        cls,
        ApiEndpoint(path=VIDEO_PATH, method="POST"),
        response_model=MuseVideoResponse,
        data=MuseVideoRequest(
            model=model["model"],
            prompt=model["prompt"],
            duration=model["duration"],
            ratio=model["ratio"],
            **references,
        ),
    )
    response = await poll_op(
        cls,
        ApiEndpoint(path=f"{VIDEO_PATH}/{initial.id}"),
        response_model=MuseVideoResponse,
        status_extractor=lambda r: r.status,
    )
    if not response.url:
        raise ValueError("The video finished without a download URL. Run the node again.")
    return IO.NodeOutput(await download_url_to_video_output(response.url))


def _video_node_schema(node_id: str, display_name: str, description: str, inputs: list, input_video: bool):
    return IO.Schema(
        node_id=node_id,
        display_name=display_name,
        category="partner/video/Meta",
        description=description,
        inputs=[
            IO.DynamicCombo.Input(
                "model",
                options=[IO.DynamicCombo.Option(MUSE_VIDEO_MODEL, [*inputs, _seed_input()])],
                tooltip="Model to use.",
            ),
        ],
        outputs=[IO.Video.Output()],
        hidden=[
            IO.Hidden.auth_token_comfy_org,
            IO.Hidden.api_key_comfy_org,
            IO.Hidden.unique_id,
        ],
        is_api_node=True,
        price_badge=_video_price_badge(input_video=input_video),
    )


class MetaMuseVideoApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _video_node_schema(
            "MetaMuseVideoApi",
            "Meta Muse Video",
            "Generates a video with audio from a text prompt, optionally guided by reference images and audio, "
            "using Meta's Muse Video model.",
            _video_inputs(with_videos=False),
            input_video=False,
        )

    @classmethod
    async def execute(cls, model: dict):
        return await _run_video(cls, model, **await _upload_references(cls, model))


class MetaMuseVideoEditApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return _video_node_schema(
            "MetaMuseVideoEditApi",
            "Meta Muse Video Edit",
            "Edits or follows existing videos guided by a text prompt using Meta's Muse Video model.",
            _video_inputs(with_videos=True),
            input_video=True,
        )

    @classmethod
    async def execute(cls, model: dict):
        return await _run_video(cls, model, **await _upload_references(cls, model))


class MetaMuseVideoExtendApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        inputs = [
            IO.Video.Input("video", tooltip="Video to extend. Billed per second of input video."),
            IO.String.Input(
                "prompt",
                multiline=True,
                default="",
                tooltip="Describes how the video continues.",
            ),
            IO.Combo.Input("ratio", options=VIDEO_RATIOS),
            IO.Int.Input(
                "duration",
                default=10,
                min=4,
                max=30,
                step=1,
                display_mode=IO.NumberDisplay.number,
                tooltip="Length of the added video in seconds.",
            ),
        ]
        return _video_node_schema(
            "MetaMuseVideoExtendApi",
            "Meta Muse Video Extend",
            "Extends an existing video guided by a text prompt using Meta's Muse Video model.",
            inputs,
            input_video=True,
        )

    @classmethod
    async def execute(cls, model: dict):
        video_url = await _upload_input_video(cls, _encode_input_videos([model["video"]])[0])
        return await _run_video(cls, model, previous_video=MuseVideoVideoReference(video_url=video_url))


class MetaApiExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            MetaMuseImageTextToImageApi,
            MetaMuseImageEditApi,
            MetaMuseVideoApi,
            MetaMuseVideoEditApi,
            MetaMuseVideoExtendApi,
        ]


async def comfy_entrypoint() -> MetaApiExtension:
    return MetaApiExtension()
