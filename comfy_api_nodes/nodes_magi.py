import uuid
from io import BytesIO

import av
import torch
from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input, InputImpl, Types
from comfy_api_nodes.apis.magi import (
    Magi2ImageToVideoRequest,
    Magi2ReferenceToVideoRequest,
    Magi2TextToVideoRequest,
    SandbaseRunResponse,
)
from comfy_api_nodes.util import (
    download_url_to_video_output,
    downscale_video_to_max_pixels,
    get_number_of_images,
    router_op,
    upload_audio_to_comfyapi,
    upload_file_to_comfyapi,
    upload_image_to_comfyapi,
    upload_images_to_comfyapi,
    validate_string,
)

ASPECT_RATIOS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "21:9": 21 / 9}
MIN_REFERENCE_SECONDS = 2.0
MAX_REFERENCE_SECONDS = 30.0
MAX_REFERENCE_VIDEO_BYTES = 200_000_000

CLIP_TOOLTIP = (
    "Clips longer than 30 s are trimmed to their first 30 s, and each type is trimmed to 30 s in total. "
    "Audio shorter than 2 s is padded with silence; video must be at least 2 s."
)

PRICE_BADGE = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(widgets=["duration"]),
    expr="""{"type":"usd","usd": 0.1144 * widgets.duration}""",
)


MAGI25_PRICE_BADGE = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(widgets=["model", "model.duration"]),
    expr="""{"type":"usd","usd": 0.1144 * $lookup(widgets, "model.duration")}""",
)


def _prompt_input(tooltip: str | None) -> IO.String.Input:
    return IO.String.Input("prompt", multiline=True, default="", tooltip=tooltip)


def _settings_inputs(aspect_ratios: list[str], aspect_default: str, aspect_tooltip: str | None) -> list:
    return [
        IO.Int.Input("duration", default=5, min=4, max=30, step=1, display_mode=IO.NumberDisplay.number),
        IO.Combo.Input("aspect_ratio", options=aspect_ratios, default=aspect_default, tooltip=aspect_tooltip),
        IO.Combo.Input("resolution", options=["1080p"]),
        IO.Boolean.Input("generate_audio", default=True),
        IO.Int.Input(
            "seed",
            default=42,
            min=0,
            max=4294967295,
            control_after_generate=True,
            tooltip="Changing the seed re-runs the node; results vary even with the same seed.",
        ),
    ]


def _validate_prompt(prompt: str) -> None:
    if not prompt.strip():
        raise ValueError("Prompt is required.")


def _closest_aspect_ratio(image: Input.Image) -> str:
    ratio = image.shape[2] / image.shape[1]
    return min(ASPECT_RATIOS, key=lambda k: abs(ASPECT_RATIOS[k] - ratio))


def _crop_to_aspect_ratio(image: Input.Image, aspect_ratio: str) -> Input.Image:
    ratio = ASPECT_RATIOS[aspect_ratio]
    height, width = image.shape[1:3]
    crop_width, crop_height = min(width, round(height * ratio)), min(height, round(width / ratio))
    x, y = (width - crop_width) // 2, (height - crop_height) // 2
    return image[:, y : y + crop_height, x : x + crop_width]


def _fit_durations(durations: list[float], max_seconds: float = MAX_REFERENCE_SECONDS) -> list[float]:
    fitted = [min(d, max_seconds) for d in durations]
    excess = sum(fitted) - max_seconds
    for i in reversed(range(len(fitted))):
        if excess <= 0:
            break
        cut = min(excess, fitted[i] - MIN_REFERENCE_SECONDS)
        fitted[i] -= cut
        excess -= cut
    return fitted


def _fit_reference_videos(videos: list[Input.Video]) -> list[Input.Video]:
    durations = []
    for i, video in enumerate(videos, 1):
        seconds = min(video.get_duration(), video.get_frame_count() / float(video.get_frame_rate()))
        if seconds < MIN_REFERENCE_SECONDS:
            raise ValueError(f"Reference video {i} is {seconds:.2f} s; it must be at least 2 s.")
        durations.append(seconds)
    return [
        video.as_trimmed(start_time=0, duration=fitted) if fitted < seconds else video
        for video, seconds, fitted in zip(videos, durations, _fit_durations(durations))
    ]


def _fit_reference_audios(audios: list[Input.Audio]) -> list[Input.Audio]:
    result = []
    durations = []
    for audio in audios:
        waveform, sample_rate = audio["waveform"], audio["sample_rate"]
        min_samples = int(MIN_REFERENCE_SECONDS * sample_rate)
        if waveform.shape[-1] < min_samples:
            waveform = torch.nn.functional.pad(waveform, (0, min_samples - waveform.shape[-1]))
        result.append({"waveform": waveform, "sample_rate": sample_rate})
        durations.append(waveform.shape[-1] / sample_rate)
    # Below 32 kHz the MP3 encoder makes a clip up to 66 ms longer, and the provider counts that.
    max_seconds = MAX_REFERENCE_SECONDS - 0.07 * sum(a["sample_rate"] < 32000 for a in result)
    for audio, fitted in zip(result, _fit_durations(durations, max_seconds)):
        audio["waveform"] = audio["waveform"][..., : int(fitted * audio["sample_rate"])]
    return result


def _cut_trailing_audio(data: BytesIO) -> BytesIO:
    data.seek(0)
    with av.open(data) as container:
        stream = container.streams.video[0]
        start = float((stream.start_time or 0) * stream.time_base)
        seconds = float(stream.duration * stream.time_base)
        end = ((container.start_time or 0) + container.duration) / av.time_base
    if start <= 0.1 and end - start - seconds <= 0.1:
        return data
    result = BytesIO()
    video = InputImpl.VideoFromFile(data).as_trimmed(start_time=start, duration=seconds, strict_duration=False)
    video.save_to(result, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    return result


async def _upload_reference_video(
    cls: type[IO.ComfyNode], video: Input.Video, index: int, cut_trailing_audio: bool
) -> str:
    data = BytesIO()
    video.save_to(data, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    if cut_trailing_audio:
        data = _cut_trailing_audio(data)
        video = InputImpl.VideoFromFile(data)
    if data.getbuffer().nbytes > MAX_REFERENCE_VIDEO_BYTES:
        data = BytesIO()
        downscale_video_to_max_pixels(video, 1920 * 1080).save_to(
            data, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264
        )
    return await upload_file_to_comfyapi(cls, data, f"{uuid.uuid4()}.mp4", "video/mp4", f"Uploading video {index}")


async def _upload_references(
    cls: type[IO.ComfyNode],
    images: list[Input.Image],
    videos: list[Input.Video],
    audios: list[Input.Audio],
    cut_trailing_audio: bool = False,
) -> tuple[list[str] | None, list[str] | None, list[str] | None]:
    videos = _fit_reference_videos(videos)
    audios = _fit_reference_audios(audios)
    image_urls = await upload_images_to_comfyapi(cls, images, max_images=50) if images else None
    video_urls = [
        await _upload_reference_video(cls, v, i, cut_trailing_audio) for i, v in enumerate(videos, 1)
    ] or None
    audio_urls = [
        await upload_audio_to_comfyapi(cls, a, container_format="mp3", codec_name="libmp3lame", mime_type="audio/mpeg")
        for a in audios
    ] or None
    return image_urls, video_urls, audio_urls


async def _run(
    cls: type[IO.ComfyNode],
    model: str,
    request: Magi2TextToVideoRequest | Magi2ImageToVideoRequest | Magi2ReferenceToVideoRequest,
) -> IO.NodeOutput:
    response = await router_op(cls, f"sandbase/{model}", response_model=SandbaseRunResponse, data=request)
    return IO.NodeOutput(await download_url_to_video_output(response.outputs[0].url))


class Magi2TextToVideoApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Magi2TextToVideoApi",
            display_name="MAGI-2 Text to Video",
            category="partner/video/MAGI",
            description="Generate a 1080p video of 4 to 30 seconds with native audio from a text prompt.",
            inputs=[
                _prompt_input(None),
                *_settings_inputs(list(ASPECT_RATIOS), "16:9", None),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        duration: int,
        aspect_ratio: str,
        resolution: str,
        generate_audio: bool,
        seed: int,
    ) -> IO.NodeOutput:
        _validate_prompt(prompt)
        validate_string(prompt, strip_whitespace=False, max_length=15000)
        return await _run(
            cls,
            "magi-2-text-to-video",
            Magi2TextToVideoRequest(
                prompt=prompt,
                duration=duration,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                generate_audio=generate_audio,
                seed=seed,
            ),
        )


class Magi2ImageToVideoApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Magi2ImageToVideoApi",
            display_name="MAGI-2 Image to Video",
            category="partner/video/MAGI",
            description="Animate a first frame, or move from a first frame to a last frame, into a 1080p video "
            "of 4 to 30 seconds with native audio.",
            inputs=[
                IO.Image.Input("first_frame"),
                _prompt_input(None),
                *_settings_inputs(
                    ["auto", *ASPECT_RATIOS],
                    "auto",
                    "auto picks the ratio closest to the first frame. "
                    "MAGI-2 stretches the frames to the chosen ratio.",
                ),
                IO.Image.Input("last_frame", optional=True),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        first_frame: Input.Image,
        prompt: str,
        duration: int,
        aspect_ratio: str,
        resolution: str,
        generate_audio: bool,
        seed: int,
        last_frame: Input.Image | None = None,
    ) -> IO.NodeOutput:
        _validate_prompt(prompt)
        if aspect_ratio == "auto":
            aspect_ratio = _closest_aspect_ratio(first_frame)
        return await _run(
            cls,
            "magi-2-image-to-video",
            Magi2ImageToVideoRequest(
                image=await upload_image_to_comfyapi(cls, first_frame, wait_label="Uploading first frame"),
                end_image=(
                    await upload_image_to_comfyapi(cls, last_frame, wait_label="Uploading last frame")
                    if last_frame is not None
                    else None
                ),
                prompt=prompt,
                duration=duration,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                generate_audio=generate_audio,
                seed=seed,
            ),
        )


class Magi2ReferenceToVideoApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Magi2ReferenceToVideoApi",
            display_name="MAGI-2 Reference to Video",
            category="partner/video/MAGI",
            description="Generate a 1080p video of 4 to 30 seconds with native audio, guided by reference images, "
            "videos and audio to keep characters, locations, camera moves or voices consistent.",
            inputs=[
                _prompt_input(
                    "Refer to references as @Image1, @Video1, @Audio1 "
                    "(numbered per type, in input order; every image of a batch counts)."
                ),
                IO.Autogrow.Input(
                    "reference_images",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("reference_image"),
                        names=[f"image_{i}" for i in range(1, 11)],
                        min=0,
                    ),
                    tooltip="Up to 10 images in total.",
                ),
                IO.Autogrow.Input(
                    "reference_videos",
                    template=IO.Autogrow.TemplateNames(
                        IO.Video.Input("reference_video"),
                        names=[f"video_{i}" for i in range(1, 6)],
                        min=0,
                    ),
                    tooltip=CLIP_TOOLTIP,
                ),
                IO.Autogrow.Input(
                    "reference_audios",
                    template=IO.Autogrow.TemplateNames(
                        IO.Audio.Input("reference_audio"),
                        names=[f"audio_{i}" for i in range(1, 6)],
                        min=0,
                    ),
                    tooltip=CLIP_TOOLTIP,
                ),
                *_settings_inputs(list(ASPECT_RATIOS), "16:9", None),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        reference_images: IO.Autogrow.Type,
        reference_videos: IO.Autogrow.Type,
        reference_audios: IO.Autogrow.Type,
        duration: int,
        aspect_ratio: str,
        resolution: str,
        generate_audio: bool,
        seed: int,
    ) -> IO.NodeOutput:
        _validate_prompt(prompt)
        images = list(reference_images.values())
        videos = list(reference_videos.values())
        audios = list(reference_audios.values())
        if not (images or videos or audios):
            raise ValueError("Connect at least one reference image, video or audio.")
        if sum(get_number_of_images(i) for i in images) > 10:
            raise ValueError("At most 10 reference images are supported.")
        image_urls, video_urls, audio_urls = await _upload_references(cls, images, videos, audios)
        return await _run(
            cls,
            "magi-2-reference-to-video",
            Magi2ReferenceToVideoRequest(
                prompt=prompt,
                images=image_urls,
                videos=video_urls,
                audios=audio_urls,
                duration=duration,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                generate_audio=generate_audio,
                seed=seed,
            ),
        )


class Magi25TextToVideoApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Magi25TextToVideoApi",
            display_name="MAGI-2.5 Text to Video",
            category="partner/video/MAGI",
            description="Generate a 1080p video of 4 to 30 seconds with native audio from a text prompt.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "magi-2.5",
                            [
                                _prompt_input(None),
                                *_settings_inputs(list(ASPECT_RATIOS), "16:9", None),
                            ],
                        ),
                    ],
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=MAGI25_PRICE_BADGE,
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        _validate_prompt(model["prompt"])
        validate_string(model["prompt"], strip_whitespace=False, max_length=20000)
        return await _run(
            cls,
            f"{model['model']}-text-to-video",
            Magi2TextToVideoRequest(
                prompt=model["prompt"],
                duration=model["duration"],
                aspect_ratio=model["aspect_ratio"],
                resolution=model["resolution"],
                generate_audio=model["generate_audio"],
                seed=model["seed"],
            ),
        )


class Magi25ImageToVideoApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Magi25ImageToVideoApi",
            display_name="MAGI-2.5 Image to Video",
            category="partner/video/MAGI",
            description="Animate a first frame, or move from a first frame to a last frame, into a 1080p video "
            "of 4 to 30 seconds with native audio.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "magi-2.5",
                            [
                                IO.Image.Input("first_frame"),
                                IO.Image.Input("last_frame", optional=True),
                                _prompt_input("Optional."),
                                *_settings_inputs(
                                    ["auto", *ASPECT_RATIOS],
                                    "auto",
                                    "auto picks the ratio closest to the first frame. "
                                    "Frames are cropped to the chosen ratio.",
                                ),
                            ],
                        ),
                    ],
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=MAGI25_PRICE_BADGE,
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        validate_string(model["prompt"], strip_whitespace=False, max_length=20000)
        first_frame, last_frame = model["first_frame"], model.get("last_frame")
        aspect_ratio = model["aspect_ratio"]
        if aspect_ratio == "auto":
            aspect_ratio = _closest_aspect_ratio(first_frame)
        return await _run(
            cls,
            f"{model['model']}-image-to-video",
            Magi2ImageToVideoRequest(
                image=await upload_image_to_comfyapi(
                    cls, _crop_to_aspect_ratio(first_frame, aspect_ratio), wait_label="Uploading first frame"
                ),
                end_image=(
                    await upload_image_to_comfyapi(
                        cls, _crop_to_aspect_ratio(last_frame, aspect_ratio), wait_label="Uploading last frame"
                    )
                    if last_frame is not None
                    else None
                ),
                prompt=model["prompt"] if model["prompt"].strip() else None,
                duration=model["duration"],
                aspect_ratio=aspect_ratio,
                resolution=model["resolution"],
                generate_audio=model["generate_audio"],
                seed=model["seed"],
            ),
        )


class Magi25ReferenceToVideoApi(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Magi25ReferenceToVideoApi",
            display_name="MAGI-2.5 Reference to Video",
            category="partner/video/MAGI",
            description="Generate a 1080p video of 4 to 30 seconds with native audio, guided by reference images, "
            "videos and audio to keep characters, locations, camera moves or voices consistent.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "magi-2.5",
                            [
                                IO.Autogrow.Input(
                                    "reference_images",
                                    template=IO.Autogrow.TemplateNames(
                                        IO.Image.Input("reference_image"),
                                        names=[f"image_{i}" for i in range(1, 51)],
                                        min=0,
                                    ),
                                    tooltip="Up to 50 images in total.",
                                ),
                                IO.Autogrow.Input(
                                    "reference_videos",
                                    template=IO.Autogrow.TemplateNames(
                                        IO.Video.Input("reference_video"),
                                        names=[f"video_{i}" for i in range(1, 11)],
                                        min=0,
                                    ),
                                    tooltip=f"Reference videos are billed per second. {CLIP_TOOLTIP}",
                                ),
                                IO.Autogrow.Input(
                                    "reference_audios",
                                    template=IO.Autogrow.TemplateNames(
                                        IO.Audio.Input("reference_audio"),
                                        names=[f"audio_{i}" for i in range(1, 11)],
                                        min=0,
                                    ),
                                    tooltip=CLIP_TOOLTIP,
                                ),
                                _prompt_input(
                                    "Refer to references as @Image1, @Video1, @Audio1 "
                                    "(numbered per type, in input order; every image of a batch counts)."
                                ),
                                *_settings_inputs(list(ASPECT_RATIOS), "16:9", None),
                            ],
                        ),
                    ],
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
                depends_on=IO.PriceBadgeDepends(
                    widgets=["model", "model.duration"],
                    input_groups=["model.reference_videos"],
                ),
                expr="""
                (
                  $base := 0.1144 * $lookup(widgets, "model.duration");
                  $videos := $lookup(inputGroups, "model.reference_videos");
                  $videos > 0
                    ? {"type":"range_usd","min_usd": $base + $videos * 0.13728,"max_usd": $base + 2.0592}
                    : {"type":"usd","usd": $base}
                )
                """,
            ),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        _validate_prompt(model["prompt"])
        validate_string(model["prompt"], strip_whitespace=False, max_length=20000)
        images = list(model["reference_images"].values())
        videos = list(model["reference_videos"].values())
        audios = list(model["reference_audios"].values())
        if not (images or videos or audios):
            raise ValueError("Connect at least one reference image, video or audio.")
        if sum(get_number_of_images(i) for i in images) > 50:
            raise ValueError("At most 50 reference images are supported.")
        # The provider bills the file length, including audio that runs past the picture.
        image_urls, video_urls, audio_urls = await _upload_references(
            cls, images, videos, audios, cut_trailing_audio=True
        )
        return await _run(
            cls,
            f"{model['model']}-reference-to-video",
            Magi2ReferenceToVideoRequest(
                prompt=model["prompt"],
                images=image_urls,
                videos=video_urls,
                audios=audio_urls,
                duration=model["duration"],
                aspect_ratio=model["aspect_ratio"],
                resolution=model["resolution"],
                generate_audio=model["generate_audio"],
                seed=model["seed"],
            ),
        )


class MagiExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            Magi2TextToVideoApi,
            Magi2ImageToVideoApi,
            Magi2ReferenceToVideoApi,
            Magi25TextToVideoApi,
            Magi25ImageToVideoApi,
            Magi25ReferenceToVideoApi,
        ]


async def comfy_entrypoint() -> MagiExtension:
    return MagiExtension()
