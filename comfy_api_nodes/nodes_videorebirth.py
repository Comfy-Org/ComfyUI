import re
import uuid
from io import BytesIO

from typing_extensions import override

from comfy_api.latest import IO, ComfyExtension, Input, InputImpl, Types
from comfy_api_nodes.apis.videorebirth import (
    BachReferenceInput,
    BachVideoInput,
    BachVideoRequest,
    BachVideoTask,
)
from comfy_api_nodes.util import (
    download_url_to_video_output,
    get_number_of_images,
    router_op,
    tensor_to_bytesio,
    upload_audio_to_comfyapi,
    upload_file_to_comfyapi,
    validate_audio_duration,
    validate_image_aspect_ratio,
    validate_image_dimensions,
    validate_string,
    validate_video_dimensions,
    validate_video_duration,
)

BACH_MODELS = ["Bach-1.0-Pro", "Bach-1.0-Pro-Ads", "Bach-1.0-Pro-Film"]
BACH_ASPECT_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
BACH_MAX_IMAGE_BYTES = 10 * 1024 * 1024
BACH_MAX_VIDEO_BYTES = 30 * 1024 * 1024
BACH_MAX_REFERENCE_SECONDS = 16
BACH_MAX_TRIM_SECONDS = 0.15
BACH_TOTAL_MARGIN_SECONDS = 0.01

_BACH_REF_TAG_RE = re.compile(r"@(image|video|audio)(?P<idx>\d*)(?!\w)", re.IGNORECASE | re.ASCII)

_BACH_BADGE_RATE = """
  $rate := $lookup({"480p": 0.0429, "1080p": 0.1716, "4k": 0.3432}, $lookup(widgets, "model.resolution"));
  $withInputVideo := {"type": "usd", "usd": $rate, "format": {"suffix": "/second", "note": "(input + output)"}};
"""


def _model_input(inputs: list[IO.Input]) -> IO.DynamicCombo.Input:
    return IO.DynamicCombo.Input(
        "model",
        options=[IO.DynamicCombo.Option(model, inputs) for model in BACH_MODELS],
        tooltip="Pro is the general model, Ads keeps products and logos faithful, Film is made for storytelling.",
    )


def _prompt_input(tooltip: str) -> IO.String.Input:
    return IO.String.Input("prompt", multiline=True, default="", tooltip=tooltip)


def _duration_input(min_seconds: int, max_seconds: int) -> IO.Int.Input:
    return IO.Int.Input(
        "duration",
        default=5,
        min=min_seconds,
        max=max_seconds,
        step=1,
        display_mode=IO.NumberDisplay.slider,
        tooltip="Output duration in seconds.",
    )


def _resolution_input() -> IO.Combo.Input:
    return IO.Combo.Input("resolution", options=["480p", "1080p", "4k"], default="1080p")


def _final_inputs() -> list[IO.Input]:
    return [
        IO.Boolean.Input(
            "generate_audio",
            default=True,
            tooltip="Whether the output video contains an audio track.",
        ),
        IO.Int.Input(
            "seed",
            default=42,
            min=1,
            max=100000,
            display_mode=IO.NumberDisplay.number,
            control_after_generate=True,
            tooltip="The same seed gives similar, not identical, results.",
        ),
    ]


def _reference_images_input(max_images: int, tooltip: str) -> IO.Autogrow.Input:
    return IO.Autogrow.Input(
        "reference_images",
        template=IO.Autogrow.TemplateNames(
            IO.Image.Input("reference_image"),
            names=[f"image{i}" for i in range(1, max_images + 1)],
            min=0,
        ),
        tooltip=tooltip,
    )


def _reference_audios_input() -> IO.Autogrow.Input:
    return IO.Autogrow.Input(
        "reference_audios",
        template=IO.Autogrow.TemplateNames(
            IO.Audio.Input("reference_audio"),
            names=[f"audio{i}" for i in range(1, 4)],
            min=0,
        ),
        tooltip="Up to 3 clips of 2 to 16 seconds, 16 seconds in total.",
    )


def _connected(group: dict | None) -> dict:
    return {name: value for name, value in (group or {}).items() if value is not None}


def _validate_prompt(prompt: str) -> None:
    validate_string(prompt, min_length=1)
    validate_string(prompt, strip_whitespace=False, max_length=6500)


def _validate_image(image: Input.Image, name: str) -> None:
    if get_number_of_images(image) != 1:
        raise ValueError(f"Input '{name}' must contain exactly one image, not a batch.")
    validate_image_dimensions(image, min_width=320, max_width=6000, min_height=320, max_height=6000)
    validate_image_aspect_ratio(image, min_ratio=(1, 4), max_ratio=(4, 1), strict=False)


def _trim_overrun(durations: list[float]) -> tuple[int, float] | None:
    limit = BACH_MAX_REFERENCE_SECONDS - (BACH_TOTAL_MARGIN_SECONDS if len(durations) > 1 else 0)
    overrun = sum(durations) - limit
    if not 0 < overrun <= BACH_MAX_TRIM_SECONDS:
        return None
    longest = durations.index(max(durations))
    return longest, durations[longest] - overrun


def _audio_durations(audios: list[Input.Audio]) -> list[float]:
    return [audio["waveform"].shape[-1] / int(audio["sample_rate"]) for audio in audios]


def _fit_audios(audios: list[Input.Audio]) -> list[Input.Audio]:
    fitted = list(audios)
    if trim := _trim_overrun(_audio_durations(audios)):
        i, seconds = trim
        waveform, sample_rate = audios[i]["waveform"], int(audios[i]["sample_rate"])
        fitted[i] = {"waveform": waveform[..., : int(seconds * sample_rate)], "sample_rate": sample_rate}
    return fitted


def _validate_total_duration(durations: list[float], kind: str, tolerance: float = 0.0001) -> None:
    total = sum(durations)
    if total > BACH_MAX_REFERENCE_SECONDS + tolerance:
        raise ValueError(f"The total {kind} duration ({total:.2f}s) exceeds the {BACH_MAX_REFERENCE_SECONDS}s limit.")


def _encode_video(video: Input.Video) -> InputImpl.VideoFromFile:
    data = BytesIO()
    video.save_to(data, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
    return InputImpl.VideoFromFile(data)


def _prepare_videos(videos: list[Input.Video], min_duration: int) -> list[BytesIO]:
    for video in videos:
        validate_video_dimensions(video, min_width=320, max_width=6000, min_height=320, max_height=6000)
        width, height = video.get_dimensions()
        if max(width, height) > 4 * min(width, height):
            raise ValueError(f"Video aspect ratio must be between 1:4 and 4:1, got {width}x{height}.")
    _validate_total_duration([video.get_duration() for video in videos], "video", BACH_MAX_TRIM_SECONDS)
    encoded = [_encode_video(video) for video in videos]
    if trim := _trim_overrun([video.get_duration() for video in encoded]):
        i, seconds = trim
        encoded[i] = _encode_video(encoded[i].as_trimmed(start_time=0, duration=seconds, strict_duration=False))
    for video in encoded:
        validate_video_duration(video, min_duration=min_duration, max_duration=BACH_MAX_REFERENCE_SECONDS)
    _validate_total_duration([video.get_duration() for video in encoded], "video")
    buffers = [video.get_stream_source() for video in encoded]
    for data in buffers:
        size = data.getbuffer().nbytes
        if size > BACH_MAX_VIDEO_BYTES:
            raise ValueError(f"Video size ({size / 1024 / 1024:.1f} MB) exceeds the 30 MB limit.")
    return buffers


def _validate_audios(audios: list[Input.Audio]) -> None:
    for audio in audios:
        if audio["waveform"].shape[0] != 1:
            raise ValueError("A reference audio must be a single clip, not a batch.")
        validate_audio_duration(audio, min_duration=2, max_duration=BACH_MAX_REFERENCE_SECONDS)
    _validate_total_duration(_audio_durations(audios), "audio")


def _resolve_ref_tags(prompt: str, counts: dict[str, int]) -> str:
    parts = []
    pos = 0
    prev_end = -1
    for match in _BACH_REF_TAG_RE.finditer(prompt):
        start = match.start()
        before = prompt[start - 1] if start > 0 else ""
        if (before.isascii() and (before.isalnum() or before == "_")) and start != prev_end:
            continue
        kind = match.group(1).lower()
        idx = int(match.group("idx") or 1)
        if not 1 <= idx <= counts[kind]:
            raise ValueError(
                f"The prompt references @{kind.capitalize()}{idx}, but {counts[kind]} {kind} input(s) are connected."
            )
        parts.append(prompt[pos:start])
        parts.append(f"@{kind.capitalize()}{idx}")
        pos = match.end()
        prev_end = match.end()
    parts.append(prompt[pos:])
    return "".join(parts)


async def _upload_image(cls: type[IO.ComfyNode], image: Input.Image, wait_label: str) -> str:
    mime_type = "image/png"
    data = tensor_to_bytesio(image, mime_type=mime_type)
    if data.getbuffer().nbytes > BACH_MAX_IMAGE_BYTES:
        mime_type = "image/jpeg"
        data = tensor_to_bytesio(image[..., :3], mime_type=mime_type)
    return await upload_file_to_comfyapi(cls, data, data.name, mime_type, wait_label)


async def _upload_references(
    cls: type[IO.ComfyNode],
    images: list[Input.Image],
    videos: list[BytesIO],
    audios: list[Input.Audio],
) -> list[BachReferenceInput]:
    references = []
    for i, image in enumerate(images, 1):
        url = await _upload_image(cls, image, f"Uploading image {i}")
        references.append(BachReferenceInput(type="image", url=url))
    for i, data in enumerate(videos, 1):
        data.seek(0)
        url = await upload_file_to_comfyapi(cls, data, f"{uuid.uuid4()}.mp4", "video/mp4", f"Uploading video {i}")
        references.append(BachReferenceInput(type="video", url=url))
    for audio in audios:
        url = await upload_audio_to_comfyapi(
            cls, audio, container_format="wav", codec_name="pcm_s16le", mime_type="audio/wav"
        )
        references.append(BachReferenceInput(type="audio", url=url))
    return references


async def _generate(cls: type[IO.ComfyNode], model: str, video_input: BachVideoInput) -> IO.NodeOutput:
    response = await router_op(
        cls,
        f"videorebirth/{model.lower()}",
        response_model=BachVideoTask,
        data=BachVideoRequest(model_name=model, input=video_input),
    )
    return IO.NodeOutput(await download_url_to_video_output(response.data.video_url))


class BachTextToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BachTextToVideoNode",
            display_name="Bach Text to Video",
            category="partner/video/Video Rebirth",
            description="Generate a video of 5 to 16 seconds with audio from a text prompt.",
            inputs=[
                _model_input(
                    [
                        _prompt_input("Describe the scene, the motion and the sound."),
                        _resolution_input(),
                        IO.Combo.Input("aspect_ratio", options=BACH_ASPECT_RATIOS),
                        _duration_input(5, 16),
                        *_final_inputs(),
                    ]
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
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.resolution", "model.duration"]),
                expr="("
                + _BACH_BADGE_RATE
                + """
                  {"type": "usd", "usd": $rate * $lookup(widgets, "model.duration")}
                )""",
            ),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        _validate_prompt(model["prompt"])
        return await _generate(
            cls,
            model["model"],
            BachVideoInput(
                task="t2v",
                prompt=model["prompt"],
                duration=model["duration"],
                generate_audio=model["generate_audio"],
                aspect_ratio=model["aspect_ratio"],
                resolution=model["resolution"],
                seed=model["seed"],
            ),
        )


class BachImageToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BachImageToVideoNode",
            display_name="Bach Image to Video",
            category="partner/video/Video Rebirth",
            description="Generate a video of 5 to 16 seconds with audio that starts from a first frame, "
            "ends on a last frame, or both.",
            inputs=[
                _model_input(
                    [
                        IO.Image.Input("first_frame", optional=True),
                        IO.Image.Input("last_frame", optional=True),
                        _prompt_input("Describe the motion, the scene and the sound."),
                        _resolution_input(),
                        _duration_input(5, 16),
                        *_final_inputs(),
                    ]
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
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.resolution", "model.duration"]),
                expr="("
                + _BACH_BADGE_RATE
                + """
                  {"type": "usd", "usd": $rate * $lookup(widgets, "model.duration")}
                )""",
            ),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        first_frame = model.get("first_frame")
        last_frame = model.get("last_frame")
        if first_frame is None and last_frame is None:
            raise ValueError("Connect first_frame, last_frame, or both.")
        _validate_prompt(model["prompt"])
        if first_frame is not None:
            _validate_image(first_frame, "first_frame")
        if last_frame is not None:
            _validate_image(last_frame, "last_frame")
        return await _generate(
            cls,
            model["model"],
            BachVideoInput(
                task="i2v",
                prompt=model["prompt"],
                duration=model["duration"],
                generate_audio=model["generate_audio"],
                resolution=model["resolution"],
                seed=model["seed"],
                image_url=(
                    await _upload_image(cls, first_frame, "Uploading first frame") if first_frame is not None else None
                ),
                end_image_url=(
                    await _upload_image(cls, last_frame, "Uploading last frame") if last_frame is not None else None
                ),
            ),
        )


class BachReferenceToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BachReferenceToVideoNode",
            display_name="Bach Reference to Video",
            category="partner/video/Video Rebirth",
            description="Generate a video of 4 to 30 seconds with audio, guided by reference images, videos and audio.",
            inputs=[
                _model_input(
                    [
                        _reference_images_input(
                            16,
                            "Up to 9 images and 12 references in total; "
                            "above 16 seconds of duration, up to 16 images and 18 references.",
                        ),
                        IO.Autogrow.Input(
                            "reference_videos",
                            template=IO.Autogrow.TemplateNames(
                                IO.Video.Input("reference_video"),
                                names=[f"video{i}" for i in range(1, 4)],
                                min=0,
                            ),
                            tooltip="Up to 3 clips of 2 to 16 seconds, 16 seconds in total, 30 MB each.",
                        ),
                        _reference_audios_input(),
                        _prompt_input(
                            "Describe the video. Refer to connected reference media as @Image1, @Video1, @Audio1, "
                            "numbered per type in input order."
                        ),
                        _resolution_input(),
                        IO.Combo.Input("aspect_ratio", options=BACH_ASPECT_RATIOS),
                        _duration_input(4, 30),
                        *_final_inputs(),
                    ]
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
                    widgets=["model", "model.resolution", "model.duration"], input_groups=["model.reference_videos"]
                ),
                expr="("
                + _BACH_BADGE_RATE
                + """
                  $lookup(inputGroups, "model.reference_videos") > 0
                    ? $withInputVideo
                    : {"type": "usd", "usd": $rate * $lookup(widgets, "model.duration")}
                )""",
            ),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        reference_images = _connected(model.get("reference_images"))
        images = list(reference_images.values())
        videos = list(_connected(model.get("reference_videos")).values())
        audios = _fit_audios(list(_connected(model.get("reference_audios")).values()))
        if not (images or videos):
            raise ValueError("Connect at least one reference image or video.")
        max_images, max_references = (16, 18) if model["duration"] > 16 else (9, 12)
        if len(images) > max_images:
            raise ValueError(f"At {model['duration']}s, at most {max_images} reference images are supported.")
        if len(images) + len(videos) + len(audios) > max_references:
            raise ValueError(f"At {model['duration']}s, at most {max_references} references are supported in total.")
        for name, image in reference_images.items():
            _validate_image(image, name)
        _validate_audios(audios)
        prompt = _resolve_ref_tags(
            model["prompt"], {"image": len(images), "video": len(videos), "audio": len(audios)}
        )
        _validate_prompt(prompt)
        return await _generate(
            cls,
            model["model"],
            BachVideoInput(
                task="r2v",
                task_mode="auto",
                prompt=prompt,
                duration=model["duration"],
                generate_audio=model["generate_audio"],
                aspect_ratio=model["aspect_ratio"],
                resolution=model["resolution"],
                seed=model["seed"],
                reference_inputs=await _upload_references(cls, images, _prepare_videos(videos, 2), audios),
            ),
        )


class BachVideoEditNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BachVideoEditNode",
            display_name="Bach Video Edit",
            category="partner/video/Video Rebirth",
            description="Edit a video with text instructions and optional reference images and audio. "
            "The output has the aspect ratio of the input video and its length in whole seconds.",
            inputs=[
                _model_input(
                    [
                        IO.Video.Input("video", tooltip="The video to edit, 5 to 16 seconds and up to 30 MB."),
                        _reference_images_input(9, "Up to 9 images."),
                        _reference_audios_input(),
                        _prompt_input(
                            "Describe the edit. The video to edit is @Video1; refer to other connected media "
                            "as @Image1, @Audio1."
                        ),
                        _resolution_input(),
                        *_final_inputs(),
                    ]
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
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.resolution"]),
                expr="(" + _BACH_BADGE_RATE + "$withInputVideo)",
            ),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        reference_images = _connected(model.get("reference_images"))
        images = list(reference_images.values())
        videos = [model["video"]]
        audios = _fit_audios(list(_connected(model.get("reference_audios")).values()))
        if len(images) + len(videos) + len(audios) > 12:
            raise ValueError("At most 12 inputs are supported in total, including the video.")
        for name, image in reference_images.items():
            _validate_image(image, name)
        _validate_audios(audios)
        prompt = _resolve_ref_tags(model["prompt"], {"image": len(images), "video": 1, "audio": len(audios)})
        _validate_prompt(prompt)
        return await _generate(
            cls,
            model["model"],
            BachVideoInput(
                task="r2v",
                task_mode="edit",
                prompt=prompt,
                generate_audio=model["generate_audio"],
                resolution=model["resolution"],
                seed=model["seed"],
                reference_inputs=await _upload_references(cls, images, _prepare_videos(videos, 5), audios),
            ),
        )


class VideoRebirthExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            BachTextToVideoNode,
            BachImageToVideoNode,
            BachReferenceToVideoNode,
            BachVideoEditNode,
        ]


async def comfy_entrypoint() -> VideoRebirthExtension:
    return VideoRebirthExtension()
